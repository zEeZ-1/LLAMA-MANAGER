"""Serve short-lived metrics snapshots while an older local manager owns its instances."""

import asyncio
import fcntl
import json
import signal
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import httpx

from backend.app.core.config import ROOT, load_settings
from backend.app.services.instance_performance import (
    InstancePerformance,
    SAMPLE_INTERVAL,
)

SNAPSHOT = ROOT / "frontend/dist/assets/instance-performance.live.json"


def write_snapshot(snapshots, histories):
    # The legacy backend already serves built assets on the same origin as its UI.
    with tempfile.NamedTemporaryFile(
        mode="w", dir=SNAPSHOT.parent, prefix=".instance-performance-", delete=False
    ) as output:
        temp = Path(output.name)
        try:
            json.dump(
                {
                    "at": int(time.time() * 1000),
                    "snapshots": snapshots,
                    "histories": histories,
                },
                output,
            )
            output.close()
            temp.replace(SNAPSHOT)
        finally:
            temp.unlink(missing_ok=True)


async def run():
    settings = load_settings()
    base = f"http://127.0.0.1:{settings.server.port}/api/v1"
    monitor = InstancePerformance()
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for signum in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(signum, stop.set)

    # An exclusive lock prevents a second bridge from overwriting this snapshot.
    with SNAPSHOT.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        async with httpx.AsyncClient(trust_env=False, timeout=2) as client:
            adapter = SimpleNamespace(client=client)
            try:
                async with client.stream(
                    "GET", base + "/instances/performance/stream"
                ) as response:
                    if response.status_code == 200:
                        return
                    if response.status_code != 404:
                        response.raise_for_status()
                (await client.get(base + "/health")).raise_for_status()
                print(
                    f"Monitoring local manager on port {settings.server.port}",
                    flush=True,
                )
                next_probe = time.monotonic() + 5
                failures = 0
                while not stop.is_set():
                    started = time.monotonic()
                    try:
                        if started >= next_probe:
                            next_probe = started + 5
                            async with client.stream(
                                "GET", base + "/instances/performance/stream"
                            ) as route:
                                if route.status_code == 200:
                                    break
                        response = (
                            await client.get(base + "/instances")
                        ).raise_for_status()
                        records = response.json()["instances"]
                    except (httpx.HTTPError, ValueError, KeyError) as exc:
                        failures += 1
                        if failures == 1:
                            print(
                                f"Waiting for the local manager: {type(exc).__name__}",
                                flush=True,
                            )
                        if failures >= 20:
                            return
                        try:
                            await asyncio.wait_for(stop.wait(), 1)
                        except TimeoutError:
                            pass
                        continue
                    failures = 0
                    instances = {}
                    for record in records:
                        port = record["runtime"]["internal_port"]
                        if (
                            record["status"] == "ready"
                            and type(port) is int
                            and 1024 <= port <= 65535
                        ):
                            record["runtime"]["endpoint"] = f"http://127.0.0.1:{port}"
                            instances[record["id"]] = record
                    for identifier in monitor.samples.keys() - instances.keys():
                        monitor.discard(identifier)
                    await asyncio.gather(
                        *(
                            monitor.sample(record, adapter)
                            for record in instances.values()
                        )
                    )
                    snapshots = {}
                    for identifier, record in instances.items():
                        metrics = monitor.public(record)
                        if metrics:
                            # Request totals belong to the manager, which this bridge cannot observe.
                            metrics.pop("requests_total", None)
                            metrics.pop("requests_in_flight", None)
                            snapshots[identifier] = metrics
                    write_snapshot(
                        snapshots,
                        {
                            identifier: monitor.history(identifier)
                            for identifier in snapshots
                        },
                    )
                    try:
                        await asyncio.wait_for(
                            stop.wait(),
                            max(0.05, SAMPLE_INTERVAL - (time.monotonic() - started)),
                        )
                    except TimeoutError:
                        pass
            finally:
                SNAPSHOT.unlink(missing_ok=True)


if __name__ == "__main__":
    asyncio.run(run())
