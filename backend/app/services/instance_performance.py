"""Small snapshots of native inference metrics and AscNet gateway counters."""

import asyncio
import json
import math
import time
from collections import deque
from dataclasses import dataclass, field

import httpx

from ..nodes.telemetry import now

SAMPLE_INTERVAL = 0.65
HISTORY_MS = 60_000
HISTORY_POINTS = 96
MAX_METRICS_BYTES = 64 * 1024
COUNTERS = {
    "prompt_tokens_total": "prompt_tokens",
    "tokens_predicted_total": "generated_tokens",
    "prompt_tokens_cached_total": "cached_prompt_tokens",
    "requests_processing": "running_requests",
    "requests_deferred": "queued_requests",
}
DURATIONS = {"prompt_seconds_total": "prompt_seconds"}
RATES = {
    "prompt_tokens_seconds": "prompt_tokens_per_second",
    "predicted_tokens_seconds": "generation_tokens_per_second",
}


def parse_metrics(text):
    result = {}
    for line in text.splitlines():
        if not line.startswith("llamacpp:"):
            continue
        fields = line.split()
        if len(fields) != 2:
            continue
        name = fields[0].removeprefix("llamacpp:")
        if name not in COUNTERS and name not in RATES and name not in DURATIONS:
            continue
        try:
            value = float(fields[1])
        except ValueError:
            continue
        if not math.isfinite(value) or value < 0:
            continue
        if name in COUNTERS:
            result[COUNTERS[name]] = int(value)
        elif name in DURATIONS:
            result[DURATIONS[name]] = value
        else:
            result[RATES[name]] = round(value, 2)
    if not result:
        raise ValueError("运行时未返回可识别的 llama-server 指标")
    if "prompt_tokens" in result and "generated_tokens" in result:
        result["processed_tokens"] = (
            result["prompt_tokens"] + result["generated_tokens"]
        )
    return result


@dataclass
class RequestTokens:
    prompt: int = 0
    generated: int = 0

    @staticmethod
    def count(value):
        return value if type(value) is int and 0 <= value <= 2**53 - 1 else None

    def update(self, event):
        if not isinstance(event, dict):
            return 0, 0, False, False
        timings = event.get("timings")
        usage = event.get("usage")
        progress = event.get("prompt_progress")
        prompt = generated = None
        if isinstance(progress, dict):
            processed = self.count(progress.get("processed"))
            cached = self.count(progress.get("cache"))
            if processed is not None and cached is not None:
                prompt = max(0, processed - cached)
        if isinstance(timings, dict):
            prompt_n = self.count(timings.get("prompt_n"))
            if prompt_n is not None:
                prompt = prompt_n if prompt is None else max(prompt, prompt_n)
            generated = self.count(timings.get("predicted_n"))
        if isinstance(usage, dict):
            if generated is None:
                generated = self.count(usage.get("completion_tokens"))
            if prompt is None:
                prompt_n = self.count(usage.get("prompt_tokens"))
                details = usage.get("prompt_tokens_details")
                cached = (
                    self.count(details.get("cached_tokens"))
                    if isinstance(details, dict)
                    else None
                )
                # OpenAI prompt_tokens can include cache hits.
                if prompt_n is not None and cached is not None:
                    prompt = max(0, prompt_n - cached)
        old_prompt, old_generated = self.prompt, self.generated
        self.prompt = max(self.prompt, prompt or 0)
        self.generated = max(self.generated, generated or 0)
        return (
            self.prompt - old_prompt,
            self.generated - old_generated,
            prompt is not None,
            generated is not None,
        )


class CompletionEvents:
    """Observe SSE data while leaving the forwarded response bytes intact."""

    LIMIT = 256 * 1024

    def __init__(self):
        self.pending = b""
        self.data = []
        self.size = 0
        self.oversized = False

    def feed(self, chunk):
        lines = chunk.split(b"\n")
        if len(lines) == 1:
            if len(self.pending) + len(chunk) <= self.LIMIT:
                self.pending += chunk
            else:
                self.pending = b""
                self.oversized = True
            return
        lines[0] = self.pending + lines[0]
        self.pending = lines.pop()
        pending_oversized = len(self.pending) > self.LIMIT
        if pending_oversized:
            self.pending = b""
        for raw in lines:
            line = raw.rstrip(b"\r")
            if not line:
                if self.data and not self.oversized:
                    try:
                        yield json.loads(b"\n".join(self.data))
                    except (ValueError, RecursionError):
                        pass
                self.data.clear()
                self.size = 0
                self.oversized = False
            elif line.startswith(b"data:") and not self.oversized:
                self.size += len(line)
                if self.size <= self.LIMIT:
                    self.data.append(line[5:].lstrip(b" "))
                else:
                    self.oversized = True
        self.oversized |= pending_oversized


@dataclass
class EngineProgress:
    """Track active slot counters independently of the caller's API path."""

    slots: dict = field(default_factory=dict)
    previous_at: float | None = None
    prompt: int = 0
    generated: int = 0
    requests_observed: int = 0

    def update(self, rows, native, at):
        if not isinstance(rows, list) or not rows:
            raise ValueError("运行时未返回可用的 /slots 数据")
        slots = {}
        prompt_delta = active_generated = generated_delta = running = 0
        for row in rows:
            if not isinstance(row, dict) or type(row.get("is_processing")) is not bool:
                raise ValueError("运行时未返回可识别的 slot 状态")
            slot_id = RequestTokens.count(row.get("id"))
            if slot_id is None:
                raise ValueError("运行时 slot 缺少 ID")
            task_id = RequestTokens.count(row.get("id_task"))
            active = row["is_processing"]
            if active:
                running += 1
            prompt = RequestTokens.count(row.get("n_prompt_tokens_processed")) or 0
            next_token = row.get("next_token")
            token = (
                next_token[0]
                if isinstance(next_token, list) and next_token
                else next_token
            )
            decoded = (
                RequestTokens.count(token.get("n_decoded"))
                if isinstance(token, dict)
                else None
            )
            if active and (task_id is None or decoded is None):
                raise ValueError("运行中 slot 缺少原生生成 token 计数")
            if active:
                active_generated += decoded
            previous = self.slots.get(slot_id)
            if task_id is not None:
                slots[slot_id] = (task_id, prompt, decoded or 0, active)
            if self.previous_at is not None and task_id is not None:
                same_task = previous is not None and previous[0] == task_id
                if not same_task:
                    self.requests_observed += 1
                if active:
                    prompt_delta += max(0, prompt - (previous[1] if same_task else 0))
                    generated_delta += max(
                        0, decoded - (previous[2] if same_task else 0)
                    )

        old_prompt, old_generated = self.prompt, self.generated
        self.prompt = max(
            native.get("prompt_tokens", self.prompt), self.prompt + prompt_delta
        )
        if "generated_tokens" in native:
            # /metrics is read first. It contains released slots only. A slot
            # released between the two reads can briefly undercount, never
            # count the same generation as both active and released.
            self.generated = max(
                self.generated, native["generated_tokens"] + active_generated
            )
        else:
            self.generated += generated_delta
        elapsed = at - self.previous_at if self.previous_at is not None else 0
        self.previous_at = at
        self.slots = slots
        prompt_rate = (
            round((self.prompt - old_prompt) / elapsed, 2) if elapsed > 0 else None
        )
        decode_rate = (
            round((self.generated - old_generated) / elapsed, 2)
            if elapsed > 0
            else None
        )
        return {
            "source": "engine",
            "prompt_tokens": self.prompt,
            "generated_tokens": self.generated,
            "total_tokens": self.prompt + self.generated,
            "prompt_rate": prompt_rate,
            "decode_rate": decode_rate,
            "total_rate": round(prompt_rate + decode_rate, 2) if elapsed > 0 else None,
            "running_requests": running,
            "requests_observed": self.requests_observed,
            "sampled_at": now(),
        }


@dataclass
class PrefillTiming:
    previous: tuple[int, float] | None = None
    latest: float | None = None

    def update(self, native):
        tokens = native.get("prompt_tokens")
        seconds = native.get("prompt_seconds")
        if tokens is None or seconds is None:
            return
        previous = self.previous
        self.previous = (tokens, seconds)
        if previous is None:
            return
        elapsed = seconds - previous[1]
        added = tokens - previous[0]
        if added < 0 or elapsed < 0:
            self.latest = None
        elif added > 0 and elapsed > 0:
            rate = added / elapsed
            self.latest = round(rate, 2) if math.isfinite(rate) else None


@dataclass
class PerformanceSample:
    requests_total: int = 0
    requests_in_flight: int = 0
    native: dict = field(default_factory=dict)
    prefill: PrefillTiming = field(default_factory=PrefillTiming)
    sampled_at: str | None = None
    last_success: float = 0
    next_sample: float = 0
    error: str | None = None
    slots_error: str | None = None
    engine: EngineProgress = field(default_factory=EngineProgress)
    engine_live: dict | None = None
    engine_at: float = 0
    history: deque = field(default_factory=lambda: deque(maxlen=HISTORY_POINTS))
    next_slots_probe: float = 0
    observed_prompt: int = 0
    observed_generated: int = 0
    has_prompt_events: bool = False
    has_generated_events: bool = False
    has_stream_events: bool = False
    token_window: deque = field(default_factory=deque)


class InstancePerformance:
    def __init__(self):
        self.samples = {}
        self.changed = asyncio.Event()

    def notify(self):
        self.changed.set()
        self.changed = asyncio.Event()

    def observe(self, instance_id, request, event, *, streaming=True):
        sample = self.samples.get(instance_id)
        if not sample:
            return
        prompt, generated, seen_prompt, seen_generated = request.update(event)
        if not seen_prompt and not seen_generated:
            return
        first = (
            (seen_prompt and not sample.has_prompt_events)
            or (seen_generated and not sample.has_generated_events)
            or (streaming and not sample.has_stream_events)
        )
        sample.has_prompt_events |= seen_prompt
        sample.has_generated_events |= seen_generated
        sample.has_stream_events |= streaming
        if not prompt and not generated and not first:
            return
        sample.observed_prompt += prompt
        sample.observed_generated += generated
        if streaming and (prompt or generated):
            # Merge arrivals in 50 ms buckets to keep memory bounded even when
            # multiple streams deliver many tokens in one scheduler interval.
            stamp = int(time.monotonic() * 20)
            window = sample.token_window
            if window and window[-1][0] == stamp:
                _, p, g = window.pop()
                window.append((stamp, p + prompt, g + generated))
            else:
                window.append((stamp, prompt, generated))
            self.prune(sample)
        self.notify()

    @staticmethod
    def prune(sample):
        cutoff = int(time.monotonic() * 20) - 20
        while sample.token_window and sample.token_window[0][0] <= cutoff:
            sample.token_window.popleft()

    async def stream(self, instances):
        previous = None
        while True:
            changed = self.changed
            payload = {
                item["id"]: self.public(item)
                for item in instances.values()
                if item["status"] in {"ready", "starting"}
                and item["id"] in self.samples
            }
            if payload != previous:
                previous = payload
                yield f"data: {json.dumps(payload, ensure_ascii=False)}\n\n"
            active = any(
                self.samples[instance_id].token_window
                for instance_id in payload
                if instance_id in self.samples
            )
            try:
                await asyncio.wait_for(changed.wait(), 0.2 if active else 15)
                await asyncio.sleep(0.1)
            except TimeoutError:
                if not active:
                    yield ": heartbeat\n\n"

    def request_started(self, instance_id):
        sample = self.samples.setdefault(instance_id, PerformanceSample())
        sample.requests_total += 1
        sample.requests_in_flight += 1
        self.notify()

    def request_finished(self, instance_id):
        if sample := self.samples.get(instance_id):
            sample.requests_in_flight -= 1
            self.notify()

    async def _read(self, client, url):
        async with asyncio.timeout(1):
            async with client.stream("GET", url) as response:
                response.raise_for_status()
                data = bytearray()
                async for chunk in response.aiter_bytes(8192):
                    if len(data) + len(chunk) > MAX_METRICS_BYTES:
                        raise ValueError("运行时指标响应超过采集上限")
                    data.extend(chunk)
        return bytes(data)

    async def watch(self, instance, adapter):
        while instance["status"] in {"starting", "ready"}:
            started = time.monotonic()
            await self.sample(instance, adapter)
            await asyncio.sleep(
                max(0.05, SAMPLE_INTERVAL - (time.monotonic() - started))
            )

    async def sample(self, instance, adapter):
        if instance["status"] != "ready":
            return
        sample = self.samples.setdefault(instance["id"], PerformanceSample())
        endpoint = instance["runtime"]["endpoint"]
        native = {}
        if time.monotonic() >= sample.next_sample:
            try:
                data = await self._read(adapter.client, endpoint + "/metrics")
                native = parse_metrics(data.decode("utf-8", errors="replace"))
            except httpx.HTTPStatusError as exc:
                if exc.response.status_code in {404, 405, 501}:
                    sample.error = "运行时未提供 /metrics"
                    sample.next_sample = time.monotonic() + 30
                else:
                    sample.error = "暂时无法读取运行时累计指标"
            except (httpx.HTTPError, TimeoutError):
                sample.error = "暂时无法读取运行时累计指标"
            except ValueError as exc:
                sample.error = str(exc)
                sample.next_sample = time.monotonic() + 30
            else:
                sample.native = native
                sample.prefill.update(native)
                sample.sampled_at = now()
                sample.last_success = time.monotonic()
                sample.error = None
        if (
            time.monotonic() >= sample.next_slots_probe
            and instance["status"] == "ready"
        ):
            try:
                rows = json.loads(await self._read(adapter.client, endpoint + "/slots"))
                at = time.monotonic()
                # On a metrics timeout, use live slot deltas until the next
                # successful cumulative sample reconciles any missed events.
                sample.engine_live = sample.engine.update(rows, native, at)
                live = sample.engine_live
                sample.history.append(
                    (
                        int(time.time() * 1000),
                        live["prompt_tokens"],
                        live["generated_tokens"],
                        live["prompt_rate"],
                        live["decode_rate"],
                        live["total_rate"],
                    )
                )
                sample.engine_at = at
                sample.slots_error = None
            except httpx.HTTPStatusError as exc:
                sample.slots_error = "暂时无法读取引擎 slot"
                if exc.response.status_code in {404, 405, 501}:
                    sample.slots_error = "运行时未启用 /slots，直连请求无法逐时采样"
                    sample.next_slots_probe = time.monotonic() + 30
            except (httpx.HTTPError, TimeoutError):
                sample.slots_error = "暂时无法读取引擎 slot"
            except (ValueError, RecursionError):
                sample.slots_error = "运行时 /slots 未提供可识别的计数"
                sample.next_slots_probe = time.monotonic() + 30
        self.notify()

    def history(self, instance_id):
        sample = self.samples.get(instance_id)
        cutoff = int(time.time() * 1000) - HISTORY_MS
        return (
            [point for point in sample.history if point[0] >= cutoff] if sample else []
        )

    def discard(self, instance_id):
        if self.samples.pop(instance_id, None):
            self.notify()

    def public(self, instance):
        sample = self.samples.get(instance["id"])
        if not sample:
            return None
        live = instance["status"] == "ready"
        stale = bool(sample.sampled_at) and (
            not live
            or sample.error is not None
            or time.monotonic() - sample.last_success > 15
        )
        native = sample.native.copy()
        if stale:
            for key in (*RATES.values(), "running_requests", "queued_requests"):
                native.pop(key, None)
        live_values = None
        if sample.has_prompt_events or sample.has_generated_events:
            self.prune(sample)
            p = sum(point[1] for point in sample.token_window) if live else 0
            g = sum(point[2] for point in sample.token_window) if live else 0
            live_values = {
                "source": "gateway",
                "prompt_tokens": sample.observed_prompt
                if sample.has_prompt_events
                else None,
                "generated_tokens": sample.observed_generated
                if sample.has_generated_events
                else None,
                "total_tokens": sample.observed_prompt + sample.observed_generated,
                "prompt_rate": p
                if sample.has_stream_events and sample.has_prompt_events
                else None,
                "decode_rate": g
                if sample.has_stream_events and sample.has_generated_events
                else None,
                "total_rate": p + g if sample.has_stream_events else None,
            }
        if (
            live
            and not sample.slots_error
            and time.monotonic() - sample.engine_at < 2.5
            and sample.engine_live
        ):
            live_values = sample.engine_live
        prompt_seconds = native.pop("prompt_seconds", 0)
        average = (
            native.get("prompt_tokens", 0) / prompt_seconds
            if prompt_seconds > 0
            else None
        )
        return {
            **native,
            "prefill_engine_rate": sample.prefill.latest,
            "prefill_engine_average": round(average, 2)
            if average is not None and math.isfinite(average)
            else None,
            "live": live_values,
            "requests_total": sample.requests_total,
            "requests_in_flight": sample.requests_in_flight,
            "sampled_at": sample.sampled_at,
            "stale": stale,
            "reason": " · ".join(
                part for part in (sample.slots_error, sample.error) if part
            )
            or None,
        }
