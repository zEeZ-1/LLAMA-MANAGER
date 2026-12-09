import json
from types import SimpleNamespace

import httpx
import pytest

from backend.app.services.instance_performance import (
    CompletionEvents,
    EngineProgress,
    InstancePerformance,
    PrefillTiming,
    RequestTokens,
    parse_metrics,
)

from .conftest import create, wait_for


def test_instance_api_reports_native_metrics_and_gateway_requests(client):
    instance_id = create(client)["id"]
    base = f"/api/v1/instances/{instance_id}"

    def sampled():
        data = client.get(base).json()
        return data if (data.get("performance") or {}).get("sampled_at") else None

    instance = wait_for(sampled)
    assert instance["runtime"]["assets"]["architecture"] == "llama"
    performance = instance["performance"]
    assert performance["processed_tokens"] == 144
    assert performance["cached_prompt_tokens"] == 13
    assert performance["generation_tokens_per_second"] == 12.5
    assert performance["requests_total"] == 0

    for stream in (False, True):
        response = client.post(
            base + "/chat/completions",
            json={"messages": [{"role": "user", "content": "Hi"}], "stream": stream},
        )
        assert response.status_code == 200
    instance = next(
        item
        for item in client.get("/api/v1/instances").json()["instances"]
        if item["id"] == instance_id
    )
    assert instance["performance"]["requests_total"] == 2
    assert instance["performance"]["requests_in_flight"] == 0


@pytest.mark.asyncio
async def test_failed_scrape_keeps_counters_and_hides_stale_rates():
    responses = iter(
        [
            httpx.Response(
                200,
                text="llamacpp:tokens_predicted_total 24\nllamacpp:predicted_tokens_seconds 12.5",
            ),
            httpx.Response(501),
        ]
    )
    monitor = InstancePerformance()
    record = {
        "id": "test",
        "status": "ready",
        "runtime": {"endpoint": "http://127.0.0.1:18080"},
    }
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(
            lambda request: (
                httpx.Response(501) if request.url.path == "/slots" else next(responses)
            )
        )
    ) as client:
        adapter = SimpleNamespace(client=client)
        await monitor.sample(record, adapter)
        monitor.samples[record["id"]].next_sample = 0
        await monitor.sample(record, adapter)
    sample = monitor.public(record)
    assert sample["stale"]
    assert sample["generated_tokens"] == 24
    assert "generation_tokens_per_second" not in sample
    assert "processed_tokens" not in sample
    assert "/metrics" in sample["reason"]


def test_invalid_values_are_ignored():
    assert parse_metrics(
        "llamacpp:requests_processing NaN\n"
        "llamacpp:requests_deferred 0\n"
        "llamacpp:tokens_predicted_total 1.25e+06\n"
        "llamacpp:prompt_tokens_total -1\n"
    ) == {"queued_requests": 0, "generated_tokens": 1250000}
    with pytest.raises(ValueError):
        parse_metrics('{"status":"ok"}')


@pytest.mark.asyncio
async def test_stream_counts_all_generated_tokens_and_combines_prefill_and_decode(
    monkeypatch,
):
    clock = SimpleNamespace(value=20.0)
    monkeypatch.setattr(
        "backend.app.services.instance_performance.time",
        SimpleNamespace(monotonic=lambda: clock.value),
    )
    monitor = InstancePerformance()
    record = {"id": "test", "status": "ready"}
    monitor.request_started("test")
    tokens = RequestTokens()
    events = CompletionEvents()
    stream = monitor.stream({"test": record})

    def parse(frame):
        return json.loads(frame.removeprefix("data: "))

    first = parse(await anext(stream))
    assert first["test"]["requests_in_flight"] == 1
    assert first["test"]["live"] is None

    prefill = b'data: {"prompt_progress":{"processed":12,"cache":4}}\r\n\r\n'
    for event in events.feed(prefill):
        monitor.observe("test", tokens, event)
    running = parse(await anext(stream))["test"]["live"]
    assert running["total_tokens"] == 8 and running["total_rate"] == 8

    frames = (
        b'data: {"choices":[{"delta":{"reasoning_content":"think"}}],'
        b'"timings":{"prompt_n":16,"predicted_n":3}}\n\n'
        b'data: {"timings":{"prompt_n":16,"predicted_n":3}}\n\n'
    )
    for chunk in (frames[:17], frames[17:55], frames[55:]):
        for event in events.feed(chunk):
            monitor.observe("test", tokens, event)
    live = parse(await anext(stream))["test"]["live"]
    assert live == {
        "source": "gateway",
        "prompt_tokens": 16,
        "generated_tokens": 3,
        "total_tokens": 19,
        "prompt_rate": 16,
        "decode_rate": 3,
        "total_rate": 19,
    }
    clock.value = 21.1
    monitor.observe("test", tokens, {"timings": {"prompt_n": 16, "predicted_n": 5}})
    live = parse(await anext(stream))["test"]["live"]
    assert live["total_tokens"] == 21
    assert live["total_rate"] == 2
    clock.value = 22.2
    monitor.request_finished("test")
    finished = parse(await anext(stream))["test"]
    assert finished["requests_in_flight"] == 0
    assert finished["live"]["total_tokens"] == 21
    assert finished["live"]["total_rate"] == 0
    await stream.aclose()


def test_native_slots_include_direct_requests_without_double_counting_at_completion():
    progress = EngineProgress()

    def slot(task_id, prompt, decoded, active):
        return [
            {
                "id": 0,
                "id_task": task_id,
                "is_processing": active,
                "n_prompt_tokens_processed": prompt,
                "next_token": [{"n_decoded": decoded}],
            }
        ]

    baseline = {"prompt_tokens": 100, "generated_tokens": 20}
    first = progress.update(slot(8, 0, 0, False), baseline, 10)
    assert first["requests_observed"] == 0
    assert first["total_rate"] is None

    prefill = progress.update(slot(9, 16, 0, True), baseline, 10.5)
    assert prefill["prompt_tokens"] == 116
    assert prefill["total_rate"] == 32
    assert prefill["running_requests"] == prefill["requests_observed"] == 1

    running = progress.update(
        slot(9, 16, 6, True), {"prompt_tokens": 116, "generated_tokens": 20}, 11
    )
    assert running["generated_tokens"] == 26
    assert running["decode_rate"] == 12
    assert running["prompt_rate"] == 0

    # The slot was released after the metrics read. It must not go backwards.
    closing = progress.update(
        slot(9, 0, 0, False), {"prompt_tokens": 116, "generated_tokens": 20}, 11.5
    )
    assert closing["generated_tokens"] == 26
    finished = progress.update(
        slot(9, 0, 0, False), {"prompt_tokens": 116, "generated_tokens": 27}, 12
    )
    assert finished["generated_tokens"] == 27
    assert finished["requests_observed"] == 1
    assert finished["running_requests"] == 0


def test_prefill_engine_speed_excludes_idle_sampling_time():
    timing = PrefillTiming()
    timing.update(
        parse_metrics(
            "llamacpp:prompt_tokens_total 100\nllamacpp:prompt_seconds_total 0.4"
        )
    )
    assert timing.latest is None
    timing.update(
        parse_metrics(
            "llamacpp:prompt_tokens_total 120\nllamacpp:prompt_seconds_total 0.445"
        )
    )
    assert timing.latest == 444.44
    timing.update(
        parse_metrics(
            "llamacpp:prompt_tokens_total 120\nllamacpp:prompt_seconds_total 0.445"
        )
    )
    assert timing.latest == 444.44
    timing.update(
        parse_metrics(
            "llamacpp:prompt_tokens_total 1\nllamacpp:prompt_seconds_total 0.01"
        )
    )
    assert timing.latest is None
