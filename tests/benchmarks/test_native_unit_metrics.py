# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest

from vllm_omni.benchmarks.duplex.native_units import aggregate_unit_metrics, collect_unit_metrics

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.benchmark]


@pytest.mark.parametrize("protocol", ["vllm-omni", "sglang-session"])
def test_unit_lag_matches_send_boundary_and_counts_missing_units(protocol):
    def event(index, decision="listen"):
        end_ms = (index + 1) * 1000
        if protocol == "sglang-session":
            return {
                "type": "sglang.unit.done",
                "sglang": {"media_time": {"t_start_ms": index * 1000, "duration_ms": 1000}},
            }
        return {"type": "input_audio_buffer.processed", "units": [{"end_ms": end_ms, "decision": decision}]}

    collector = SimpleNamespace(
        client_appends=[{"pcm_samples": 8000, "sent_at_s": 10 + i / 2} for i in range(8)],
        events=[event(0), event(0), event(1), event(3)],
        event_received_at_s=[10.75, 10.8, 12.75, 13.9],
    )
    result = collect_unit_metrics(collector, input_samples=48000, unit_samples=16000, success=True)
    assert result == {"unit_lags_s": [0.25, 1.25], "units_expected": 3, "units_completed": 2, "units_missed": 2}
    summary = aggregate_unit_metrics([result])
    assert summary["unit_lag_s"]["p90"] == pytest.approx(1.15)
    assert summary["unit_miss_rate"] == pytest.approx(2 / 3)
    failed = collect_unit_metrics(collector, input_samples=48000, unit_samples=16000, success=False)
    assert failed["units_missed"] == 3
    assert failed["unit_lags_s"] == []


def test_clock_timeout_is_not_a_model_completion():
    collector = SimpleNamespace(
        client_appends=[{"pcm_samples": 16000, "sent_at_s": 1.0}],
        events=[{"type": "input_audio_buffer.processed", "units": [{"end_ms": 1000, "decision": "timed_out"}]}],
        event_received_at_s=[16.0],
    )
    result = collect_unit_metrics(collector, input_samples=16000, unit_samples=16000, success=True)
    assert result["units_missed"] == 1
    assert aggregate_unit_metrics([result])["unit_lag_s"] == {
        "count": 0,
        "p50": None,
        "p90": None,
        "p99": None,
        "max": None,
    }


@pytest.mark.asyncio
async def test_input_clock_drain_sends_exact_samples(monkeypatch):
    from unittest.mock import AsyncMock

    import pybase64 as base64

    from vllm_omni.benchmarks.duplex.native_units import InputClockEvalClient

    monkeypatch.setattr("vllm_omni.benchmarks.duplex.native_units.asyncio.sleep", AsyncMock())
    client = InputClockEvalClient("ws://unused")
    client.events.add({"type": "input_audio_buffer.speech_started"})
    client.events.add({"type": "response.created", "response": {"id": "r1"}})
    client.events.note_client_append({"pcm_samples": 16001, "sent_at_s": 1.0, "event_id": "a"})
    samples = 16001
    sent = []

    async def send(event):
        nonlocal samples
        count = len(base64.b64decode(event["audio"])) // 2
        sent.append(count)
        samples += count
        if len(sent) == 3:
            client.events.add({"type": "response.done", "response_id": "r1"})
        client.events.add(
            {"type": "input_audio_buffer.processed", "units": [{"end_ms": samples / 16, "decision": "listen"}]}
        )

    monkeypatch.setattr(client, "send", send)
    monkeypatch.setattr(client, "raise_if_reader_stopped", lambda: None)
    await client.finish_input(timeout_s=2)
    assert sent == [15999, 16000, 16000]
    assert client.delivery["drain_padding_ms"] == pytest.approx(2999.9375)


@pytest.mark.asyncio
async def test_sglang_unit_lag_uses_final_audio_append():
    from unittest.mock import AsyncMock

    import pybase64 as base64

    from vllm_omni.benchmarks.duplex.sglang_session import SGLangEvalClient

    client = SGLangEvalClient("ws://unused", additional_headers=None, frame_times=[])
    client._ws = AsyncMock()
    for samples in (8000, 8000):
        audio = base64.b64encode(bytes(samples * 2)).decode("ascii")
        await client.send({"type": "input_audio_buffer.append", "audio": audio})

    client.events.add({"type": "sglang.unit.done", "sglang": {"media_time": {"t_start_ms": 0, "duration_ms": 1000}}})
    client.events.event_received_at_s[-1] = client.events.client_appends[-1]["sent_at_s"] + 0.25
    result = collect_unit_metrics(client.events, input_samples=16000, unit_samples=16000, success=True)
    assert result["unit_lags_s"] == pytest.approx([0.25])
    assert [row["pcm_samples"] for row in client.events.client_appends] == [8000, 8000]
    assert client.samples_sent == 16000


def test_native_unit_settle_does_not_wait_for_vad_speech_stop():
    from vllm_omni.benchmarks.duplex.native_units import InputClockEvalClient
    from vllm_omni.benchmarks.duplex_session_inputs import server_turns_pending

    client = InputClockEvalClient("ws://unused")
    client.events.add({"type": "input_audio_buffer.speech_started"})
    client.events.add({"type": "response.created", "response": {"id": "r1"}})
    assert server_turns_pending(client.events.events, include_speech=False)
    client.events.add({"type": "response.done", "response_id": "r1"})
    assert server_turns_pending(client.events.events)
    assert not server_turns_pending(client.events.events, include_speech=False)
