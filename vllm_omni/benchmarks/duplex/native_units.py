# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Client-clock unit timing shared by the two native-duplex transports."""

import asyncio
import bisect
import math
import time

import pybase64 as base64

from vllm_omni.benchmarks.duplex_session_inputs import server_turns_pending
from vllm_omni.clients.duplex import PCM16_BYTES_PER_SAMPLE, PCM16_SAMPLE_RATE, chunk_period_ms, wait_for_condition
from vllm_omni.clients.realtime import RealtimeDuplexClient


class InputClockEvalClient(RealtimeDuplexClient):
    """Advance vLLM native units with client input, including the reply tail."""

    native_unit_samples = PCM16_SAMPLE_RATE

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.delivery = {}

    async def configure(self, model, **kwargs):
        await super().configure(model, **kwargs)
        self.native_unit_samples = round(chunk_period_ms(self.events.events) * PCM16_SAMPLE_RATE / 1000)

    async def finish_input(self, *, timeout_s):
        clip_samples = sum(row.get("pcm_samples", 0) for row in self.events.client_appends)
        samples = clip_samples
        async with asyncio.timeout(timeout_s):
            while True:
                count = self.native_unit_samples - samples % self.native_unit_samples
                started = time.monotonic()
                samples += count
                end_ms = samples * 1000 / PCM16_SAMPLE_RATE
                self._media_clock_ms = end_ms
                await self.send(
                    {
                        "type": "input_audio_buffer.append",
                        "audio": base64.b64encode(bytes(count * PCM16_BYTES_PER_SAMPLE)).decode("ascii"),
                        "sample_rate_hz": PCM16_SAMPLE_RATE,
                        "audio_end_ms": end_ms,
                    }
                )

                def completed():
                    self.raise_if_reader_stopped()
                    for event in reversed(self.events.events):
                        if event.get("type") != "input_audio_buffer.processed":
                            continue
                        for unit in event.get("units", []):
                            if unit.get("end_ms", 0) >= end_ms - 0.01:
                                if unit.get("decision") not in {"listen", "speak"}:
                                    raise ValueError(f"Native unit did not complete: {unit}")
                                return True
                    return False

                await wait_for_condition(completed, timeout_s=timeout_s, label="input_audio_buffer.processed")
                if samples - clip_samples >= self.native_unit_samples and not server_turns_pending(
                    self.events.events, include_speech=False
                ):
                    break
                await asyncio.sleep(max(0, started + count / PCM16_SAMPLE_RATE - time.monotonic()))
        self.delivery["drain_padding_ms"] = (samples - clip_samples) * 1000 / PCM16_SAMPLE_RATE


def collect_unit_metrics(collector, *, input_samples, unit_samples, success):
    """Match SGLang's ready-to-done lag; exclude client-added drain units.

    The send receipt belongs to the append containing the final real input
    sample of a unit. Both transports explicitly pad the last partial unit.
    Failed sessions count every expected unit as missed, as in SGLang's scorer.
    """
    expected = math.ceil(input_samples / unit_samples)
    ends, receipts = [], []
    total = 0
    for row in collector.client_appends:
        total += row.get("pcm_samples", 0)
        if row.get("pcm_samples", 0):
            ends.append(total)
            receipts.append(row["sent_at_s"])
    lags = {}
    for event, arrived in zip(collector.events, collector.event_received_at_s, strict=True):
        if event.get("type") == "sglang.unit.done":
            media = event.get("sglang", {}).get("media_time") or {}
            end_ms = media.get("t_start_ms", 0) + media.get("duration_ms", 0)
            completed = [(end_ms, True)] if media.get("duration_ms", 0) > 0 else []
        elif event.get("type") == "input_audio_buffer.processed":
            completed = [
                (unit["end_ms"], unit.get("decision") in {"listen", "speak"}) for unit in event.get("units", [])
            ]
        else:
            continue
        for end_ms, valid in completed:
            end = round(end_ms * PCM16_SAMPLE_RATE / 1000)
            index = math.ceil(end / unit_samples) - 1
            if not valid or not 0 <= index < expected or index in lags:
                continue
            # The paired transport sends padding explicitly, so the boundary
            # is ready only after the append containing that padding completes.
            position = bisect.bisect_left(ends, end)
            if position >= len(receipts):
                raise ValueError("Unit completion exceeds recorded client input")
            lag = arrived - receipts[position]
            lags[index] = lag
    values = list(lags.values()) if success else []
    missed = expected - len(values) + sum(value > unit_samples / PCM16_SAMPLE_RATE for value in values)
    return {"unit_lags_s": values, "units_expected": expected, "units_completed": len(values), "units_missed": missed}


def aggregate_unit_metrics(rows):
    import numpy as np

    rows = [row for row in rows if "units_expected" in row]
    if not rows:
        return {}
    values = [value for row in rows for value in row["unit_lags_s"]]
    expected = sum(row["units_expected"] for row in rows)
    missed = sum(row["units_missed"] for row in rows)
    return {
        "unit_lag_s": {
            "count": len(values),
            **{f"p{p}": float(np.percentile(values, p)) if values else None for p in (50, 90, 99)},
            "max": max(values, default=None),
        },
        "units_expected": expected,
        "units_completed": len(values),
        "units_missed": missed,
        "unit_miss_rate": missed / expected if expected else None,
    }
