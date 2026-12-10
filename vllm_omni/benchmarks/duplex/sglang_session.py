# SPDX-License-Identifier: Apache-2.0
"""Omni-DuplexEval transport for the SGLang-Omni Session pipeline."""

import asyncio
import base64
import math
from uuid import uuid4

from vllm_omni.benchmarks.duplex_session_inputs import server_turns_pending
from vllm_omni.clients.duplex import PCM16_BYTES_PER_SAMPLE, PCM16_SAMPLE_RATE, wait_for_condition
from vllm_omni.clients.realtime import RealtimeDuplexClient


class SGLangEvalClient(RealtimeDuplexClient):
    def __init__(self, url: str, *, additional_headers: dict[str, str] | None, frame_times: list[float]):
        super().__init__(url, additional_headers=additional_headers)
        self.frame_times = frame_times
        self.frames_sent = 0
        self.samples_sent = 0
        self.sequence = 0
        self.native_unit_samples = 0
        self.delivery = {}
        self._event_cursor = 0

    async def _wait(self, kind, *, timeout_s, event_id=None, unit_id=None):
        result = None

        def arrived():
            nonlocal result
            events = self.events.events
            while self._event_cursor < len(events):
                event = events[self._event_cursor]
                self._event_cursor += 1
                if event["type"] == "error":
                    raise ValueError(f"SGLang Session: {event.get('error')}")
                if (
                    event["type"] == kind
                    and (event_id is None or event.get("client_event_id") == event_id)
                    and (unit_id is None or event.get("unit_id") == unit_id)
                ):
                    result = event
                    return True
            self.raise_if_reader_stopped()
            return False

        await wait_for_condition(arrived, timeout_s=timeout_s, label=kind)
        return result

    async def configure(self, model, *, instructions, ref_audio, turn_detection, extra_body, **kwargs):
        created = await self._wait("session.created", timeout_s=30)
        if "sglang" not in created["session"]:
            raise ValueError("This comparison requires the SGLang Session pipeline")
        if extra_body and set(extra_body) - {"return_stage_metrics", "force_listen_count"}:
            raise ValueError(f"Unsupported SGLang Session extra_body options: {sorted(extra_body)}")
        config = {"model": model, "output_modalities": ["audio"]}
        if instructions:
            config["instructions"] = instructions
        if ref_audio:
            prefix, sep, data = ref_audio.partition(",")
            if not sep or prefix != "data:audio/wav;base64":
                raise ValueError("SGLang Session requires a WAV reference")
            config["sglang"] = {"reference_audio": {"media_type": "audio/wav", "data": data}}
        if extra_body and "force_listen_count" in extra_body:
            config.setdefault("sglang", {})["sampling"] = {"force_listen_count": extra_body["force_listen_count"]}
        if turn_detection:
            config["audio"] = {"input": {"turn_detection": turn_detection}}
        event_id = uuid4().hex
        await self.send({"type": "session.update", "session": config, "event_id": event_id})
        event = await self._wait("session.updated", event_id=event_id, timeout_s=90)
        granted = event["session"]["sglang"]["granted"]
        if (
            granted.get("rejections")
            or not {"audio", "image"}.issubset(granted["input_modalities"])
            or "audio" not in granted["output_modalities"]
        ):
            raise ValueError(f"SGLang Session rejected the audiovisual configuration: {granted}")
        if granted["native_full_duplex"]:
            self.native_unit_samples = round(granted["native_unit_ms"] * PCM16_SAMPLE_RATE / 1000)
            if self.native_unit_samples <= 0:
                raise ValueError("SGLang Session returned an invalid native audio unit")
        self.events.output_sample_rate_hz = granted["output_audio_format"]["rate"]
        if granted["input_audio_format"] != {"type": "audio/pcm", "rate": PCM16_SAMPLE_RATE}:
            raise ValueError("SGLang Session requires a different input PCM format")
        if turn_detection:
            echoed = event["session"].get("audio", {}).get("input", {}).get("turn_detection") or {}
            if echoed.get("type") != turn_detection["type"]:
                raise ValueError("The requested turn detector was not granted")

    async def send(self, event):
        if event["type"] != "input_audio_buffer.append":
            return await super().send({"event_id": uuid4().hex, **event})
        for frame in event.get("video_frames", ()):
            await super().send(
                {
                    "type": "sglang.input_image.append",
                    "event_id": uuid4().hex,
                    "image": frame,
                    "sglang": {"t_ms": self.frame_times[self.frames_sent]},
                }
            )
            self.frames_sent += 1
        audio = event["audio"]
        await super().send(
            {
                "type": "input_audio_buffer.append",
                "event_id": uuid4().hex,
                "audio": audio,
                "sglang": {"seq": self.sequence, "t_start_ms": self.samples_sent * 1000 / PCM16_SAMPLE_RATE},
            }
        )
        self.sequence += 1
        # The shared streamer already encoded the PCM. Count its bytes without decoding it a second time.
        pcm_bytes = len(audio) // 4 * 3 - (len(audio) - len(audio.rstrip("=")))
        self.samples_sent += pcm_bytes // PCM16_BYTES_PER_SAMPLE

    async def finish_input(self, *, timeout_s):
        event_id = uuid4().hex
        async with asyncio.timeout(timeout_s):
            if unit := self.native_unit_samples:
                # EOF forces MiniCPM to close an open reply. Finish the last real
                # unit and step through silence until a full quiet unit completes.
                clip_samples = self.samples_sent
                while True:
                    count = unit - self.samples_sent % unit
                    started_at = asyncio.get_running_loop().time()
                    await self.send(
                        {
                            "type": "input_audio_buffer.append",
                            "audio": base64.b64encode(bytes(count * PCM16_BYTES_PER_SAMPLE)).decode("ascii"),
                        }
                    )
                    await self._wait(
                        "sglang.unit.done", unit_id=f"unit_{self.samples_sent // unit - 1}", timeout_s=timeout_s
                    )
                    if self.samples_sent - clip_samples >= unit and not server_turns_pending(
                        self.events.events, include_speech=False
                    ):
                        break
                    await asyncio.sleep(
                        max(0, started_at + count / PCM16_SAMPLE_RATE - asyncio.get_running_loop().time())
                    )
                self.delivery["drain_padding_ms"] = (self.samples_sent - clip_samples) * 1000 / PCM16_SAMPLE_RATE
            await self.send({"type": "sglang.input_audio.end", "event_id": event_id})
            drained = await self._wait("sglang.input_audio.drained", timeout_s=timeout_s, event_id=event_id)
        accepted_frames = self.events.count("sglang.input_image.accepted")
        expected_ms = self.samples_sent * 1000 / PCM16_SAMPLE_RATE
        if accepted_frames != len(self.frame_times) or not all(
            math.isclose(drained[field], expected_ms, rel_tol=0, abs_tol=0.1)
            for field in ("accepted_end_ms", "consumed_ms")
        ):
            raise ValueError("SGLang Session did not accept the complete audiovisual clip")
        if drained["discarded_ms"]:
            raise ValueError(f"SGLang Session discarded {drained['discarded_ms']} ms of input")
        self.delivery.update(accepted_frames=accepted_frames, input_drained_ms=drained["consumed_ms"])

    async def acknowledge_playback(self) -> None:
        # This Session protocol does not advertise the vLLM-Omni playback.ack extension.
        return
