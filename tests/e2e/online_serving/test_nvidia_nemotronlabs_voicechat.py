# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Real-model delayed-tool regressions using the checkpoint's tool_call.wav.

Set NEMOTRON_VOICECHAT_MODEL_PATH to a local VoiceChat checkpoint (including
tool_call.wav) and NEMOTRON_VOICECHAT_LLM_PATH to its local Nemotron LLM.
The recording asks for a random number, Paris weather and clothing advice.
"""

from __future__ import annotations

import asyncio
import json
import os
import time
from pathlib import Path

import numpy as np
import pytest
import regex

from tests.e2e.online_serving import nemotron_voicechat_realtime_duplex as driver
from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniServerParams
from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.clients.duplex import DuplexClient, EventCollector, wait_for_condition, write_pcm16_wav
from vllm_omni.clients.nemotron_voicechat import create_duplex_session_config
from vllm_omni.clients.tool_calls import DuplexToolRunner

pytestmark = pytest.mark.omni
MODEL_PATH = os.environ.get("NEMOTRON_VOICECHAT_MODEL_PATH", "")
SERVER_PARAMS = [
    pytest.param(
        OmniServerParams(
            model=MODEL_PATH or "nvidia/NVIDIA-NemotronLabs-VoiceChat-11B",
            stage_config_path=get_deploy_config_path("nemotron_labs_voicechat_duplex.yaml"),
            use_stage_cli=False,
            server_args=["--trust-remote-code", "--stage-init-timeout", "1200", "--init-timeout", "1800"],
        ),
        id="native-mrv2-single-gpu",
    )
]


async def run_delayed_tool_result(
    *, url: str, model: str, output_dir: Path, random_delay_s: float, weather_delay_s: float
) -> dict[str, str]:
    output_dir.mkdir(parents=True, exist_ok=True)
    collector = EventCollector()
    started_at = time.monotonic()
    frame_count = 0
    tool_windows: dict[str, tuple[int, int]] = {}
    pcm = driver._read_wav(Path(model) / "tool_call.wav", input_channel=0)

    async def random_number(arguments: dict[str, object]) -> str:
        assert arguments == {"min": 1, "max": 50}, arguments
        first_frame = frame_count
        await asyncio.sleep(random_delay_s)
        tool_windows["generate_random_number"] = (first_frame, frame_count)
        return "31"

    async def weather(arguments: dict[str, object]) -> str:
        assert arguments == {"city": "Paris"}, arguments
        first_frame = frame_count
        await asyncio.sleep(weather_delay_s)
        tool_windows["get_weather"] = (first_frame, frame_count)
        return "8"

    tools = [
        *driver.DEFAULT_FUNCTION_TOOLS,
        {
            "type": "function",
            "name": "get_weather",
            "description": "Get the current temperature in degrees Celsius for a city. Returns the numeric temperature.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    ]
    client = DuplexClient(
        url,
        model=model,
        config=create_duplex_session_config(
            instructions=(
                "You are NVIDIA Voice Chat. Answer briefly and conversationally. "
                "Use the available tool when the user asks for a random number or current weather. "
                "Tool arguments must come from user speech or verified earlier tool results; resolve references "
                "from the conversation. Never invent missing arguments or live information. "
                "If an external action or live data needs an unavailable tool, say so."
            ),
            tools=tools,
            idle_timeout_s=240,
            extra_body={"tool_input_policy": "buffer"},
        ),
        reconnect=None,
        heartbeat_interval_s=None,
        handshake_timeout_s=120,
    )
    client.attach_event_collector(collector)

    def grounded(name: str, output: str, aliases: tuple[str, ...]) -> str | None:
        for event in collector.events:
            item = event.get("item", {})
            if event.get("type") != "response.output_item.done" or item.get("name") != name:
                continue
            for alias in aliases:
                rid = driver._completed_tool_followup(
                    collector, after_event=0, call_id=item["call_id"], output=output, expected_text=alias
                )
                if rid:
                    return rid
        return None

    def completed_answers() -> dict[str, str]:
        random_rid = grounded(
            "generate_random_number",
            "31",
            ("random number is thirty-one", "random number is thirty one", "random number is 31"),
        )
        weather_rid = grounded("get_weather", "8", ("eight degrees", "8 degrees"))
        if not random_rid or not weather_rid:
            return {}
        weather_done = next(
            index
            for index, event in enumerate(collector.events)
            if event.get("type") == "response.done" and collector.response_id(event) == weather_rid
        )
        for event in collector.events[weather_done + 1 :]:
            rid = collector.response_id(event)
            if (
                event.get("type") != "response.done"
                or event.get("response", {}).get("status") != "completed"
                or not rid
            ):
                continue
            text = collector.response_text(rid)
            audio = collector.audio_bytes(rid)
            if not audio:
                continue
            audio_rms = np.sqrt(np.mean((np.frombuffer(audio, dtype="<i2").astype(np.float32) / 32768.0) ** 2))
            if (
                audio_rms >= 1e-4
                and regex.search(r"\beight\b|\b8\b", text, regex.I)
                and regex.search(r"\b(?:wear|jacket|sweater|layers|coat)\b", text, regex.I)
            ):
                return {"random": random_rid, "weather": weather_rid, "clothing": rid}
        return {}

    runner_task = None
    try:
        async with driver._managed_client(client, collector):
            capabilities = client.session_info.get("capabilities", {})
            assert capabilities.get("implementation_level") == "model_native_duplex", capabilities
            assert capabilities.get("supports_core_resumable_request") is True, capabilities
            runner = DuplexToolRunner(client, {"generate_random_number": random_number, "get_weather": weather})
            runner_task = asyncio.create_task(runner.run())
            await asyncio.sleep(0)
            for offset in range(0, pcm.size, driver.FRAME_SAMPLES):
                frame = pcm[offset : offset + driver.FRAME_SAMPLES]
                await client.append_audio(np.pad(frame, (0, driver.FRAME_SAMPLES - frame.size)).astype("<f4").tobytes())
                frame_count += 1
                await asyncio.sleep(driver.FRAME_PERIOD_S)
            await client.commit()
            await driver._stream(client, np.zeros(25 * 16000, dtype="<f4"), max_frames=None, realtime=True)
            await client.commit()
            await wait_for_condition(
                lambda: bool(collector.errors()) or bool(completed_answers()),
                timeout_s=150,
                label="grounded random, weather and later clothing replies after delayed tool results",
            )
            assert not collector.errors(), collector.errors()
            assert not runner.delivery_errors, runner.delivery_errors
            assert not runner.continuation_errors, runner.continuation_errors
            responses = completed_answers()
            assert len(set(responses.values())) == 3, responses
            for name, delay, speech_start, speech_end in (
                ("generate_random_number", random_delay_s, 18, 26),
                ("get_weather", weather_delay_s, 56, 62),
            ):
                if not delay:
                    continue
                first, last = tool_windows[name]
                overlap = pcm[max(first * 1280, speech_start * 16000) : min(last * 1280, speech_end * 16000)]
                assert overlap.size and np.sqrt(np.mean(overlap**2)) > 1e-4, (name, tool_windows)
            for event in driver._events(collector, "response.output_item.done"):
                item = event.get("item", {})
                if isinstance(item, dict) and item.get("type") == "function_call":
                    assert item["name"] in {"generate_random_number", "get_weather"}, item
                    expected_arguments: dict[str, object] = (
                        {"min": 1, "max": 50} if item["name"] == "generate_random_number" else {"city": "Paris"}
                    )
                    assert json.loads(item["arguments"]) == expected_arguments, item
            for rid in collector.response_ids:
                text = collector.response_text(rid)
                assert not regex.search(r"(?:thirty[ -]+one|31).{0,35}(?:degrees|celsius)", text, regex.I), text
            return responses
    finally:
        if runner_task is not None:
            runner_task.cancel()
            await asyncio.gather(runner_task, return_exceptions=True)
        driver._write_events(output_dir / "events.jsonl", collector)
        (output_dir / "workload.json").write_text(
            json.dumps(
                {
                    "model": model,
                    "tool_input_policy": "buffer",
                    "random_delay_s": random_delay_s,
                    "weather_delay_s": weather_delay_s,
                    "tool_pending_input_frame_ranges": tool_windows,
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        timings = {}
        for rid in collector.response_ids:
            timing = collector.timing_summary(after_s=started_at, response_id=rid)
            response_events = [event for event in collector.events if collector.response_id(event) == rid]
            created = next(
                (event["_client_received_at_s"] for event in response_events if event["type"] == "response.created"),
                None,
            )
            done = next(
                (event["_client_received_at_s"] for event in response_events if event["type"] == "response.done"), None
            )
            timing["client_response_created_to_done_ms"] = (
                (done - created) * 1000 if created is not None and done is not None else None
            )
            timings[rid] = timing
        (output_dir / "timing.json").write_text(
            json.dumps(timings, indent=2),
            encoding="utf-8",
        )
        if audio := collector.audio_bytes():
            write_pcm16_wav(output_dir / "output.wav", audio, sample_rate_hz=driver.OUTPUT_SAMPLE_RATE_HZ)


@pytest.mark.skipif(
    not MODEL_PATH or not (Path(MODEL_PATH) / "tool_call.wav").is_file(),
    reason="set NEMOTRON_VOICECHAT_MODEL_PATH to a local checkpoint containing tool_call.wav",
)
@pytest.mark.advanced_model
@hardware_test(res={"cuda": ["H100", "B200"]}, num_cards=1)
@pytest.mark.parametrize("omni_server", SERVER_PARAMS, indirect=True)
@pytest.mark.parametrize(
    "random_delay_s,weather_delay_s", [(10, 0), (0, 25)], ids=["random-delay-10s", "weather-delay-25s"]
)
def test_delayed_tool_result_preserves_overlapping_user_input(
    omni_server, tmp_path: Path, random_delay_s: float, weather_delay_s: float
) -> None:
    asyncio.run(
        run_delayed_tool_result(
            url=f"ws://{omni_server.host}:{omni_server.port}/v1/realtime",
            model=MODEL_PATH,
            output_dir=tmp_path,
            random_delay_s=random_delay_s,
            weather_delay_s=weather_delay_s,
        )
    )
