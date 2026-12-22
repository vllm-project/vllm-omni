# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import asyncio
import importlib
import json
import runpy
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
from websockets.exceptions import ConnectionClosed

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("preset", "expected_model", "expected_fps", "expected_frames", "expected_steps", "default_transition"),
    [
        ("Helios", "BestWishYsh/Helios-Distilled", 16, 429, 50, 3),
        ("Hy-Nomas", "tencent/Hy-Nomas-Diffusers", 24, 241, 8, 0),
    ],
)
def test_gradio_browser_preset(
    monkeypatch, preset, expected_model, expected_fps, expected_frames, expected_steps, default_transition
):
    directory = Path(__file__).resolve().parents[2] / "examples/online_serving/streaming_video_generation"
    monkeypatch.setitem(sys.modules, "gradio", SimpleNamespace(update=dict, Error=ValueError))
    demo = runpy.run_path(str(directory / "gradio_demo.py"))
    model, fps, frames, steps, scheduled = demo["_model_preset"](preset)
    assert (model, fps, frames, steps) == (
        expected_model,
        expected_fps,
        expected_frames,
        expected_steps,
    )
    assert bool(demo["_parse_prompt_updates_dataframe"](scheduled)) == (preset == "Helios")
    args = dict(
        host="localhost",
        port=8000,
        model=model,
        prompt="A forest",
        negative_prompt="",
        include_negative_prompt=False,
        width=640,
        height=384,
        fps=fps,
        num_frames=frames,
        num_inference_steps=steps,
        include_guidance_scale=True,
        guidance_scale=1,
        include_guidance_scale_2=False,
        guidance_scale_2=None,
        include_seed=True,
        seed=42,
        include_boundary_ratio=False,
        boundary_ratio=None,
        include_flow_shift=False,
        flow_shift=None,
        include_true_cfg_scale=False,
        true_cfg_scale=None,
        prompt_updates_df=[[0, "A bridge", None]],
        preset=preset,
    )
    if preset == "Hy-Nomas":
        args["model"] = "my-local-model"
    config = json.loads(demo["build_browser_stream_config"](**args)[0])
    assert config["payload"]["model"] == args["model"]
    assert "camera_controls" not in config["payload"]
    assert ("extra_params" in config["payload"]) == (preset == "Helios")
    assert config.get("camera_controls") == ("hy_nomas" if preset == "Hy-Nomas" else None)
    assert config["prompt_updates"] == [{"at": 0, "prompt": "A bridge", "transition_chunks": default_transition}]
    if preset == "Hy-Nomas":
        for transition in (0.5, 3):
            args["prompt_updates_df"] = [[0, "A bridge", transition]]
            with pytest.raises(ValueError, match="Transition Chunks to be 0"):
                demo["build_browser_stream_config"](**args)


def test_gradio_preset_switch_only_writes_group_visibility():
    pytest.importorskip("gradio", minversion="6.7.0")
    directory = Path(__file__).resolve().parents[2] / "examples/online_serving/streaming_video_generation"
    demo = runpy.run_path(str(directory / "gradio_demo.py"))["create_demo"]()
    config = demo.get_config_file()
    components = {component["id"]: component for component in config["components"]}
    preset = next(key for key, component in components.items() if component["props"].get("label") == "Model preset")
    switch = next(dep for dep in config["dependencies"] if dep["inputs"] == [preset])
    assert {components[key]["props"]["elem_id"] for key in switch["outputs"]} == {
        "streaming-video-helios",
        "streaming-video-hy-nomas",
    }
    start = next(dep for dep in config["dependencies"] if dep["api_name"] == "start_stream")
    labels = [components[key]["props"].get("label") for key in start["inputs"]]
    for label in ("Model", "FPS", "Num Frames", "Num Inference Steps"):
        assert labels.count(label) == 2
    assert sum(components[key]["type"] == "dataframe" for key in start["inputs"]) == 2


@pytest.mark.parametrize("closed", [False, True])
def test_heartbeat_uses_session_protocol_and_stops_on_disconnect(monkeypatch, mocker, closed):
    directory = Path(__file__).resolve().parents[2] / "examples/online_serving/streaming_video_generation"
    monkeypatch.syspath_prepend(str(directory))
    client = importlib.import_module("streaming_video_client")
    delays = []

    async def sleep(delay):
        delays.append(delay)
        if len(delays) > 1:
            raise asyncio.CancelledError

    websocket = mocker.Mock(send=mocker.AsyncMock(side_effect=ConnectionClosed(None, None) if closed else None))
    monkeypatch.setattr(client.asyncio, "sleep", sleep)

    async def run():
        if closed:
            await client._send_heartbeats(websocket, asyncio.Lock())
        else:
            with pytest.raises(asyncio.CancelledError):
                await client._send_heartbeats(websocket, asyncio.Lock())

    asyncio.run(run())
    websocket.send.assert_awaited_once()
    assert json.loads(websocket.send.call_args.args[0]) == {"type": "session.ping"}
    assert delays == ([10] if closed else [10, 10])
