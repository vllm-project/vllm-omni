# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Registry, OpenPI protocol and opt-in real checkpoint coverage."""

import asyncio
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml
from fastapi import FastAPI, WebSocket
from fastapi.testclient import TestClient

from vllm_omni.config.resolver import resolve_omni_config
from vllm_omni.diffusion.data import OmniDiffusionConfig, resolve_model_class_name
from vllm_omni.diffusion.models.dm1_flash import DM1FlashPipeline
from vllm_omni.diffusion.models.dm1_flash.processor import CAMERAS
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.utils.hf_utils import is_diffusion_model
from vllm_omni.diffusion.worker.request_batch import DiffusionRequestBatch
from vllm_omni.entrypoints.openpi.connection import RobotRealtimeConnection
from vllm_omni.entrypoints.openpi.serving import ServingRealtimeRobotOpenPI
from vllm_omni.inputs.data import OmniDiffusionSamplingParams
from vllm_omni.outputs import OmniRequestOutput
from vllm_omni.protocol.numpy_msgpack import pack, unpack

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]
CONFIG = Path(__file__).resolve().parents[4] / "vllm_omni/deploy/dm1_flash.yaml"


class LocalPolicyEngine:
    """Use the real pipeline without requiring GPU workers or a listening port."""

    def __init__(self, pipeline=None):
        stage = yaml.safe_load(CONFIG.read_text())["stages"][0]
        self.model_config = stage["model_config"]
        self.default_sampling_params_list = [OmniDiffusionSamplingParams(**stage["default_sampling_params"])]
        self.pipeline = pipeline

    async def generate(self, prompt, request_id, sampling_params_list):
        request = OmniDiffusionRequest(prompt=prompt, request_id=request_id, sampling_params=sampling_params_list[0])
        result = await asyncio.to_thread(self.pipeline, DiffusionRequestBatch([request]))
        yield OmniRequestOutput.from_diffusion(
            request_id=request_id, images=[], multimodal_output=result.output, final_output_type="actions"
        )


@pytest.mark.parametrize(
    ("kind", "architectures"),
    [
        ("dm1_flash", None),
        ("dm1_flash", "DM1FlashForCausalLM"),
        ("dm1_flash", ["OtherForCausalLM"]),
        ("other", ["DM1FlashForCausalLM"]),
    ],
)
def test_unrelated_or_malformed_checkpoint(tmp_path, kind, architectures):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": kind, "architectures": architectures}))
    assert not is_diffusion_model(str(tmp_path))
    assert resolve_model_class_name(str(tmp_path)) != "DM1FlashPipeline"


def test_registry_and_openpi(tmp_path):
    kind = "dm1_flash"
    (tmp_path / "config.json").write_text(json.dumps({"model_type": kind, "architectures": ["DM1FlashForCausalLM"]}))
    assert is_diffusion_model(str(tmp_path))
    assert resolve_model_class_name(str(tmp_path)) == "DM1FlashPipeline"
    resolved = resolve_omni_config(
        str(tmp_path),
        trust_remote_code=False,
        deploy_config_path=str(CONFIG),
        cli_overrides={},
        stage_overrides=None,
        strategy_config_path=None,
    )
    assert resolved.pipeline_config.stages[0].final_output_type == "actions"
    assert len(resolved.stage_configs) == 1
    stage = resolved.stage_configs[0].diffusion_config
    assert stage.model_class_name == "DM1FlashPipeline"
    assert stage.model_config["policy_server_config"]["action_dim"] == 14
    config = OmniDiffusionConfig(model=str(tmp_path))
    config.enrich_config()
    assert config.model_class_name == "DM1FlashPipeline"
    with pytest.raises(ValueError, match="LFS"):
        DM1FlashPipeline(od_config=config)
    server = ServingRealtimeRobotOpenPI(LocalPolicyEngine())
    assert server.policy_server_config.to_dict()["camera_order"] == list(CAMERAS)
    request = server.build_request({"prompt": "pick", "seed": 12, "state": [0] * 14}, session_id="test", reset=True)
    assert request.sampling_params.seed == 12
    assert request.sampling_params.num_inference_steps == 10
    assert request.sampling_params.extra_args["robot_obs"]["prompt"] == "pick"
    bad = OmniRequestOutput.from_diffusion(
        request_id="invalid", images=[], multimodal_output={"actions": np.zeros((50, 64))}
    )
    with pytest.raises(ValueError):
        server._extract_actions(bad)


@pytest.mark.skipif("DM1_CHECKPOINT" not in os.environ, reason="requires real PiperX sample")
def test_policy_request(monkeypatch):
    from PIL import Image

    from vllm_omni.diffusion.models.pi.common import pipeline as helpers

    monkeypatch.setattr(helpers, "resolve_device", lambda: torch.device("cpu"))
    directory = Path(os.environ["DM1_CHECKPOINT"])
    ex = directory / "examples/piperx"
    pipeline = DM1FlashPipeline(od_config=OmniDiffusionConfig(model=str(directory)))
    server = ServingRealtimeRobotOpenPI(LocalPolicyEngine(pipeline))
    obs = {
        "images": {k: np.array(Image.open(ex / (k.split("_")[0] + ".png"))) for k in CAMERAS},
        "state": json.loads((ex / "states.json").read_text()),
        "prompt": "pick up the blue block",
        "seed": 42,
    }
    request = server.build_request(obs.copy(), session_id="test", reset=False)
    with pytest.raises(ValueError, match="one observation"):
        pipeline(DiffusionRequestBatch([request, request]))
    app = FastAPI()
    path = "/v1/realtime/robot/openpi"

    @app.websocket(path)
    async def openpi(websocket: WebSocket):
        await RobotRealtimeConnection(websocket, server).handle_connection()

    with TestClient(app) as client, client.websocket_connect(path) as ws:
        metadata = unpack(ws.receive_bytes())
        assert metadata["action_dim"] == 14
        assert metadata["supported_modes"] == ["no_cot"]
        ws.send_bytes(pack({**obs, "enable_cot": True}))
        assert unpack(ws.receive_bytes())["type"] == "error"
        ws.send_bytes(pack(obs))
        actions = unpack(ws.receive_bytes())
        assert isinstance(actions, np.ndarray), actions
        ws.send_bytes(pack({"endpoint": "reset"}))
        assert unpack(ws.receive_bytes())["status"] == "reset successful"
    assert actions.shape == (50, 14)
    assert np.isfinite(actions).all()
    assert np.logical_and(actions[:, 6::7] >= 0, actions[:, 6::7] <= 0.07).all()
    request.sampling_params.num_inference_steps = 9
    with pytest.raises(ValueError, match="ten flow steps"):
        pipeline(DiffusionRequestBatch([request]))
