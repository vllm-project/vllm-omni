# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Native Ming-Image text-to-image smoke test on Ascend."""

import os
from dataclasses import dataclass

import pytest
import torch
from transformers.integrations.sdpa_attention import sdpa_attention_forward

from tests.helpers.mark import hardware_test
from tests.helpers.runtime import OmniServerParams
from tests.helpers.stage_config import get_deploy_config_path
from vllm_omni.diffusion.models.ming_flash_omni.condition_encoder import MingConditionEncoder
from vllm_omni.platforms import current_omni_platform
from vllm_omni.transformers_utils.configs.ming_flash_omni import MingImageGenConfig

pytestmark = [pytest.mark.full_model, pytest.mark.omni, pytest.mark.diffusion]

MODEL = os.environ.get("MING_IMAGE_TEST_MODEL", "inclusionAI/Ming-Image-0.1-Design")
REVISION = "c57c49689d12ef7d4e24a170014f1dc43d3ce258"


@dataclass
class _NpuSdpaConnectorOutput:
    hidden_states: list[torch.Tensor]


def _build_request(model: str, prompt: str) -> dict[str, object]:
    return {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "modalities": ["image"],
        "extra_body": {
            "height": 1024,
            "width": 1024,
            "num_inference_steps": 12,
            "guidance_scale": 1.0,
            "seed": 42,
        },
    }


@hardware_test(res={"npu": "A3"}, num_cards=2)
@pytest.mark.parametrize(
    "omni_server",
    [
        OmniServerParams(
            model=MODEL,
            stage_config_path=get_deploy_config_path("ming_image.yaml"),
            server_args=["--revision", REVISION],
            env_dict={"VLLM_WORKER_MULTIPROC_METHOD": "spawn"},
        )
    ],
    indirect=True,
)
def test_text_to_rgba(omni_server, online_client):
    primary_request = _build_request(omni_server.model, "A clean editorial botanical poster")
    first_response = online_client.send_diffusion_request(primary_request)
    second_response = online_client.send_diffusion_request(primary_request)
    alternate_response = online_client.send_diffusion_request(
        _build_request(omni_server.model, "A crimson geometric circle centered on a dark navy background")
    )

    assert len(first_response[0].images) == 1
    assert len(second_response[0].images) == 1
    assert len(alternate_response[0].images) == 1

    first_image = first_response[0].images[0]
    second_image = second_response[0].images[0]
    alternate_image = alternate_response[0].images[0]

    for image in (first_image, second_image, alternate_image):
        assert image.mode == "RGBA"
        assert image.size == (1024, 1024)
        assert any(low != high for low, high in image.convert("RGB").getextrema())

    assert first_image.tobytes() == second_image.tobytes()
    assert first_image.tobytes() != alternate_image.tobytes()


@hardware_test(res={"npu": "A3"}, num_cards=1)
def test_query_connector_sdpa_mask_on_npu():
    assert current_omni_platform.is_npu()
    device = torch.device("npu:0")

    class _NpuSdpaConnector(torch.nn.Module):
        def forward(
            self,
            inputs_embeds: torch.Tensor,
            attention_mask: torch.Tensor,
            use_cache: bool,
            output_hidden_states: bool,
            return_dict: bool,
        ) -> _NpuSdpaConnectorOutput:
            assert not use_cache and output_hidden_states and return_dict
            query = torch.zeros_like(inputs_embeds)[:, None]
            value = inputs_embeds[:, None]
            result, _ = sdpa_attention_forward(self, query, query, value, attention_mask, is_causal=False)
            return _NpuSdpaConnectorOutput(hidden_states=[result.flatten(2)])

    encoder = MingConditionEncoder(MingImageGenConfig(text_encoder_norm=False), normalize_output=False)
    encoder.connector = _NpuSdpaConnector()
    hidden = torch.arange(1, 4, device=device, dtype=torch.bfloat16).view(1, 3, 1).expand(1, 3, 64).contiguous()
    for mask in (None, torch.ones((1, 3), device=device)):
        actual = encoder(hidden, attention_mask=mask).cpu()
        torch.testing.assert_close(actual, torch.full_like(actual, 2), rtol=0, atol=0.015625)
