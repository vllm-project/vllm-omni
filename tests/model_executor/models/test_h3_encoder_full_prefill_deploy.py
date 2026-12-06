# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""H3 distributed encoders always provide complete prompt conditioning."""

from pathlib import Path

import pytest

from vllm_omni.config.stage_config import load_deploy_config, resolve_deploy_yaml
from vllm_omni.distributed.omni_connectors import load_omni_transfer_config

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    "name",
    [
        "minimax_h3_disaggregated.yaml",
        "minimax_h3_disaggregated_decode.yaml",
        "minimax_h3_disaggregated_turbo.yaml",
        "minimax_h3_disaggregated_16card_agkv2.yaml",
        "minimax_h3_disaggregated_nixl.yaml",
        "minimax_h3_disaggregated_turbo_nixl.yaml",
    ],
)
def test_h3_encoder_deploy_preserves_full_conditioning(name):
    root = Path(__file__).resolve().parents[3]
    path = root / "vllm_omni/deploy" / name
    deploy = load_deploy_config(path)
    encoder = next(stage for stage in deploy.stages if stage.stage_id == 0)
    assert encoder.engine_extras["enable_prefix_caching"] is False
    assert encoder.engine_extras["enable_chunked_prefill"] is False


def test_default_separated_decoder_has_complete_transport_graph():
    root = Path(__file__).resolve().parents[3]
    path = root / "vllm_omni/deploy/minimax_h3_disaggregated_decode.yaml"
    transfer = load_omni_transfer_config(config_dict=resolve_deploy_yaml(path), deployment_scope="h3-deploy-test")
    assert set(transfer.connectors) == {("0", "1"), ("1", "2")}
