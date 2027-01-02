# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import copy
import itertools
from dataclasses import replace
from multiprocessing.reduction import ForkingPickler
from types import SimpleNamespace

import pytest

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.weight_management import policy
from vllm_omni.diffusion.weight_management.startup import execution_offload_facts

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.mark.parametrize(
    "collective,encoder,module",
    [values for values in itertools.product([False, True], repeat=3) if values[0] or not values[1]],
)
def test_facts_report_each_policy_dimension(collective, encoder, module):
    components = {}
    if collective:
        components["text_encoder" if encoder else "dit"] = {"mode": "layer", "weight_transfer": "allgather"}
    if module:
        components["vae"] = {"mode": "module"}
    config = SimpleNamespace(weight_backend="unified", diffusion_offload_policy={"components": components})
    if not components:
        config.diffusion_offload_policy = None
    facts = execution_offload_facts(config)
    assert (facts.weight_collectives, facts.text_encoder_allgather, facts.whole_component_offload) == (
        collective,
        encoder,
        module,
    )


def test_name_allgather_is_conservatively_an_encoder():
    config = OmniDiffusionConfig(
        weight_backend="unified",
        diffusion_offload_policy={"components": {"transformer": {"mode": "layer", "weight_transfer": "allgather"}}},
    )
    assert execution_offload_facts(config).text_encoder_allgather


def test_cached_policy_transport_and_real_config_override():
    config = OmniDiffusionConfig(weight_backend="unified", diffusion_offload="module")
    expected = policy.cached_policy(config)
    for transported in (copy.deepcopy(config), ForkingPickler.loads(ForkingPickler.dumps(config))):
        assert policy.cached_policy(transported) == expected
    changed = replace(config, diffusion_offload="layerwise")
    assert not execution_offload_facts(changed).whole_component_offload
    assert execution_offload_facts(config).whole_component_offload


@pytest.mark.parametrize("model,expected", [("MiniMaxH3Pipeline", 3), ("UnmigratedPipeline", 0)])
def test_legacy_pending_count_resolves_once_at_startup(model, expected, caplog):
    config = OmniDiffusionConfig(
        weight_backend="unified",
        model_class_name=model,
        enable_distributed_layerwise_offload=True,
        dlo_use_allgather=False,
        dlo_resident_layers=3,
    )
    unresolved = policy.cached_policy(config)
    resolved = policy.startup_policy(config, log=True)
    dit = next(selector.setting for selector in resolved.selectors if selector.key == "dit")
    assert dit.resident_layers == expected
    assert resolved.pending_resident_layers == 0
    assert unresolved.pending_resident_layers == 3
    assert ("legacy_resident_ignored" in caplog.text) is (expected == 0)
    assert ("legacy_vae_hint" in caplog.text) is (model == "MiniMaxH3Pipeline")
