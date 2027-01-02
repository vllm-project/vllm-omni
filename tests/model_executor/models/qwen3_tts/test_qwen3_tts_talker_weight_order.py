# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Regression tests for shuffled code-predictor shards (#13333).

``safetensors_load_strategy="eager"`` yields checkpoint order, which is not
the talker's module order.  ``AutoWeightsLoader`` only forwards adjacent
names to a child module, so one code-predictor layer's q/k/v and gate/up
shards could reach ``CodePredictorBaseModel.load_weights`` in separate calls
and its per-call fused-shard buffer raised ``incomplete fused shards``.
"""

from __future__ import annotations

import importlib.util
import itertools
import random
from pathlib import Path

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.tts]

_MODULE_PATH = (
    Path(__file__).resolve().parents[4] / "vllm_omni" / "model_executor" / "models" / "qwen3_tts" / "weight_order.py"
)


def _load_weight_order():
    # Load the helper directly: it has no vLLM imports, so this test runs on
    # a CPU-only environment without importing the model package.
    spec = importlib.util.spec_from_file_location("qwen3_tts_weight_order", _MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _talker_weights() -> list[tuple[str, str]]:
    """A small talker stream: fused-shard groups plus ordinary tensors."""
    weights: list[tuple[str, str]] = [
        ("talker.model.layers.0.self_attn.qkv_proj.weight", "t0"),
        ("talker.model.norm.weight", "n"),
        ("talker.codec_head.weight", "head"),
    ]
    for layer in range(2):
        prefix = f"talker.code_predictor.layers.{layer}"
        for shard in ("q_proj", "k_proj", "v_proj"):
            weights.append((f"{prefix}.self_attn.{shard}.weight", f"{layer}-{shard}"))
        for shard in ("gate_proj", "up_proj"):
            weights.append((f"{prefix}.mlp.{shard}.weight", f"{layer}-{shard}"))
    weights.append(("talker.code_predictor.lm_head.weight", "cp-head"))
    return weights


def _shuffled(seed: int) -> list[tuple[str, str]]:
    weights = _talker_weights()
    random.Random(seed).shuffle(weights)
    return weights


def _talker_child_groups(weights: list[tuple[str, str]]) -> list[str]:
    """Mirror AutoWeightsLoader._groupby_prefix below the talker prefix."""
    return [prefix for prefix, _ in itertools.groupby(name.split(".", 2)[1] for name, _ in weights)]


@pytest.mark.parametrize("seed", [0, 7, 1234])
def test_code_predictor_shards_are_one_contiguous_group(seed: int) -> None:
    module = _load_weight_order()
    shuffled = _shuffled(seed)
    ordered = list(module.group_code_predictor_weights(iter(shuffled)))

    groups = _talker_child_groups(ordered)
    assert groups.count("code_predictor") == 1
    assert groups[-1] == "code_predictor"

    assert sorted(name for name, _ in ordered) == sorted(name for name, _ in shuffled)


def test_code_predictor_shard_order_is_deterministic() -> None:
    module = _load_weight_order()
    first = [name for name, _ in module.group_code_predictor_weights(iter(_shuffled(3)))]
    second = [name for name, _ in module.group_code_predictor_weights(iter(_shuffled(99)))]
    assert first == second


def test_non_code_predictor_weights_keep_their_relative_order() -> None:
    module = _load_weight_order()
    shuffled = _shuffled(5)
    ordered = list(module.group_code_predictor_weights(iter(shuffled)))
    before = [name for name, _ in shuffled if not name.startswith("talker.code_predictor.")]
    after = [name for name, _ in ordered if not name.startswith("talker.code_predictor.")]
    assert after == before


def test_shuffled_fixture_would_split_the_old_stream() -> None:
    """Guard the regression data: the old pass-through stream must split."""
    for seed in (0, 7, 1234):
        assert _talker_child_groups(_shuffled(seed)).count("code_predictor") > 1
