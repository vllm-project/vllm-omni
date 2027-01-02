# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Rejection paths and the block predicate for partial HSDP sharding."""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.config.omni_config import _DIFFUSION_PARALLEL_CONFIG_ENGINE_FIELDS
from vllm_omni.diffusion.data import DiffusionParallelConfig
from vllm_omni.diffusion.distributed.hsdp import (
    HSDPInferenceConfig,
    apply_hsdp_to_model,
    prepare_hsdp_shard_context,
)
from vllm_omni.diffusion.models.minimax_h3.minimax_h3_transformer import MiniMaxH3DiTModel

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.cpu,
]


def _config(**overrides) -> DiffusionParallelConfig:
    kwargs = {"use_hsdp": True, "hsdp_shard_size": 4}
    kwargs.update(overrides)
    return DiffusionParallelConfig(**kwargs)


def test_default_shards_every_block() -> None:
    assert _config().hsdp_shard_layers == -1


def test_positive_layer_count_is_accepted() -> None:
    assert _config(hsdp_shard_layers=18).hsdp_shard_layers == 18


@pytest.mark.parametrize("bad", [-2, 0])
def test_invalid_layer_counts_are_rejected_by_the_config(bad: int) -> None:
    """Both values are rejected where the value is declared, not later by the model."""
    with pytest.raises(ValueError, match="hsdp_shard_layers"):
        _config(hsdp_shard_layers=bad)


def test_field_is_owned_by_the_engine_overrides() -> None:
    """An unowned field is dropped on the YAML path and rejected on the CLI path."""
    assert "hsdp_shard_layers" in _DIFFUSION_PARALLEL_CONFIG_ENGINE_FIELDS


class _ShardLimit:
    """Minimal host for the predicate, which reads only the layer limit."""

    _shard_layer_limit = 18
    _is_transformer_block = staticmethod(MiniMaxH3DiTModel._is_transformer_block)


def test_predicate_selects_only_the_leading_blocks() -> None:
    predicate = MiniMaxH3DiTModel._is_sharded_block.__get__(_ShardLimit())
    module = torch.nn.Identity()

    for name in ("blocks.0", "blocks.1", "blocks.17"):
        assert predicate(name, module) is True, name
    for name in ("blocks.18", "blocks.49", "blocks.x", "blocks.1.attn", "final_layer", "blocks"):
        assert predicate(name, module) is False, name


def test_hsdp_apply_rejects_a_model_without_the_predicate() -> None:
    """A model that shards every block must not accept the flag and then ignore it."""
    config = HSDPInferenceConfig(
        enabled=True,
        hsdp_replicate_size=1,
        hsdp_shard_size=4,
        hsdp_shard_layers=18,
    )
    with pytest.raises(ValueError, match="_is_sharded_block"):
        apply_hsdp_to_model(torch.nn.Identity(), config)


def test_pre_sharded_path_hits_the_same_guard() -> None:
    """The pre_sharded loader branch calls the context helper directly, not apply_hsdp_to_model."""
    with pytest.raises(ValueError, match="_is_sharded_block"):
        prepare_hsdp_shard_context(
            torch.nn.Identity(),
            HSDPInferenceConfig(
                enabled=True,
                hsdp_replicate_size=1,
                hsdp_shard_size=4,
                hsdp_shard_layers=18,
            ),
        )


def test_apply_rejects_a_layer_count_the_model_did_not_apply() -> None:
    """A model built with the default layout shards everything, so the wrapper must not pretend."""

    class _FullShard(torch.nn.Module):
        _is_sharded_block = staticmethod(MiniMaxH3DiTModel._is_sharded_block)

    with pytest.raises(ValueError, match="was requested but"):
        prepare_hsdp_shard_context(
            _FullShard(),
            HSDPInferenceConfig(
                enabled=True,
                hsdp_replicate_size=1,
                hsdp_shard_size=4,
                hsdp_shard_layers=18,
            ),
        )


def test_layers_without_hsdp_are_rejected_by_the_config() -> None:
    """Every diffusion model builds this config, so the coupling cannot live in one model."""
    with pytest.raises(ValueError, match="requires use_hsdp"):
        DiffusionParallelConfig(hsdp_shard_layers=18)


def _model_with_blocks(count: int) -> MiniMaxH3DiTModel:
    model = object.__new__(MiniMaxH3DiTModel)
    torch.nn.Module.__init__(model)
    model.blocks = torch.nn.ModuleList([torch.nn.Identity() for _ in range(count)])
    return model


def test_partial_wiring_shards_the_leading_blocks_only() -> None:
    """A typo here would shard every block and silently drop the resident tail."""
    model = _model_with_blocks(50)
    model._apply_partial_hsdp(18)

    assert model._shard_layer_limit == 18
    assert model._hsdp_shard_conditions == [model._is_sharded_block]
    inherited = list(type(model)._hsdp_ignored_modules)
    assert list(model._hsdp_ignored_modules) == [*inherited, *(f"blocks.{i}" for i in range(18, 50))]


def test_out_of_range_layer_counts_are_rejected() -> None:
    with pytest.raises(ValueError, match="exceeds the 50 DiT blocks"):
        MiniMaxH3DiTModel._check_shard_layers(51, 50)


def test_a_layer_count_equal_to_the_block_count_is_still_a_layout(monkeypatch) -> None:
    """Full-stack sharding must record the layout the loader compares against.

    ``hsdp_shard_layers == num_blocks`` leaves no resident tail, but the guard in
    ``prepare_hsdp_shard_context`` still compares the requested count with the one
    the model applied, so skipping the layout here fails startup for a valid count.
    """
    from tests.diffusion.models.minimax_h3.test_minimax_h3_quantization import (
        _FakeAttention,
        _FakeLinear,
        _small_od_config,
    )
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_blocks as blocks
    from vllm_omni.diffusion.models.minimax_h3 import minimax_h3_transformer as h3

    for owner, name in (
        (h3, "ColumnParallelLinear"),
        (h3, "RowParallelLinear"),
        (blocks, "ColumnParallelLinear"),
        (blocks, "MergedColumnParallelLinear"),
        (blocks, "QKVParallelLinear"),
        (blocks, "RowParallelLinear"),
    ):
        monkeypatch.setattr(owner, name, _FakeLinear)
    monkeypatch.setattr(blocks, "build_attention", _FakeAttention)
    monkeypatch.setattr(h3, "get_tensor_model_parallel_world_size", lambda: 1)

    od_config = _small_od_config()
    block_count = od_config.tf_model_config["num_layers"]
    od_config.parallel_config = SimpleNamespace(ulysses_degree=1, use_hsdp=True, hsdp_shard_layers=block_count)

    model = h3.MiniMaxH3DiTModel(od_config)

    assert model._shard_layer_limit == block_count
    assert list(model._hsdp_ignored_modules) == list(type(model)._hsdp_ignored_modules)

    # The loader forwards hsdp_shard_layers == block_count to prepare_hsdp_shard_context;
    # stop right after the guard by using a sentinel world group so no distributed mesh is needed.
    from vllm_omni.diffusion.distributed import hsdp as hsdp_module

    class _AfterGuardError(Exception):
        pass

    def _stop_after_guard():
        raise _AfterGuardError

    monkeypatch.setattr(hsdp_module, "get_world_group", _stop_after_guard)
    with pytest.raises(_AfterGuardError):
        prepare_hsdp_shard_context(
            model,
            HSDPInferenceConfig(
                enabled=True,
                hsdp_replicate_size=1,
                hsdp_shard_size=4,
                hsdp_shard_layers=block_count,
            ),
        )
