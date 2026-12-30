# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for HSDP (Hybrid Sharded Data Parallel) configuration and utilities."""

import gc
import json
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
from torch.distributed.tensor import DeviceMesh, DTensor
from vllm.utils.network_utils import get_file_store_init_method

from vllm_omni.diffusion.data import DiffusionParallelConfig
from vllm_omni.diffusion.distributed import hsdp as hsdp_module
from vllm_omni.diffusion.distributed.hsdp import (
    HSDPInferenceConfig,
    _unshardable_parameters,
    shard_model,
)
from vllm_omni.diffusion.model_loader.diffusers_loader import DiffusersPipelineLoader

pytestmark = [pytest.mark.diffusion, pytest.mark.parallel, pytest.mark.cpu, pytest.mark.core_model]


class _PackedBlock(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(2, 2))
        self.packed_weight = nn.Parameter(torch.ones(2, 2, dtype=torch.uint8), requires_grad=False)
        self.input_global_scale = nn.Parameter(torch.tensor(1.0), requires_grad=False)


class _PackedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.block = _PackedBlock()
        self.root_weight = nn.Parameter(torch.ones(2))


@pytest.fixture(scope="module")
def cpu_process_group():
    if dist.is_initialized():
        yield
        return

    dist.init_process_group("gloo", rank=0, world_size=1, init_method=get_file_store_init_method())
    try:
        yield
    finally:
        dist.destroy_process_group()
        gc.collect()


def test_hsdp_keeps_packed_and_scalar_parameters_local(cpu_process_group):
    # Default behavior, used by every non-pre-sharded model: unchanged.
    model = _PackedModel()
    ignored_params = _unshardable_parameters(model)
    expected_ignored = {model.block.packed_weight, model.block.input_global_scale}
    assert ignored_params == expected_ignored

    packed_weight = model.block.packed_weight
    input_global_scale = model.block.input_global_scale
    shard_model(
        model,
        mesh=DeviceMesh("cpu", [0]),
        hsdp_shard_conditions=[lambda name, _module: name == "block"],
        ignored_params=ignored_params,
    )

    assert isinstance(model.block.weight, DTensor)
    assert isinstance(model.root_weight, DTensor)
    assert model.block.packed_weight is packed_weight
    assert model.block.input_global_scale is input_global_scale
    assert not isinstance(model.block.packed_weight, DTensor)
    assert not isinstance(model.block.input_global_scale, DTensor)


def test_hsdp_shards_packed_and_keeps_scalar_parameters_local_when_requested(cpu_process_group):
    # Opt-in used by the pre-sharded checkpoint-proxy loader.
    model = _PackedModel()
    ignored_params = _unshardable_parameters(model, shard_non_floating=True)
    assert ignored_params == {model.block.input_global_scale}

    packed_values = torch.arange(4, dtype=torch.uint8).reshape(2, 2) * 37
    model.block.packed_weight.data.copy_(packed_values)
    input_global_scale = model.block.input_global_scale
    shard_model(
        model,
        mesh=DeviceMesh("cpu", [0]),
        # unshard() needs a real policy; bf16 gathers must not touch the uint8 bytes.
        mp_policy=MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32),
        hsdp_shard_conditions=[lambda name, _module: name == "block"],
        ignored_params=ignored_params,
    )

    assert isinstance(model.block.weight, DTensor)
    assert isinstance(model.root_weight, DTensor)
    assert isinstance(model.block.packed_weight, DTensor)
    assert model.block.packed_weight.dtype == torch.uint8
    assert model.block.input_global_scale is input_global_scale
    assert not isinstance(model.block.input_global_scale, DTensor)

    # A gather must return the packed bytes unchanged (no mixed-precision cast).
    model.block.unshard()
    gathered = model.block.packed_weight
    assert not isinstance(gathered, DTensor)
    assert gathered.dtype == torch.uint8
    torch.testing.assert_close(gathered, packed_values, rtol=0, atol=0)
    model.block.reshard()


def test_hsdp_resolves_nested_ignored_module_and_preserves_mixed_dtypes(
    cpu_process_group,
    monkeypatch: pytest.MonkeyPatch,
):
    class Group:
        world_size = 1
        rank_in_group = 0
        device_group = dist.group.WORLD

    class MixedDtypeModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.Module()
            self.layers.sharded = nn.Linear(2, 2, dtype=torch.bfloat16)
            self.layers.ignored = nn.Linear(2, 2, dtype=torch.float32)
            self._hsdp_shard_conditions = [lambda name, _module: name == "layers.sharded"]
            self._hsdp_ignored_modules = ["layers.ignored"]
            self._hsdp_preserve_parameter_dtypes = True

    group = Group()
    monkeypatch.setattr(hsdp_module, "get_world_group", lambda: group)
    monkeypatch.setattr(
        hsdp_module,
        "_create_hsdp_mesh",
        lambda **_kwargs: DeviceMesh("cpu", [0]),
    )

    model = MixedDtypeModel()
    ignored_weight = model.layers.ignored.weight
    hsdp_module.apply_hsdp_to_model(
        model,
        HSDPInferenceConfig(
            enabled=True,
            hsdp_shard_size=1,
            param_dtype=torch.float16,
        ),
        target_device=torch.device("cpu"),
    )

    assert model.layers.ignored.weight is ignored_weight
    assert not isinstance(model.layers.ignored.weight, DTensor)
    assert model.layers.ignored.weight.dtype == torch.float32
    assert isinstance(model.layers.sharded.weight, DTensor)
    assert model.layers.sharded.weight.dtype == torch.bfloat16


class TestHSDPInferenceConfig:
    """Tests for HSDPInferenceConfig dataclass."""

    def test_default_values(self):
        """Test default configuration values."""
        config = HSDPInferenceConfig()
        assert config.enabled is False
        assert config.hsdp_replicate_size == 1
        assert config.hsdp_shard_size == -1

    def test_custom_values(self):
        """Test custom configuration values."""
        config = HSDPInferenceConfig(
            enabled=True,
            hsdp_replicate_size=2,
            hsdp_shard_size=4,
        )
        assert config.enabled is True
        assert config.hsdp_replicate_size == 2
        assert config.hsdp_shard_size == 4


class TestDiffusionParallelConfigHSDP:
    """Tests for HSDP settings in DiffusionParallelConfig."""

    def test_hsdp_disabled_by_default(self):
        """HSDP should be disabled by default."""
        config = DiffusionParallelConfig()
        assert config.use_hsdp is False
        assert config.hsdp_shard_size == -1
        assert config.hsdp_replicate_size == 1

    def test_hsdp_auto_shard_size(self):
        """Test auto-calculation of hsdp_shard_size when use_hsdp=True."""
        # ulysses_degree=4 -> world_size=4
        # hsdp_shard_size should be auto-calculated as 4 // 1 = 4
        config = DiffusionParallelConfig(
            ulysses_degree=4,
            use_hsdp=True,
        )
        assert config.world_size == 4
        assert config.hsdp_shard_size == 4
        assert config.hsdp_replicate_size == 1

    def test_hsdp_auto_shard_size_fails_standalone(self):
        """Test that auto-calculate fails when other parallelism is all 1."""
        # When all other parallelism is 1, cannot auto-calculate
        # User must specify hsdp_shard_size explicitly
        with pytest.raises(ValueError, match="Cannot auto-calculate hsdp_shard_size"):
            DiffusionParallelConfig(
                use_hsdp=True,
                # All other parallelism defaults to 1
            )

    def test_hsdp_standalone_mode(self):
        """Test standalone HSDP (HSDP without other parallelism)."""
        # Standalone HSDP: all other parallelism=1, explicit shard_size
        config = DiffusionParallelConfig(
            use_hsdp=True,
            hsdp_shard_size=4,  # Explicit shard size
            hsdp_replicate_size=1,
        )
        # world_size should be determined by HSDP
        assert config.world_size == 4
        assert config.hsdp_shard_size == 4
        assert config.hsdp_replicate_size == 1

    def test_hsdp_standalone_with_replicate(self):
        """Test standalone HSDP with replication."""
        config = DiffusionParallelConfig(
            use_hsdp=True,
            hsdp_shard_size=4,
            hsdp_replicate_size=2,
        )
        # world_size = shard_size * replicate_size
        assert config.world_size == 8
        assert config.hsdp_shard_size == 4
        assert config.hsdp_replicate_size == 2

    def test_hsdp_with_replicate(self):
        """Test HSDP with replication (hybrid mode) combined with other parallelism."""
        # world_size=8, replicate=2 -> shard_size should be 4
        config = DiffusionParallelConfig(
            ulysses_degree=8,
            use_hsdp=True,
            hsdp_replicate_size=2,
        )
        assert config.world_size == 8
        assert config.hsdp_shard_size == 4
        assert config.hsdp_replicate_size == 2

    def test_hsdp_explicit_shard_size_valid(self):
        """Test explicit hsdp_shard_size that matches world_size."""
        config = DiffusionParallelConfig(
            ulysses_degree=4,
            use_hsdp=True,
            hsdp_shard_size=4,
            hsdp_replicate_size=1,
        )
        assert config.hsdp_shard_size == 4

    def test_hsdp_explicit_shard_size_invalid(self):
        """Test that invalid HSDP dimensions raise an error when combined with other parallelism."""
        with pytest.raises(ValueError, match="HSDP dimensions"):
            DiffusionParallelConfig(
                ulysses_degree=4,  # world_size=4
                use_hsdp=True,
                hsdp_shard_size=3,  # 1 * 3 != 4
                hsdp_replicate_size=1,
            )

    def test_hsdp_replicate_size_exceeds_world_size(self):
        """Test that replicate_size > world_size raises an error."""
        with pytest.raises(ValueError, match="replicate_size.*must evenly divide world_size"):
            DiffusionParallelConfig(
                ulysses_degree=4,  # world_size=4
                use_hsdp=True,
                hsdp_replicate_size=8,  # 8 > 4, invalid
            )

    def test_hsdp_combined_world_size(self):
        """Test that combined HSDP matches other parallelism world_size."""
        config_no_hsdp = DiffusionParallelConfig(ulysses_degree=4)
        config_with_hsdp = DiffusionParallelConfig(
            ulysses_degree=4,
            use_hsdp=True,
            hsdp_shard_size=4,
        )
        # When combined with other parallelism, world_size should match
        assert config_no_hsdp.world_size == config_with_hsdp.world_size == 4

    def test_hsdp_standalone_world_size(self):
        """Test that standalone HSDP determines world_size."""
        config_hsdp = DiffusionParallelConfig(
            use_hsdp=True,
            hsdp_shard_size=8,
        )
        # Standalone HSDP: world_size is determined by HSDP
        assert config_hsdp.world_size == 8

    def test_hsdp_data_parallel_exposes_one_request_lane_per_rank(self):
        config = DiffusionParallelConfig(
            use_hsdp=True,
            hsdp_data_parallel=True,
            hsdp_shard_size=8,
        )

        assert config.world_size == 8
        assert config.data_parallel_size == 8
        assert config.text_encoder_tp_size == 1

    def test_hsdp_data_parallel_requires_hsdp(self):
        with pytest.raises(ValueError, match="requires use_hsdp=True"):
            DiffusionParallelConfig(hsdp_data_parallel=True)

    def test_hsdp_data_parallel_rejects_other_model_parallelism(self):
        with pytest.raises(ValueError, match="parallel sizes to all be 1"):
            DiffusionParallelConfig(
                use_hsdp=True,
                hsdp_data_parallel=True,
                hsdp_shard_size=2,
                cfg_parallel_size=2,
            )

    @pytest.mark.parametrize("text_encoder_tp_size", [2, 4, 8])
    def test_hsdp_data_parallel_rejects_text_encoder_tp(self, text_encoder_tp_size):
        with pytest.raises(ValueError, match="hsdp_data_parallel requires text_encoder_tp_size to be 1"):
            DiffusionParallelConfig(
                use_hsdp=True,
                hsdp_data_parallel=True,
                hsdp_shard_size=8,
                text_encoder_tp_size=text_encoder_tp_size,
            )

    def test_hsdp_allows_text_encoder_tp(self):
        config = DiffusionParallelConfig(
            use_hsdp=True,
            hsdp_shard_size=8,
            text_encoder_tp_size=2,
        )

        assert config.world_size == 8
        assert config.data_parallel_size in (None, 1)
        assert config.text_encoder_tp_size == 2

    def test_hsdp_data_parallel_rejects_vae_patch_parallel(self):
        with pytest.raises(ValueError, match="vae_patch_parallel_size to be 1"):
            DiffusionParallelConfig(
                use_hsdp=True,
                hsdp_data_parallel=True,
                hsdp_shard_size=8,
                vae_patch_parallel_size=8,
            )

    def test_hsdp_cannot_use_with_tp(self):
        """Test that HSDP and Tensor Parallelism cannot be used together."""
        with pytest.raises(ValueError, match="not compatible with TP"):
            DiffusionParallelConfig(
                tensor_parallel_size=2,
                use_hsdp=True,
                hsdp_shard_size=4,
            )

    def test_hsdp_cannot_use_with_dp(self):
        """Test that HSDP and Data Parallelism cannot be used together."""
        with pytest.raises(ValueError, match="not compatible with DP"):
            DiffusionParallelConfig(
                data_parallel_size=2,
                use_hsdp=True,
                hsdp_shard_size=4,
            )

    def test_from_dict_with_hsdp(self):
        """Test creating config from dict with HSDP settings."""
        config = DiffusionParallelConfig.from_dict(
            {
                "ulysses_degree": 4,
                "use_hsdp": True,
                "hsdp_replicate_size": 2,
            }
        )
        assert config.use_hsdp is True
        assert config.hsdp_replicate_size == 2
        assert config.hsdp_shard_size == 2  # auto: 4 // 2


class TestHSDPShardConditions:
    """Tests for _hsdp_shard_conditions matching logic."""

    @staticmethod
    def _is_transformer_block(name: str, module: nn.Module) -> bool:
        """Example shard condition matching transformer blocks."""
        return "blocks" in name and name.split(".")[-1].isdigit()

    def test_condition_matches_blocks(self):
        """Test that condition matches transformer block patterns."""
        cond = self._is_transformer_block
        # Should match
        assert cond("blocks.0", nn.Linear(10, 10)) is True
        assert cond("blocks.15", nn.Linear(10, 10)) is True
        assert cond("transformer.blocks.0", nn.Linear(10, 10)) is True
        # Should not match
        assert cond("blocks", nn.Linear(10, 10)) is False
        assert cond("blocks.norm", nn.Linear(10, 10)) is False
        assert cond("embeddings", nn.Linear(10, 10)) is False

    def test_model_with_shard_conditions(self):
        """Test model with _hsdp_shard_conditions attribute."""

        class MockModel(nn.Module):
            @staticmethod
            def _is_block(name: str, module: nn.Module) -> bool:
                return name.startswith("blocks.") and name.split(".")[-1].isdigit()

            _hsdp_shard_conditions = [_is_block]

            def __init__(self):
                super().__init__()
                self.blocks = nn.ModuleList([nn.Linear(10, 10) for _ in range(2)])

        model = MockModel()
        conditions = getattr(model, "_hsdp_shard_conditions", None)
        assert conditions is not None
        assert len(conditions) == 1

        # Verify conditions work on actual model modules
        matched = []
        for name, module in model.named_modules():
            if any(cond(name, module) for cond in conditions):
                matched.append(name)
        assert "blocks.0" in matched
        assert "blocks.1" in matched


def test_pre_sharded_to_empty_materializes_fsdp_internal_storage(cpu_process_group):
    with torch.device("meta"):
        model = nn.Module()
        model.transformer = nn.Sequential(nn.Linear(2, 2, bias=False))
    model.transformer.register_buffer("scratch", torch.tensor([3.0]), persistent=False)
    shard_model(
        model.transformer,
        mesh=DeviceMesh("cpu", [0]),
        hsdp_shard_conditions=[lambda name, _module: name == "0"],
    )

    load_plan = SimpleNamespace(
        roots=[SimpleNamespace(name="transformer", module=model.transformer)],
        groups=[SimpleNamespace(module=model.transformer[0])],
        binding_names=frozenset({"transformer.0.weight"}),
    )
    sharded_weight = model.transformer[0].weight

    DiffusersPipelineLoader._materialize_pre_sharded_hsdp_state(model, load_plan, torch.device("cpu"))

    fsdp_param = fully_shard.state(model.transformer[0])._fsdp_param_group.fsdp_params[0]
    assert model.transformer[0].weight is sharded_weight
    assert model.transformer[0].weight.to_local().device.type == "cpu"
    assert fsdp_param._sharded_param_data.device.type == "cpu"
    assert (
        fsdp_param._sharded_param_data.untyped_storage().data_ptr()
        == model.transformer[0].weight.to_local().untyped_storage().data_ptr()
    )
    assert torch.equal(model.transformer.scratch, torch.tensor([3.0]))


@pytest.mark.parametrize("block_load_opt_in", [False, True], ids=["direct", "block_local"])
def test_pre_sharded_load_restores_checkpoint_values(cpu_process_group, tmp_path, monkeypatch, block_load_opt_in):
    from safetensors.torch import save_file
    from vllm.config.load import LoadConfig

    from vllm_omni.diffusion.distributed import hsdp as hsdp_module
    from vllm_omni.diffusion.models.utils import release_module_parameters_to_meta

    class Transformer(nn.Module):
        _hsdp_shard_conditions = [lambda name, module: name == "block"]
        _hsdp_pre_sharded_block_load = block_load_opt_in
        _hsdp_ignored_modules = ["time_embedder"]

        def __init__(self):
            super().__init__()
            self.block = nn.Linear(3, 4, bias=False)
            self.time_embedder = nn.Linear(2, 2, bias=False, dtype=torch.bfloat16)
            self.root_weight = nn.Parameter(torch.zeros(2))
            if block_load_opt_in:
                self.packed_weight = nn.Parameter(torch.zeros(2, 3, dtype=torch.uint8), requires_grad=False)
                self.w13_weight_scale = nn.Parameter(torch.zeros(2, 2), requires_grad=False)
            self.register_buffer("scratch", torch.tensor([7.0]), persistent=False)
            release_module_parameters_to_meta(self.block)

        def post_load_weights(self):
            self.time_embedder.to(torch.float32)

    model = nn.Module()
    model.transformer = Transformer()
    model.vae = nn.Linear(2, 2)
    tensors = {
        "block.weight": torch.arange(12, dtype=torch.float32).reshape(4, 3),
        "root_weight": torch.tensor([2.0, 3.0]),
        "time_embedder.weight": torch.arange(4, dtype=torch.bfloat16).reshape(2, 2),
    }
    if block_load_opt_in:
        tensors["packed_weight"] = torch.tensor([[0, 17, 255], [128, 1, 254]], dtype=torch.uint8)
        tensors["w13_weight_scale"] = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    save_file(tensors, str(tmp_path / "model.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, "model.safetensors")})
    )
    # A same-key variant in the directory must not override the planned file.
    save_file({"root_weight": torch.zeros_like(tensors["root_weight"])}, str(tmp_path / "zz-unplanned.safetensors"))
    model.weights_sources = [DiffusersPipelineLoader.ComponentSource(str(tmp_path), None, None, "transformer.", False)]
    config = SimpleNamespace(
        dtype=torch.float32,
        quantization_config=None,
        lora_path=None,
        hsdp_weight_load_strategy="pre_sharded",
        num_weight_load_threads=1,
        model="",
        parallel_config=SimpleNamespace(
            use_hsdp=True,
            hsdp_replicate_size=1,
            hsdp_shard_size=1,
            hsdp_shard_layers=-1,
            tensor_parallel_size=1,
        ),
    )
    loader = DiffusersPipelineLoader(LoadConfig(), config)
    monkeypatch.setattr(loader, "_init_from_load_format", lambda *args, **kwargs: model)
    monkeypatch.setattr(hsdp_module, "get_world_group", lambda: SimpleNamespace(world_size=1, rank_in_group=0))
    monkeypatch.setattr(hsdp_module, "current_omni_platform", SimpleNamespace(device_type="cpu"))
    loaded = loader._load_model_with_hsdp(torch.device("cpu"))
    assert loaded is model
    for name, expected in tensors.items():
        actual = dict(model.transformer.named_parameters())[name]
        if name.startswith("time_embedder."):
            assert not isinstance(actual, DTensor)
            assert actual.dtype == torch.float32
            torch.testing.assert_close(actual, expected.float())
        elif name == "w13_weight_scale":
            assert not isinstance(actual, DTensor)
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)
        else:
            assert isinstance(actual, DTensor)
            assert actual.dtype == expected.dtype
            torch.testing.assert_close(actual.to_local(), expected, rtol=0, atol=0)
    torch.testing.assert_close(model.transformer.scratch, torch.tensor([7.0]))
