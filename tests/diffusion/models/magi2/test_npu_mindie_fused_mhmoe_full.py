# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""CPU unit tests for the T3/S05 fused_mhmoe full-pipeline adapter wiring."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[4]
ADAPTER_PATH = REPO_ROOT / "vllm_omni" / "diffusion" / "models" / "magi2" / "layers" / "npu" / "mindie_fused_mhmoe.py"


def _load_adapter_module():
    spec = importlib.util.spec_from_file_location("magi2_mindie_fused_mhmoe_full_under_test", ADAPTER_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


adapter_mod = _load_adapter_module()


class _FakeParallelConfig:
    def __init__(self, *, world_size=4, head_groups=2, rank=0):
        self.world_size = world_size
        self.head_groups = head_groups
        self.rank = rank
        self.weight_mode = "replicated"
        self.gather_group = None
        self.exchange_group = None

    @property
    def position_size(self):
        return self.world_size // self.head_groups

    @property
    def group_id(self):
        return 0

    @property
    def position(self):
        return 0

    def validate_for(self, config):
        return None


class _FakeSpec:
    def __init__(self, w_fc1, w_fc2, modality_group_sizes=None):
        assert w_fc1.is_contiguous() and w_fc2.is_contiguous()
        self.w_fc1 = w_fc1
        self.w_fc2 = w_fc2
        self.modality_group_sizes = modality_group_sizes


def _make_full_layer():
    hidden = 3072
    heads = 12
    head_dim = 256
    experts = 4
    local_heads = 6
    folder = SimpleNamespace(
        split_linear=SimpleNamespace(
            weight=torch.full((hidden, hidden), 1.0, dtype=torch.bfloat16),
            bias=None,
            tp_group=SimpleNamespace(world_size=1),
        ),
        merge_linear=SimpleNamespace(
            weight=torch.full((hidden, hidden), 2.0, dtype=torch.bfloat16),
            bias=None,
            tp_group=SimpleNamespace(world_size=1),
        ),
        shared_expert_fc1=SimpleNamespace(
            weight=torch.full((2560, hidden), 3.0, dtype=torch.bfloat16),
            bias=None,
            num_experts=1,
        ),
        shared_expert_fc2=SimpleNamespace(
            weight=torch.full((hidden, 1280), 4.0, dtype=torch.bfloat16),
            bias=None,
            num_experts=1,
        ),
        modality_specific_shared_expert_fc1=SimpleNamespace(
            weight=torch.full((3 * 2560, hidden), 5.0, dtype=torch.bfloat16),
            bias=None,
            num_experts=3,
        ),
        modality_specific_shared_expert_fc2=SimpleNamespace(
            weight=torch.full((3 * hidden, 1280), 6.0, dtype=torch.bfloat16),
            bias=None,
            num_experts=3,
        ),
    )
    layer = SimpleNamespace(
        config=SimpleNamespace(
            hidden_size=hidden,
            num_heads=heads,
            num_experts=experts,
            top_k=2,
            expert_intermediate_size=1280,
            params_dtype=torch.bfloat16,
            score_func="sigmoid",
            route_norm=True,
            route_scale=4.9,
            head_parallel_size=2,
            gather_weight=False,
        ),
        num_heads=heads,
        num_experts=experts,
        top_k=2,
        d_head=head_dim,
        d_expert=1280,
        W_gate=torch.empty(local_heads * experts, head_dim, 1280, dtype=torch.bfloat16),
        W_up=torch.empty(local_heads * experts, head_dim, 1280, dtype=torch.bfloat16),
        W_down=torch.empty(local_heads * experts, 1280, head_dim, dtype=torch.bfloat16),
        gate=torch.empty(local_heads * experts, head_dim),
        router=SimpleNamespace(
            expert_bias=torch.zeros(local_heads * experts),
            expert_bias_ema=torch.zeros(local_heads * experts),
        ),
        local_num_heads=local_heads,
        local_flatten_num_experts=local_heads * experts,
        layer_id=0,
        full_layer=folder,
    )
    return layer, folder


def _patch_entry(monkeypatch):
    captured = {}

    def fake_entry(hidden_states, **kwargs):
        captured["call"] = kwargs
        return torch.zeros_like(hidden_states)

    mindiesd = SimpleNamespace(
        MHMoEParallelConfig=_FakeParallelConfig,
        MHMoEConfig=lambda **kwargs: SimpleNamespace(**kwargs),
        MHMoEWeightRef=lambda **kwargs: SimpleNamespace(**kwargs),
        SharedExpertSpec=_FakeSpec,
    )
    monkeypatch.setattr(adapter_mod, "_load_fused_mhmoe_entry", lambda: (mindiesd, fake_entry))
    return captured


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv(adapter_mod.FUSED_MHMOE_ENV, raising=False)
    monkeypatch.delenv("MAGI2_ROUTER_BIAS_SOURCE", raising=False)


def test_t3_adapter_full_pipeline_builds_stacked_shared_weights_per_call(monkeypatch):
    captured = _patch_entry(monkeypatch)
    layer, folder = _make_full_layer()
    adapter = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer, parallel_config=_FakeParallelConfig())
    assert adapter.split_weight.data_ptr() == folder.split_linear.weight.data_ptr()
    assert adapter.merge_weight.data_ptr() == folder.merge_linear.weight.data_ptr()
    assert adapter.shared_fc1.data_ptr() == folder.shared_expert_fc1.weight.data_ptr()
    assert adapter.modality_fc2.data_ptr() == folder.modality_specific_shared_expert_fc2.weight.data_ptr()

    hidden = torch.zeros(2, 3072, dtype=torch.bfloat16)
    out = adapter.forward_full(hidden, [1, 1, 0])
    assert out.shape == (2, 3072)
    call = captured["call"]
    assert "pipeline" not in call
    assert call["split_weight"].data_ptr() == folder.split_linear.weight.data_ptr()
    assert call["merge_weight"].data_ptr() == folder.merge_linear.weight.data_ptr()
    spec = call["shared_expert"]
    assert spec.w_fc1.shape == (4, 2560, 3072)
    assert spec.w_fc2.shape == (4, 3072, 1280)
    assert spec.modality_group_sizes == (1, 1, 0)
    # index 0 is the global shared expert, 1..3 are the modality experts.
    assert spec.w_fc1[0].float().unique().tolist() == [3.0]
    assert spec.w_fc1[1].float().unique().tolist() == [5.0]
    assert spec.w_fc1[3].float().unique().tolist() == [5.0]
    assert spec.w_fc2[0].float().unique().tolist() == [4.0]
    assert spec.w_fc2[2].float().unique().tolist() == [6.0]


def test_t3_adapter_full_pipeline_validation(monkeypatch):
    _patch_entry(monkeypatch)
    layer, folder = _make_full_layer()
    adapter = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer, parallel_config=_FakeParallelConfig())
    hidden = torch.zeros(2, 3072, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="modality_group_sizes"):
        adapter.forward_full(hidden, None)
    with pytest.raises(ValueError, match="3 non-negative"):
        adapter.forward_full(hidden, [1, 1])
    with pytest.raises(ValueError, match="3 non-negative"):
        adapter.forward_full(hidden, [1, -1, 1])

    layer, folder = _make_full_layer()
    folder.split_linear.tp_group = SimpleNamespace(world_size=2)
    with pytest.raises(ValueError, match="TP=1"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer, parallel_config=_FakeParallelConfig())

    layer, folder = _make_full_layer()
    folder.shared_expert_fc1.num_experts = 2
    with pytest.raises(ValueError, match="expects 1 experts"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer, parallel_config=_FakeParallelConfig())

    layer, folder = _make_full_layer()
    folder.modality_specific_shared_expert_fc2.bias = torch.zeros(12, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="must be bias-free"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer, parallel_config=_FakeParallelConfig())

    layer, folder = _make_full_layer()
    folder.merge_linear.weight = torch.empty(3072, 3071, dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="merge_linear.weight shape"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer, parallel_config=_FakeParallelConfig())


def test_t3_adapter_forward_full_passes_token_state(monkeypatch):
    captured = _patch_entry(monkeypatch)
    layer, _ = _make_full_layer()
    adapter = adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer, parallel_config=_FakeParallelConfig())
    hidden = torch.zeros(2, 3072, dtype=torch.bfloat16)
    token_state = {"split_sizes": [3, 3, 3, 2]}
    adapter.forward_full(hidden, [1, 1, 0], token_state=token_state)
    assert captured["call"]["token_state"] == token_state

    captured["call"] = {}
    adapter.forward_full(hidden, [1, 1, 0])
    assert "token_state" not in captured["call"]


def test_t3_moe_layer_run_moe_reorders_split_sizes_for_head_exchange():
    from tests.diffusion.models.magi2.test_native_packing import _tiny_model
    from vllm_omni.diffusion.models.magi2.common_layers import ModalityDispatcher
    from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2MultiHeadMoELayer

    layer = _tiny_model(params_dtype=torch.bfloat16).block.layers[0].mlp
    assert isinstance(layer, Magi2MultiHeadMoELayer)
    layer._fused_full = True
    layer._sp_world_size = 8
    layer._ep_split_indices = (0, 2, 4, 6)
    captured = {}

    class _FakeMoe(torch.nn.Module):
        def forward(self, hidden_states, modality_group_sizes=None, token_state=None):
            captured["groups"] = modality_group_sizes
            captured["token_state"] = token_state
            return hidden_states

    layer.moe_mlp = _FakeMoe()
    modalities = torch.tensor([0, 0, 1, 2], dtype=torch.int32)
    dispatcher = ModalityDispatcher(modalities, 3)
    hidden = torch.randn(4, layer.config.hidden_size, dtype=torch.bfloat16)
    sp_split = [6, 5, 4, 3, 2, 1, 1, 0]
    layer.run_moe(hidden, dispatcher, sp_split)
    assert captured["token_state"] == {"split_sizes": [6, 4, 2, 1]}
    assert captured["groups"] == dispatcher.group_size_cpu
    assert layer.ep_sequence_split_sizes([1] * 8) == [1, 1, 1, 1]
    assert layer.ep_sequence_split_sizes(torch.tensor(sp_split)) is None
    with pytest.raises(ValueError, match="SP group rank order"):
        layer.ep_sequence_split_sizes([1, 2])


def test_t3_adapter_requires_full_layer(monkeypatch):
    _patch_entry(monkeypatch)
    layer, _ = _make_full_layer()
    del layer.full_layer
    with pytest.raises(ValueError, match="full_layer"):
        adapter_mod.MindieFusedMHMoEAdapter.from_layer(layer, parallel_config=_FakeParallelConfig())


def test_t3_moe_layer_full_boundary_skips_split_merge_and_passes_group_sizes(monkeypatch):
    from tests.diffusion.models.magi2.test_native_packing import _tiny_model
    from vllm_omni.diffusion.models.magi2.common_layers import ModalityDispatcher
    from vllm_omni.diffusion.models.magi2.modeling_magi2 import Magi2MultiHeadMoELayer

    layer = _tiny_model(params_dtype=torch.bfloat16).block.layers[0].mlp
    assert isinstance(layer, Magi2MultiHeadMoELayer)
    assert layer._fused_full is False

    def _fail(*args, **kwargs):
        raise AssertionError("split/merge/shared must not run in fused full mode")

    class _FailModule(torch.nn.Module):
        def forward(self, *args, **kwargs):
            raise AssertionError("split/merge/shared must not run in fused full mode")

    layer.split_linear = _FailModule()
    layer.merge_linear = _FailModule()
    monkeypatch.setattr(Magi2MultiHeadMoELayer, "_shared_experts", _fail)
    # `_tiny_model`'s first layer may be a MoE layer; force the full boundary flag.
    layer._fused_full = True
    captured = {}

    class _FakeMoe(torch.nn.Module):
        def forward(self, hidden_states, modality_group_sizes=None):
            captured["hidden"] = tuple(hidden_states.shape)
            captured["groups"] = modality_group_sizes
            return hidden_states + 1.0

    layer.moe_mlp = _FakeMoe()
    modalities = torch.tensor([0, 0, 1, 2], dtype=torch.int32)
    dispatcher = ModalityDispatcher(modalities, 3)
    hidden = torch.randn(4, layer.config.hidden_size, dtype=torch.bfloat16)
    normalized, routed = layer.route_input(hidden, dispatcher)
    assert routed is normalized
    out = layer.run_moe(routed, dispatcher)
    assert captured["hidden"] == (4, layer.config.hidden_size)
    assert captured["groups"] == dispatcher.group_size_cpu
    assert torch.equal(layer.combine(normalized, out, dispatcher), out)

    # Non-full mode keeps the original split/route/combine path.
    layer._fused_full = False
    try:
        layer.route_input(hidden, dispatcher)
    except AssertionError:
        pass
    else:
        raise AssertionError("expected split_linear to be called in non-fused mode")


def test_t3_full_layer_backref_does_not_create_module_cycle():
    try:
        from vllm_omni.diffusion.models.magi2.layers.npu.mh_moe import Magi2MultiHeadMoE
    except Exception as exc:  # pragma: no cover - requires torch_npu
        pytest.skip(f"NPU MHMoE class unavailable: {exc}")
    moe = Magi2MultiHeadMoE.__new__(Magi2MultiHeadMoE)
    torch.nn.Module.__init__(moe)
    parent = torch.nn.Module()
    moe.set_full_layer(parent)
    assert moe.full_layer is parent
    assert "full_layer" not in moe._modules
    assert "_full_layer" not in moe._modules
    assert parent not in list(moe.modules())
    # state_dict traversal must terminate (a registered back-reference would recurse).
    assert moe.state_dict() == {}
