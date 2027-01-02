# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU lifecycle regression tests for VoxCPM2 reference cycles (#12603)."""

from __future__ import annotations

import gc
import inspect
import weakref
from types import SimpleNamespace
from typing import Any, cast

import pytest
import torch
from torch import nn

from vllm_omni.model_executor.models.voxcpm2.minicpm4_paged import _compile_bound_forward
from vllm_omni.model_executor.models.voxcpm2.model_state import VoxCPM2ModelState
from vllm_omni.model_executor.models.voxcpm2.voxcpm2_talker import (
    VoxCPM2TalkerForConditionalGeneration,
    _bind_weak_method,
    _compile_instance_method,
    _install_dtype_aware_encode,
    _install_locdit_fused_mlp,
    _install_locdit_fused_qkv,
    _install_locdit_layer_nvtx,
    _install_locdit_zero_dt_cache,
)
from vllm_omni.worker_v2.model_states.omni_model_state import OmniModelState

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _FakeGraph:
    pass


class _Slotted:
    __slots__ = ("value",)

    def __init__(self, value: int) -> None:
        self.value = value


def _make_model_state(model: object, count: int, monkeypatch: pytest.MonkeyPatch) -> VoxCPM2ModelState:
    def init_base(owner: VoxCPM2ModelState, _config: object, talker: object, _cache: object, _device: object) -> None:
        owner.model = talker
        owner.scheduler_config = SimpleNamespace(max_num_seqs=count)

    with monkeypatch.context() as mp:
        mp.setattr(OmniModelState, "__init__", init_base)
        return VoxCPM2ModelState(None, model, None, torch.device("cpu"))


def _make_minimal_talker() -> VoxCPM2TalkerForConditionalGeneration:
    talker = VoxCPM2TalkerForConditionalGeneration.__new__(VoxCPM2TalkerForConditionalGeneration)
    nn.Module.__init__(talker)
    talker._tts = SimpleNamespace(
        audio_vae=SimpleNamespace(decode_chunk_size=4),
        lm_to_dit_proj=nn.Linear(4, 4),
        res_to_dit_proj=nn.Linear(4, 4),
        stop_proj=nn.Linear(4, 4),
        stop_actn=nn.SiLU(),
        stop_head=nn.Linear(4, 2),
    )
    talker._device = torch.device("cpu")
    talker._patch_size = 2
    talker._feat_dim = 2
    talker._side_dtype = torch.float32
    talker._vae_dtype = torch.float32
    talker.config = SimpleNamespace(hidden_size=4)
    talker._n_decode_pad_frames = 4
    talker._vae_decode_every = 1
    talker._audio_emit_every = 1
    talker._sample_rate = 48000
    talker._enable_unified_decode_graph = False
    talker._enable_cfm_cuda_graph = False
    talker._enable_vae_cuda_graph = False
    talker._enable_cuda_graph = True
    talker._compile_vae = False
    talker._runtime_config = SimpleNamespace(
        enable_loc_dit_fused_qkv=False,
        enable_loc_dit_fused_mlp=False,
        enable_loc_dit_zero_dt_cache=False,
        enable_loc_dit_layer_nvtx=True,
        enable_incremental_vae=False,
    )
    talker.model = SimpleNamespace(precompute_fused_qkv=lambda: None)
    talker.residual_model = SimpleNamespace(precompute_fused_qkv=lambda: None)
    talker._tts.feat_decoder = SimpleNamespace(estimator=nn.Identity(), mean_mode=False)
    talker._tts.feat_encoder = SimpleNamespace(_compiled=True)
    return talker


def test_model_state_releases_model_and_graphs_without_gc(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _make_minimal_talker()
    model._unified_decode_graphs = {1: _FakeGraph()}
    state = _make_model_state(model, 2, monkeypatch)

    assert state.model is model
    assert model._mrv2_model_state is state

    model_ref = weakref.ref(model)
    state_ref = weakref.ref(state)
    graph_ref = weakref.ref(model._unified_decode_graphs[1])

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del model
        assert model_ref() is None
        assert graph_ref() is None
        with pytest.raises(ReferenceError):
            _ = state.model
        del state
        assert state_ref() is None
    finally:
        if was_enabled:
            gc.enable()


def test_model_state_keeps_owner_attached_when_local_state_dropped(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _make_minimal_talker()
    state = _make_model_state(model, 2, monkeypatch)
    state_ref = weakref.ref(state)

    del state
    retained = state_ref()
    assert retained is not None
    assert model._mrv2_model_state is retained
    assert retained.model is model


def test_model_state_supports_non_weakrefable_model(monkeypatch: pytest.MonkeyPatch) -> None:
    class _SlottedModel:
        __slots__ = (
            "tts",
            "_patch_size",
            "_feat_dim",
            "_side_dtype",
            "config",
            "_n_decode_pad_frames",
            "_vae_decode_every",
            "_audio_emit_every",
            "_mrv2_model_state",
        )
        tts: Any
        _patch_size: int
        _feat_dim: int
        _side_dtype: torch.dtype
        config: Any
        _n_decode_pad_frames: int
        _vae_decode_every: int
        _audio_emit_every: int
        _mrv2_model_state: Any

    model = _SlottedModel()
    model.tts = SimpleNamespace(audio_vae=SimpleNamespace(decode_chunk_size=4))
    model._patch_size = 2
    model._feat_dim = 2
    model._side_dtype = torch.float32
    model.config = SimpleNamespace(hidden_size=4)
    model._n_decode_pad_frames = 4
    model._vae_decode_every = 1
    model._audio_emit_every = 1

    state = _make_model_state(model, 1, monkeypatch)
    assert state.model is model


def test_compiled_projections_release_talker_and_graphs_without_gc(monkeypatch: pytest.MonkeyPatch) -> None:
    talker = _make_minimal_talker()
    talker._unified_decode_graphs = {1: _FakeGraph()}
    talker._setup_torch_compile()

    lm_h = torch.randn(2, 4)
    res_h = torch.randn(2, 4)
    torch.testing.assert_close(talker._call_dit_proj(lm_h, res_h), talker._dit_proj_fn(lm_h, res_h))
    torch.testing.assert_close(talker._call_stop_fn(lm_h), talker._stop_fn(lm_h))

    calls: list[str] = []
    with monkeypatch.context() as mp:
        mp.setattr(talker, "_compiled_dit_proj", None)
        mp.setattr(talker, "_compiled_stop_fn", None)

        def _fake_dit_proj(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
            calls.append("dit")
            return torch.cat([a, b], dim=-1)

        def _fake_stop(a: torch.Tensor) -> torch.Tensor:
            calls.append("stop")
            return a[:, :2]

        mp.setattr(talker, "_dit_proj_fn", _fake_dit_proj)
        mp.setattr(talker, "_stop_fn", _fake_stop)
        assert talker._call_dit_proj(lm_h, res_h).shape == (2, 8)
        assert talker._call_stop_fn(lm_h).shape == (2, 2)
    assert calls == ["dit", "stop"]

    talker_ref = weakref.ref(talker)
    graph_ref = weakref.ref(talker._unified_decode_graphs[1])
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del talker
        assert talker_ref() is None
        assert graph_ref() is None
    finally:
        if was_enabled:
            gc.enable()


def test_compile_instance_method_and_paged_forward_release_without_gc() -> None:
    class _ToyVAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 4)

        def decode(self, z: torch.Tensor) -> torch.Tensor:
            return self.proj(z)

    vae = _ToyVAE()
    expected_sig = inspect.signature(vae.decode)
    compiled_decode: Any = _compile_instance_method(vae, vae.decode, mode="default", fullgraph=False)
    cast(Any, vae).decode = compiled_decode
    assert inspect.signature(vae.decode) == expected_sig
    x = torch.randn(2, 4)
    eager_decode = compiled_decode._torchdynamo_orig_callable
    torch.testing.assert_close(vae.decode(x), eager_decode(x))
    vae_ref = weakref.ref(vae)

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del vae
        assert vae_ref() is None
        with pytest.raises(ReferenceError):
            compiled_decode(x)
        with pytest.raises(ReferenceError):
            eager_decode(x)
    finally:
        if was_enabled:
            gc.enable()

    class _ToyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Linear(4, 4)

        def forward(self, inputs: torch.Tensor) -> torch.Tensor:
            return self.proj(inputs)

    lm = _ToyLM()
    lm_sig = inspect.signature(lm.forward)
    compiled_fwd: Any = _compile_bound_forward(lm)
    cast(Any, lm).forward = compiled_fwd
    assert inspect.signature(lm.forward) == lm_sig
    eager_fwd = compiled_fwd._torchdynamo_orig_callable
    torch.testing.assert_close(lm(x), eager_fwd(x))
    lm_ref = weakref.ref(lm)

    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del lm
        assert lm_ref() is None
        with pytest.raises(ReferenceError):
            compiled_fwd(x)
        with pytest.raises(ReferenceError):
            eager_fwd(x)
    finally:
        if was_enabled:
            gc.enable()


def test_dtype_aware_encode_releases_vae_without_gc_and_keeps_fallback() -> None:
    class _ToyBf16VAE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.ones(1, dtype=torch.bfloat16))
            self.seen_dtypes: list[torch.dtype] = []

        def encode(self, audio_data: torch.Tensor, sample_rate: int) -> torch.Tensor:
            del sample_rate
            self.seen_dtypes.append(audio_data.dtype)
            return audio_data * self.weight

    vae = _ToyBf16VAE()
    tts = SimpleNamespace(audio_vae=vae)
    _install_dtype_aware_encode(tts, torch.bfloat16)

    out = tts.audio_vae.encode(torch.ones(1, 4, dtype=torch.float32), 16000)
    assert out.dtype == torch.float32
    assert vae.seen_dtypes == [torch.bfloat16]

    wrapped = tts.audio_vae.encode
    vae_ref = weakref.ref(vae)
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del vae, tts
        assert vae_ref() is None
        with pytest.raises(ReferenceError):
            wrapped(torch.ones(1, 4), 16000)
    finally:
        if was_enabled:
            gc.enable()

    # Plain-function fallback (e.g. mocked encode not bound to audio_vae).
    seen_fallback: list[torch.dtype] = []

    def plain_encode(audio_data: torch.Tensor, sample_rate: int) -> torch.Tensor:
        del sample_rate
        seen_fallback.append(audio_data.dtype)
        return audio_data

    mock_tts = SimpleNamespace(audio_vae=SimpleNamespace(encode=plain_encode))
    _install_dtype_aware_encode(mock_tts, torch.bfloat16)
    fallback_out = mock_tts.audio_vae.encode(torch.ones(1, 4, dtype=torch.float32), 16000)
    assert fallback_out.dtype == torch.float32
    assert seen_fallback == [torch.bfloat16]


def _fake_apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    del cos, sin
    return q, k


class _ToyAttn(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.num_heads = 2
        self.num_key_value_heads = 2
        self.head_dim = dim // 2
        self.q_proj = nn.Linear(dim, dim, bias=False)
        self.k_proj = nn.Linear(dim, dim, bias=False)
        self.v_proj = nn.Linear(dim, dim, bias=False)
        self.o_proj = nn.Linear(dim, dim, bias=False)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_emb: tuple[torch.Tensor, torch.Tensor] | None,
        is_causal: bool,
    ) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor]]:
        del position_emb, is_causal
        _ = _fake_apply_rotary_pos_emb
        return hidden_states, (hidden_states, hidden_states)


class _ToyMLP(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(dim, dim, bias=True)
        self.up_proj = nn.Linear(dim, dim, bias=True)
        self.down_proj = nn.Linear(dim, dim, bias=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(nn.functional.silu(self.gate_proj(x)) * self.up_proj(x))


class _ToyLayer(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.input_layernorm = nn.Identity()
        self.post_attention_layernorm = nn.Identity()
        self.self_attn = _ToyAttn(dim)
        self.mlp = _ToyMLP(dim)
        self.use_mup = False
        self.scale_depth = 1.0
        self.num_hidden_layers = 1


class _ToyDecoder(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_ToyLayer(dim)])

    def forward(self, x: torch.Tensor, is_causal: bool = False) -> tuple[torch.Tensor, None]:
        del is_causal
        return x, None


class _ToyEstimator(nn.Module):
    def __init__(self, dim: int = 8) -> None:
        super().__init__()
        self.in_proj = nn.Linear(dim, dim)
        self.cond_proj = nn.Linear(dim, dim)
        self.time_embeddings = lambda t: t.unsqueeze(-1).expand(-1, dim)
        self.time_mlp = nn.Linear(dim, dim)
        self.delta_time_mlp = nn.Linear(dim, dim)
        self.decoder = _ToyDecoder(dim)
        self.out_proj = nn.Linear(dim, dim)


def test_locdit_patchers_release_modules_without_gc() -> None:
    # Ensure apply_rotary_pos_emb is visible in _ToyAttn.forward.__globals__.
    _ToyAttn.forward.__globals__.setdefault("apply_rotary_pos_emb", _fake_apply_rotary_pos_emb)

    estimator = _ToyEstimator(dim=8)
    layer = estimator.decoder.layers[0]
    attn = layer.self_attn
    mlp = layer.mlp

    mlp_x = torch.randn(2, 3, 8)
    expected_mlp = mlp(mlp_x)

    assert _install_locdit_fused_qkv(estimator, enable_fast_rope=False, skip_qkv_contig=True) == 1
    assert _install_locdit_fused_mlp(estimator) == 1
    assert _install_locdit_zero_dt_cache(estimator) is True
    assert _install_locdit_layer_nvtx(estimator) == 1

    assert list(inspect.signature(mlp.forward).parameters) == ["x"]
    torch.testing.assert_close(mlp(mlp_x), expected_mlp)

    attn_out, _ = attn.forward(torch.randn(2, 3, 8), None, False)
    assert attn_out.shape == (2, 3, 8)
    layer_out, _ = layer.forward(torch.randn(2, 3, 8), None, False)
    assert layer_out.shape == (2, 3, 8)
    est_out = estimator.forward(
        torch.randn(2, 8, 3),
        torch.randn(2, 8, 1),
        torch.zeros(2),
        torch.randn(2, 8, 2),
        torch.zeros(2),
    )
    assert est_out.shape == (2, 8, 3)

    dangling_attn = attn.forward
    dangling_mlp = mlp.forward
    dangling_layer = layer.forward
    dangling_est = estimator.forward

    refs = {
        "estimator": weakref.ref(estimator),
        "layer": weakref.ref(layer),
        "attn": weakref.ref(attn),
        "mlp": weakref.ref(mlp),
    }
    was_enabled = gc.isenabled()
    gc.disable()
    try:
        del estimator, layer, attn, mlp
        for name, ref in refs.items():
            assert ref() is None, f"{name} leaked without GC"
        with pytest.raises(ReferenceError):
            dangling_attn(torch.randn(1, 1, 8), None, False)
        with pytest.raises(ReferenceError):
            dangling_mlp(torch.randn(1, 1, 8))
        with pytest.raises(ReferenceError):
            dangling_layer(torch.randn(1, 1, 8), None, False)
        with pytest.raises(ReferenceError):
            dangling_est(
                torch.randn(1, 8, 1),
                torch.randn(1, 8, 1),
                torch.zeros(1),
                torch.randn(1, 8, 1),
                torch.zeros(1),
            )
    finally:
        if was_enabled:
            gc.enable()


def test_bind_weak_method_non_weakrefable_fallback() -> None:
    obj = _Slotted(7)

    def _add(self: _Slotted, delta: int) -> int:
        return self.value + delta

    bound = _bind_weak_method(obj, _add)
    assert bound(5) == 12
