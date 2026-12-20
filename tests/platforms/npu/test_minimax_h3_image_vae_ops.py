# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import copy
import sys
from collections.abc import Callable
from dataclasses import dataclass

import pytest
import torch
import torch.nn.functional as F

from vllm_omni.diffusion.data import OmniDiffusionConfig
from vllm_omni.diffusion.models.minimax_h3.image_vae import MiniMaxH3ImageVAE
from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import MiniMaxH3ImagePipeline
from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner
from vllm_omni.platforms.npu.models import minimax_h3_image as adapter

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@dataclass(frozen=True)
class _FakeDevice:
    type: str = "npu"


class _FakeNpuC:
    def __init__(self, allow_internal_format: bytes) -> None:
        self._allow_internal_format = allow_internal_format
        setattr(self, "_npu_getOption", self._get_option)

    def _get_option(self, _name: str) -> bytes:
        return self._allow_internal_format


@dataclass(frozen=True)
class _FakeTorchNpu:
    npu_rms_norm: Callable[..., tuple[torch.Tensor, None]]
    npu_rotary_mul: Callable[..., torch.Tensor]
    npu_swiglu: Callable[..., torch.Tensor] | None
    npu_fusion_attention: Callable[..., tuple[torch.Tensor]]
    npu_format_cast: Callable[[torch.Tensor, int], torch.Tensor]
    get_npu_format: Callable[[torch.Tensor], int]
    _C: _FakeNpuC


class _NpuTensor(torch.Tensor):
    @property
    def device(self) -> _FakeDevice:
        return _FakeDevice()


class _StubVAE(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.post_quant_conv = torch.nn.Linear(2, 2)
        self.decoder = torch.nn.Linear(2, 2)
        self.encoder = torch.nn.Linear(2, 2)
        self.quant_conv = torch.nn.Linear(2, 2)
        self.decode_batches: list[int] = []

    def prepare_decoder_weights(self, dtype: torch.dtype = torch.bfloat16) -> None:
        self.post_quant_conv.to(dtype)
        self.decoder.to(dtype)

    def _decode_tile(self, value: torch.Tensor) -> torch.Tensor:
        self.decode_batches.append(value.shape[0])
        return value * 2

    def _encode_moments(self, value: torch.Tensor) -> torch.Tensor:
        return value * 3


def _tiny_vae_config() -> dict[str, object]:
    return {
        "_class_name": "MiniMaxH3ImageVAE",
        "vit_decoder_2d": True,
        "latent_channels": 4,
        "latents_mean": [0.0, 0.0, 0.0, 0.0],
        "latents_std": [1.0, 1.0, 1.0, 1.0],
        "vae_token_drop": 0,
        "vae_encoder_tiling": 1,
        "vae_decoder_tiling": 1,
        "vae_tile_size": 256,
        "vae_tile_overlap_min": 64,
        "vit_decoder_kwargs": {
            "num_layers": 2,
            "heads": 2,
            "dim_head": 32,
            "rope_dim_ratio": 0.5,
            "rope_theta": 10000.0,
            "num_register_tokens": 4,
            "eps": 1e-5,
        },
    }


def _wrap_pipeline(vae: torch.nn.Module) -> MiniMaxH3ImagePipeline:
    model = MiniMaxH3ImagePipeline.__new__(MiniMaxH3ImagePipeline)
    torch.nn.Module.__init__(model)
    model.vae = vae
    return model


def _fake_torch_npu(
    calls: dict[str, int],
    *,
    allow_internal_format: bytes = b"enable",
    current_format: int = 2,
    fail_fa: bool = False,
    oom_fa: bool = False,
    with_swiglu: bool = True,
) -> _FakeTorchNpu:
    def npu_rms_norm(x: torch.Tensor, gamma: torch.Tensor, epsilon: float = 1e-6) -> tuple[torch.Tensor, None]:
        calls["rms_norm"] += 1
        assert x.dtype == torch.float32 and gamma.dtype == torch.float32
        assert x.is_contiguous()
        var = x.pow(2).mean(-1, keepdim=True)
        out = x * torch.rsqrt(var + epsilon) * gamma
        return (out, None)

    def npu_rotary_mul(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        calls["rotary_mul"] += 1
        assert x.is_contiguous() and cos.is_contiguous() and sin.is_contiguous()
        x1, x2 = torch.chunk(x, 2, dim=-1)
        rot_half = torch.cat((-x2, x1), dim=-1)
        return x * cos + rot_half * sin

    def npu_swiglu(x: torch.Tensor, dim: int = -1) -> torch.Tensor:
        calls["swiglu"] += 1
        gate, up = torch.chunk(x, 2, dim=dim)
        return F.silu(gate) * up

    def npu_fusion_attention(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        num_heads: int,
        layout: str,
        *,
        scale: float,
        pre_tockens: int,
        next_tockens: int,
    ) -> tuple[torch.Tensor]:
        calls["fusion_attention"] += 1
        assert layout == "BSND"
        assert q.shape[2] == num_heads
        assert q.is_contiguous() and k.is_contiguous() and v.is_contiguous()
        assert pre_tockens == 2147483647 and next_tockens == 2147483647
        if oom_fa:
            raise torch.OutOfMemoryError("mock NPU OOM")
        if fail_fa:
            raise RuntimeError("mock FA unsupported")
        out = F.scaled_dot_product_attention(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), scale=scale)
        return (out.transpose(1, 2).contiguous(),)

    def npu_format_cast(tensor: torch.Tensor, fmt: int) -> torch.Tensor:
        calls["format_cast"] += 1
        assert fmt == 29
        return tensor.clone()

    return _FakeTorchNpu(
        npu_rms_norm=npu_rms_norm,
        npu_rotary_mul=npu_rotary_mul,
        npu_swiglu=npu_swiglu if with_swiglu else None,
        npu_fusion_attention=npu_fusion_attention,
        npu_format_cast=npu_format_cast,
        get_npu_format=lambda _t: current_format,
        _C=_FakeNpuC(allow_internal_format),
    )


@pytest.mark.parametrize(
    "enforce_eager,additional_config,env",
    [
        (False, {"npu_vae_tile_graph": False, "npu_vae_tile_batch": 64}, {}),
        (True, {"npu_vae_tile_batch": 32}, {}),
        (False, {"npu_vae_tile_batch": 32}, {"TASK_QUEUE_ENABLE": "2"}),
    ],
)
def test_eager_tile_batching_runs_without_npugraph(
    monkeypatch: pytest.MonkeyPatch,
    enforce_eager: bool,
    additional_config: dict[str, object],
    env: dict[str, str],
) -> None:
    monkeypatch.delenv("TASK_QUEUE_ENABLE", raising=False)
    monkeypatch.delenv("ASCEND_LAUNCH_BLOCKING", raising=False)
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    model = _wrap_pipeline(_StubVAE())
    cfg = OmniDiffusionConfig(enforce_eager=enforce_eager, additional_config=additional_config)
    adapter.apply_minimax_h3_image_graphs(model, cfg)
    assert hasattr(model.vae._decode_tile, "map")

    batch_size = int(additional_config["npu_vae_tile_batch"])
    tiles = [torch.full((1, 2, 2), float(i)).as_subclass(_NpuTensor) for i in range(batch_size + 5)]
    out = model.vae._decode_tile.map(tiles)
    assert model.vae.decode_batches == [batch_size, 5]
    assert len(out) == len(tiles)
    assert all(torch.equal(got, src * 2) for got, src in zip(out, tiles))


def test_groupby_tile_batching_preserves_batches_across_edge_tiles() -> None:
    model = _wrap_pipeline(_StubVAE())
    cfg = OmniDiffusionConfig(
        enforce_eager=True,
        additional_config={"npu_vae_tile_graph": False, "npu_vae_tile_batch": 4},
    )
    adapter.apply_minimax_h3_image_graphs(model, cfg)

    tiles = [
        *[torch.full((1, 4, 4), float(i)).as_subclass(_NpuTensor) for i in range(5)],
        torch.full((1, 4, 2), 99.0).as_subclass(_NpuTensor),
        *[torch.full((1, 4, 4), float(10 + i)).as_subclass(_NpuTensor) for i in range(3)],
    ]
    out = model.vae._decode_tile.map(tiles)
    assert model.vae.decode_batches == [4, 1, 1, 3]
    assert [t.shape for t in out] == [t.shape for t in tiles]
    assert all(torch.equal(got, src * 2) for got, src in zip(out, tiles))


@pytest.mark.parametrize("fail_fa,with_swiglu", [(False, True), (True, True), (False, False)])
def test_native_pure_bf16_vit_vae_ops_match_reference_via_decode_latent(
    monkeypatch: pytest.MonkeyPatch,
    fail_fa: bool,
    with_swiglu: bool,
) -> None:
    torch.manual_seed(11)
    ref_vae = MiniMaxH3ImageVAE(_tiny_vae_config()).eval()
    ref_vae.prepare_decoder_weights(torch.bfloat16)
    npu_vae = copy.deepcopy(ref_vae)

    calls = {"rms_norm": 0, "rotary_mul": 0, "swiglu": 0, "fusion_attention": 0, "format_cast": 0}
    fake_npu = _fake_torch_npu(calls, fail_fa=fail_fa, with_swiglu=with_swiglu)
    monkeypatch.setitem(sys.modules, "torch_npu", fake_npu)
    monkeypatch.setattr(adapter, "_is_npu_tensor", lambda tensor: True)

    from vllm_omni.diffusion.models.minimax_h3.ops.vae import qk_norm_rope as rope_mod

    orig_try_rotary = rope_mod.try_rotary_npu

    def _cpu_try_rotary(x: torch.Tensor, rotary: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor | None:
        rotated = orig_try_rotary(
            x.as_subclass(_NpuTensor), (rotary[0].as_subclass(_NpuTensor), rotary[1].as_subclass(_NpuTensor))
        )
        return None if rotated is None else rotated.as_subclass(torch.Tensor)

    monkeypatch.setattr(rope_mod, "try_rotary_npu", _cpu_try_rotary)

    model = _wrap_pipeline(npu_vae)
    cfg = OmniDiffusionConfig(
        enforce_eager=True,
        additional_config={
            "npu_vae_tile_graph": False,
            "npu_vae_tile_batch": 2,
            "npu_vae_fused_ops": True,
        },
    )
    adapter.apply_minimax_h3_image_graphs(model, cfg)

    latent_fp32 = torch.randn(1, 4, 1, 8, 8, dtype=torch.float32)
    with torch.inference_mode(), torch.autocast(device_type="cpu", dtype=torch.bfloat16):
        ref_out = ref_vae.decode_latent(latent_fp32)
        npu_out = npu_vae.decode_latent(latent_fp32)

    assert npu_out.shape == ref_out.shape
    assert (npu_out.float() - ref_out.float()).abs().max().item() < 3e-2
    assert calls["rms_norm"] > 0
    assert calls["rotary_mul"] > 0
    assert (calls["swiglu"] > 0) is with_swiglu
    assert calls["fusion_attention"] > 0
    if fail_fa:
        assert calls["fusion_attention"] == 2


def test_rope_cache_retains_multiple_shapes_respects_capture_and_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(13)
    vae = MiniMaxH3ImageVAE(_tiny_vae_config()).eval()
    vae.prepare_decoder_weights(torch.bfloat16)

    calls = {"rms_norm": 0, "rotary_mul": 0, "swiglu": 0, "fusion_attention": 0, "format_cast": 0}
    monkeypatch.setitem(sys.modules, "torch_npu", _fake_torch_npu(calls))
    monkeypatch.setattr(adapter, "_is_npu_tensor", lambda tensor: True)

    model = _wrap_pipeline(vae)
    adapter.apply_minimax_h3_image_graphs(
        model,
        OmniDiffusionConfig(
            enforce_eager=True,
            additional_config={"npu_vae_tile_graph": False, "npu_vae_fused_ops": True},
        ),
    )

    z_a = torch.randn(1, 4, 1, 4, 4, dtype=torch.bfloat16)
    z_b = torch.randn(1, 4, 1, 4, 2, dtype=torch.bfloat16)
    z_c = torch.randn(1, 4, 1, 2, 2, dtype=torch.bfloat16)
    with torch.inference_mode():
        vae._decode_tile(z_a)
        cache = vae.decoder._h3_npu_rope_cache
        assert len(cache) == 1
        key_a = next(iter(cache))
        rope_a = cache[key_a][1]

        vae._decode_tile(z_b)
        assert len(cache) == 2
        assert cache[key_a][1][0] is rope_a[0]
        assert cache[key_a][1][1] is rope_a[1]

        monkeypatch.setattr(NPUExactGraphRunner, "_stream_is_capturing", staticmethod(lambda: True))
        vae._decode_tile(z_c)
        assert len(cache) == 2

    monkeypatch.setattr(NPUExactGraphRunner, "_stream_is_capturing", staticmethod(lambda: False))
    hook_shapes: list[tuple[int, ...]] = []
    handle = vae.decoder.register_forward_pre_hook(lambda _mod, inp: hook_shapes.append(tuple(inp[0].shape)))
    try:
        with torch.inference_mode():
            vae._decode_tile(z_a)
    finally:
        handle.remove()
    assert hook_shapes == [(1, 4, 4, 4)]

    global_pre_seen: list[torch.nn.Module] = []
    global_pre = torch.nn.modules.module.register_module_forward_pre_hook(lambda mod, _inp: global_pre_seen.append(mod))
    try:
        with torch.inference_mode():
            vae._decode_tile(z_a)
    finally:
        global_pre.remove()
    assert vae.post_quant_conv in global_pre_seen
    assert vae.decoder in global_pre_seen
    assert vae.decoder.pos_embed in global_pre_seen
    assert vae.decoder.transformer_blocks[0].norm1 in global_pre_seen

    global_post_seen: list[torch.nn.Module] = []
    global_post = torch.nn.modules.module.register_module_forward_hook(
        lambda mod, _inp, _out: global_post_seen.append(mod)
    )
    try:
        with torch.inference_mode():
            vae._decode_tile(z_a)
    finally:
        global_post.remove()
    assert vae.post_quant_conv in global_post_seen
    assert vae.decoder in global_post_seen
    assert vae.decoder.pos_embed in global_post_seen
    assert vae.decoder.transformer_blocks[0].norm1 in global_post_seen

    vae.post_quant_conv.weight.data = vae.post_quant_conv.weight.data.to(memory_format=torch.channels_last)
    with torch.inference_mode():
        out_cl = vae._decode_tile(z_a)
    assert out_cl.shape == (1, 3, 1, 64, 64)


def test_vit_attention_reraises_oom_and_disables_on_non_oom(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(17)
    vae = MiniMaxH3ImageVAE(_tiny_vae_config()).eval()
    vae.prepare_decoder_weights(torch.bfloat16)
    calls = {"rms_norm": 0, "rotary_mul": 0, "swiglu": 0, "fusion_attention": 0, "format_cast": 0}
    monkeypatch.setitem(sys.modules, "torch_npu", _fake_torch_npu(calls, oom_fa=True))
    monkeypatch.setattr(adapter, "_is_npu_tensor", lambda tensor: True)

    model = _wrap_pipeline(vae)
    adapter.apply_minimax_h3_image_graphs(
        model,
        OmniDiffusionConfig(
            enforce_eager=True,
            additional_config={"npu_vae_tile_graph": False, "npu_vae_fused_ops": True},
        ),
    )

    z = torch.randn(1, 4, 1, 4, 4, dtype=torch.bfloat16)
    with torch.inference_mode(), pytest.raises(torch.OutOfMemoryError):
        vae._decode_tile(z)
    assert not getattr(vae.decoder.transformer_blocks[0].attn, "_h3_npu_fa_disabled", False)


def test_bf16_nz_respects_allow_internal_format_idempotency_and_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = {"rms_norm": 0, "rotary_mul": 0, "swiglu": 0, "fusion_attention": 0, "format_cast": 0}
    monkeypatch.setitem(sys.modules, "torch_npu", _fake_torch_npu(calls, allow_internal_format=b"enable"))

    with pytest.raises(ValueError, match="npu_vae_bf16_nz"):
        adapter.apply_minimax_h3_image_graphs(
            _wrap_pipeline(_StubVAE()),
            OmniDiffusionConfig(
                enforce_eager=True,
                additional_config={
                    "npu_vae_tile_graph": False,
                    "npu_disable_internal_format": True,
                    "npu_vae_bf16_nz": True,
                },
            ),
        )
    monkeypatch.setattr(NPUExactGraphRunner, "is_supported", staticmethod(lambda: True))
    monkeypatch.delenv("TASK_QUEUE_ENABLE", raising=False)
    monkeypatch.delenv("ASCEND_LAUNCH_BLOCKING", raising=False)
    with pytest.raises(ValueError, match="npu_vae_bf16_nz"):
        adapter.apply_minimax_h3_image_graphs(
            _wrap_pipeline(_StubVAE()),
            OmniDiffusionConfig(
                enforce_eager=False,
                additional_config={"npu_vae_tile_graph": True, "npu_vae_bf16_nz": True},
            ),
        )
    with pytest.raises(ValueError, match="npu_vae_bf16_nz"):
        adapter.apply_minimax_h3_image_graphs(
            _wrap_pipeline(_StubVAE()),
            OmniDiffusionConfig(
                enforce_eager=True,
                additional_config={"npu_vae_tile_graph": True, "npu_vae_bf16_nz": True},
            ),
        )
    with pytest.raises(ValueError, match="npu_vae_fused_ops must be a bool"):
        adapter.apply_minimax_h3_image_graphs(
            _wrap_pipeline(_StubVAE()),
            OmniDiffusionConfig(enforce_eager=True, additional_config={"npu_vae_fused_ops": 1}),
        )
    with pytest.raises(ValueError, match="npu_vae_bf16_nz must be a bool"):
        adapter.apply_minimax_h3_image_graphs(
            _wrap_pipeline(_StubVAE()),
            OmniDiffusionConfig(enforce_eager=True, additional_config={"npu_vae_bf16_nz": "yes"}),
        )
    with pytest.raises(ValueError, match="npu_vae_tile_batch"):
        adapter.apply_minimax_h3_image_graphs(
            _wrap_pipeline(_StubVAE()),
            OmniDiffusionConfig(enforce_eager=True, additional_config={"npu_vae_tile_batch": 128}),
        )
    with pytest.raises(ValueError, match="independently"):
        adapter.apply_minimax_h3_image_graphs(
            _wrap_pipeline(_StubVAE()),
            OmniDiffusionConfig(
                enforce_eager=True,
                additional_config={"npu_vae_tile_batch": 4, "npu_vae_tile_streams": 2},
            ),
        )

    vae = MiniMaxH3ImageVAE(_tiny_vae_config()).eval()
    vae.prepare_decoder_weights(torch.bfloat16)
    monkeypatch.setattr(adapter, "_is_npu_tensor", lambda tensor: True)

    model = _wrap_pipeline(vae)
    adapter.apply_minimax_h3_image_graphs(
        model,
        OmniDiffusionConfig(
            enforce_eager=True,
            additional_config={"npu_vae_tile_graph": False, "npu_vae_bf16_nz": True},
        ),
    )
    vae.prepare_decoder_weights(torch.bfloat16)
    assert calls["format_cast"] == 8

    calls["format_cast"] = 0
    monkeypatch.setitem(sys.modules, "torch_npu", _fake_torch_npu(calls, allow_internal_format=b""))
    vae.prepare_decoder_weights(torch.bfloat16)
    assert calls["format_cast"] == 8

    calls["format_cast"] = 0
    monkeypatch.setitem(sys.modules, "torch_npu", _fake_torch_npu(calls, allow_internal_format=b"", current_format=29))
    vae.prepare_decoder_weights(torch.bfloat16)
    assert calls["format_cast"] == 0

    calls["format_cast"] = 0
    monkeypatch.setitem(sys.modules, "torch_npu", _fake_torch_npu(calls, allow_internal_format=b"disable"))
    vae.prepare_decoder_weights(torch.bfloat16)
    assert calls["format_cast"] == 0


def test_fused_ops_under_tile_graph_capture_reraises_and_invalidates_rope_cache(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch.manual_seed(23)
    vae = MiniMaxH3ImageVAE(_tiny_vae_config()).eval()
    vae.prepare_decoder_weights(torch.bfloat16)
    calls = {"rms_norm": 0, "rotary_mul": 0, "swiglu": 0, "fusion_attention": 0, "format_cast": 0}
    monkeypatch.setitem(sys.modules, "torch_npu", _fake_torch_npu(calls, fail_fa=True))
    monkeypatch.setattr(adapter, "_is_npu_tensor", lambda tensor: True)
    monkeypatch.delenv("TASK_QUEUE_ENABLE", raising=False)
    monkeypatch.delenv("ASCEND_LAUNCH_BLOCKING", raising=False)
    monkeypatch.setattr(NPUExactGraphRunner, "is_supported", staticmethod(lambda: True))

    runner_calls: list[str] = []

    def _fake_runner_run(self, key, args, kwargs, fn):
        runner_calls.append(key)
        return fn(*args)

    monkeypatch.setattr(NPUExactGraphRunner, "run", _fake_runner_run)

    model = _wrap_pipeline(vae)
    adapter.apply_minimax_h3_image_graphs(
        model,
        OmniDiffusionConfig(
            enforce_eager=False,
            additional_config={"npu_vae_tile_graph": True, "npu_vae_fused_ops": True},
        ),
    )

    z = torch.randn(1, 4, 1, 4, 4, dtype=torch.bfloat16)
    monkeypatch.setattr(NPUExactGraphRunner, "_stream_is_capturing", staticmethod(lambda: True))
    with torch.inference_mode(), pytest.raises(RuntimeError, match="mock FA unsupported"):
        vae._decode_tile(z)
    assert runner_calls == ["decode"]
    assert not getattr(vae.decoder.transformer_blocks[0].attn, "_h3_npu_fa_disabled", False)

    monkeypatch.setattr(NPUExactGraphRunner, "_stream_is_capturing", staticmethod(lambda: False))
    monkeypatch.setitem(sys.modules, "torch_npu", _fake_torch_npu(calls, fail_fa=False))
    with torch.inference_mode():
        vae._decode_tile(z)
    assert len(vae.decoder._h3_npu_rope_cache) == 1

    vae.decoder.x_embedder.weight = torch.nn.Parameter(vae.decoder.x_embedder.weight.detach().clone())
    vae.prepare_decoder_weights(torch.bfloat16)
    assert len(vae.decoder._h3_npu_rope_cache) == 0
