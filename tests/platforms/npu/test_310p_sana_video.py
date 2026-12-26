# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Unit tests for Ascend 310P SANA-Video patch wiring and numerics.

Tests load ``sana_video.py`` from source with lightweight fakes so they validate
all 310P patches on CPU without requiring NPU hardware or model weights.
"""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _repo_root() -> Path:
    marker = Path("vllm_omni") / "platforms" / "npu" / "_310p" / "patch"
    for parent in Path(__file__).resolve().parents:
        if (parent / marker).is_dir():
            return parent
    raise FileNotFoundError(f"could not locate repo root containing {marker}")


def _load_source_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load import spec for {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _load_sana_patch():
    path = _repo_root() / "vllm_omni" / "platforms" / "npu" / "_310p" / "patch" / "sana_video.py"
    return _load_source_module("test_sana_video_310p_patch", path)


def _sim_310p_fp16_cube_matmul(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    a_fp16 = a.clamp(-65504.0, 65504.0).to(torch.float16).to(torch.float32)
    b_fp16 = b.clamp(-65504.0, 65504.0).to(torch.float16).to(torch.float32)
    return _ORIG_MATMUL(a_fp16, b_fp16)


_ORIG_MATMUL = torch.matmul


def _rel_l2(got: torch.Tensor, ref: torch.Tensor) -> float:
    return float((got - ref).norm().item() / max(float(ref.norm().item()), 1e-12))


def test_row_l2_matmul_310p_prevents_fp16_cube_saturation(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_sana_patch()
    torch.manual_seed(0)

    a = torch.randn(1, 4, 32, 32, dtype=torch.float32) * 1e5
    b = torch.randn(1, 4, 32, 128, dtype=torch.float32) * 1e4
    ref = _ORIG_MATMUL(a, b)

    # Simulate 310P Cube FP16 input clamping
    monkeypatch.setattr(torch, "matmul", _sim_310p_fp16_cube_matmul)
    broken = torch.matmul(a, b)
    assert _rel_l2(broken, ref) > 0.45

    guarded = module.row_l2_matmul_310p(a, b)
    assert torch.isfinite(guarded).all()
    assert _rel_l2(guarded, ref) < 1e-3

    # Zero rows remain finite and exact zero
    a_zero = a.clone()
    a_zero[:, :, 0, :] = 0.0
    out_zero = module.row_l2_matmul_310p(a_zero, b)
    assert torch.isfinite(out_zero).all()
    assert float(out_zero[:, :, 0, :].abs().max()) == 0.0


def test_linear_attention_patch_fixes_rope_and_cube_saturation(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_sana_patch()
    torch.manual_seed(7)

    class FakeSanaLinearAttention(nn.Module):
        def __init__(self, dim: int, heads: int, head_dim: int):
            super().__init__()
            self.heads = heads
            inner = heads * head_dim
            self.to_q = nn.Linear(dim, inner, bias=False)
            self.to_k = nn.Linear(dim, inner, bias=False)
            self.to_v = nn.Linear(dim, inner, bias=False)
            self.norm_q = None
            self.norm_k = None
            self.to_out = nn.ModuleList([nn.Linear(inner, dim, bias=True), nn.Identity()])
            with torch.no_grad():
                # Induce large V/scores (>65504) like real SANA blocks
                self.to_v.weight.mul_(2e4)

        def forward(self, hidden_states, rotary_emb=None):
            raise AssertionError("unpatched forward should not be called")

    fake_tsv = types.ModuleType("vllm_omni.diffusion.models.sana_video.transformer_sana_video")
    fake_tsv.SanaLinearAttention = FakeSanaLinearAttention
    fake_tsv.get_sequence_parallel_world_size = lambda: 1
    fake_tsv.get_sp_group = lambda: None

    fake_pkg_names = (
        "vllm_omni",
        "vllm_omni.diffusion",
        "vllm_omni.diffusion.models",
        "vllm_omni.diffusion.models.sana_video",
    )
    pkgs = [types.ModuleType(n) for n in fake_pkg_names]
    for pkg in pkgs:
        pkg.__path__ = []  # type: ignore[attr-defined]
    pkgs[0].diffusion = pkgs[1]  # type: ignore[attr-defined]
    pkgs[1].models = pkgs[2]  # type: ignore[attr-defined]
    pkgs[2].sana_video = pkgs[3]  # type: ignore[attr-defined]
    pkgs[3].transformer_sana_video = fake_tsv  # type: ignore[attr-defined]
    for name, pkg in zip(fake_pkg_names, pkgs):
        monkeypatch.setitem(sys.modules, name, pkg)
    monkeypatch.setitem(sys.modules, "vllm_omni.diffusion.models.sana_video.transformer_sana_video", fake_tsv)
    module.apply_linear_attention_patch()
    patched_fn = FakeSanaLinearAttention.forward
    module.apply_linear_attention_patch()
    assert FakeSanaLinearAttention.forward is patched_fn

    attn = FakeSanaLinearAttention(dim=16, heads=2, head_dim=8)
    x = torch.randn(1, 24, 16, dtype=torch.float32) * 5.0
    cos = torch.cos(torch.randn(1, 24, 1, 8, dtype=torch.float32))
    sin = torch.sin(torch.randn(1, 24, 1, 8, dtype=torch.float32))

    # Exact CPU reference without Cube clamping
    q = torch.relu(attn.to_q(x).unflatten(2, (2, 8)))
    k = torch.relu(attn.to_k(x).unflatten(2, (2, 8)))
    v = attn.to_v(x).unflatten(2, (2, 8))

    def _ref_rope(hs, fc, fs):
        x1, x2 = hs.unflatten(-1, (-1, 2)).unbind(-1)
        out = torch.empty_like(hs)
        out[..., 0::2] = x1 * fc[..., 0::2] - x2 * fs[..., 1::2]
        out[..., 1::2] = x1 * fs[..., 1::2] + x2 * fc[..., 0::2]
        return out

    qr = _ref_rope(q, cos, sin).permute(0, 2, 3, 1).float()
    kr = _ref_rope(k, cos, sin).permute(0, 2, 3, 1).float()
    qf = q.permute(0, 2, 3, 1).float()
    kf = k.permute(0, 2, 3, 1).float()
    vf = v.permute(0, 2, 3, 1).float()
    scores_ref = _ORIG_MATMUL(vf, kr.transpose(-1, -2))
    assert float(scores_ref.abs().max()) > 65504.0
    z_ref = 1.0 / (_ORIG_MATMUL(kf.sum(dim=-1, keepdim=True).transpose(-2, -1), qf) + 1e-15)
    hs_ref = _ORIG_MATMUL(scores_ref, qr) * z_ref
    out_ref = attn.to_out[0](hs_ref.flatten(1, 2).transpose(1, 2))

    # Run patched forward under simulated 310P FP16 Cube clamping
    monkeypatch.setattr(torch, "matmul", _sim_310p_fp16_cube_matmul)
    got = attn(x, rotary_emb=(cos, sin))
    assert got.dtype == x.dtype
    assert torch.isfinite(got).all()
    assert _rel_l2(got, out_ref) < 2e-3


def test_glumb_conv_patch_clones_nonzero_storage_offset() -> None:
    module = _load_sana_patch()
    seen_offsets: list[int] = []

    class RecordingAct(nn.Module):
        def forward(self, t: torch.Tensor) -> torch.Tensor:
            seen_offsets.append(t.storage_offset())
            return torch.nn.functional.silu(t)

    class GLUMBTempConv(nn.Module):
        def __init__(self):
            super().__init__()
            self.nonlinearity = RecordingAct()

        def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
            val, gate = torch.chunk(hidden_states, 2, dim=1)
            return val * self.nonlinearity(gate)

    model = SimpleNamespace(transformer=nn.Module())
    model.transformer.ff = GLUMBTempConv()
    module.apply_glumb_conv_patch(model)
    module.apply_glumb_conv_patch(model)  # idempotent

    out = model.transformer.ff(torch.randn(2, 8, 4, 4))
    assert out.shape == (2, 4, 4, 4)
    assert seen_offsets == [0]


def test_rotary_pos_embed_patch_casts_fp64_and_contiguous() -> None:
    module = _load_sana_patch()

    class WanRotaryPosEmbed(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("freqs_cos", torch.ones(4, 8, dtype=torch.float64), persistent=False)
            self.register_buffer("freqs_sin", torch.zeros(4, 8, dtype=torch.float64), persistent=False)

        def forward(self, _x):
            return self.freqs_cos[1:], self.freqs_sin[1:]

    model = SimpleNamespace(transformer=nn.Module())
    model.transformer.rope = WanRotaryPosEmbed()
    module.apply_rotary_pos_embed_patch(model)

    assert model.transformer.rope.freqs_cos.dtype == torch.float32
    assert model.transformer.rope.freqs_sin.dtype == torch.float32
    fc, fs = model.transformer.rope(None)
    assert fc.storage_offset() == 0 and fs.storage_offset() == 0
    assert fc.is_contiguous() and fs.is_contiguous()


def test_text_encoder_cpu_patch_runs_gemma_on_cpu_fp32() -> None:
    module = _load_sana_patch()
    seen: dict[str, object] = {}

    class FakeTextEncoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Linear(4, 4)
            self.to(torch.float16)

    class FakePipeline:
        def __init__(self):
            self.text_encoder = FakeTextEncoder()
            self.transformer = SimpleNamespace(dtype=torch.float16)

        def _get_gemma_prompt_embeds(
            self,
            prompt,
            device,
            dtype,
            clean_caption=False,
            max_sequence_length=300,
            complex_human_instruction=None,
        ):
            del prompt, clean_caption, max_sequence_length, complex_human_instruction
            seen["device"] = device
            seen["dtype"] = dtype
            return torch.ones(1, 6, 4, device=device, dtype=dtype), torch.ones(1, 6, device=device, dtype=torch.bool)

    pipe = FakePipeline()
    module.apply_text_encoder_cpu_patch(pipe, SimpleNamespace(dtype=torch.float16))
    assert next(pipe.text_encoder.parameters()).dtype == torch.float32
    assert next(pipe.text_encoder.parameters()).device.type == "cpu"

    embeds, mask = pipe._get_gemma_prompt_embeds("puppy", device=torch.device("cpu"), dtype=torch.float32)
    assert seen["device"] == torch.device("cpu")
    assert seen["dtype"] == torch.float32
    assert embeds.dtype == torch.float16
    assert mask.dtype == torch.bool


def test_wan_vae_upsample_patch_rewrites_nearest_exact() -> None:
    module = _load_sana_patch()

    class FakeWanUpsample(nn.Module):
        def __init__(self, mode: str):
            super().__init__()
            self.mode = mode

    vae = nn.Sequential(FakeWanUpsample("nearest-exact"), nn.Upsample(scale_factor=2, mode="nearest-exact"))
    model = SimpleNamespace(vae=vae)
    module.apply_wan_vae_upsample_patch(model)
    assert vae[0].mode == "nearest"
    assert vae[1].mode == "nearest"


def test_apply_sana_video_patches_wires_all_helpers(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _load_sana_patch()
    calls: list[str] = []
    monkeypatch.setattr(module, "apply_linear_attention_patch", lambda: calls.append("attn"))
    monkeypatch.setattr(module, "apply_glumb_conv_patch", lambda _m: calls.append("glumb"))
    monkeypatch.setattr(module, "apply_rotary_pos_embed_patch", lambda _m: calls.append("rope"))
    monkeypatch.setattr(module, "apply_text_encoder_cpu_patch", lambda _m, _c: calls.append("te"))
    monkeypatch.setattr(module, "apply_wan_vae_upsample_patch", lambda _m: calls.append("vae"))

    module.apply_sana_video_patches(SimpleNamespace(), SimpleNamespace(dtype=torch.float32))
    assert calls == ["attn", "glumb", "rope", "te", "vae"]


def test_platform_wires_sana_video_on_310p() -> None:
    platform_path = _repo_root() / "vllm_omni" / "platforms" / "npu" / "platform.py"
    text = platform_path.read_text(encoding="utf-8")
    assert "apply_sana_video_patches" in text
    assert '"SanaVideoPipeline"' in text
    assert '"SanaVideoI2VPipeline"' in text
