# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]
_PATH = Path(__file__).resolve().parents[4] / "vllm_omni/diffusion/models/minimax_h3/ops/vae/group_norm_silu.py"
_SPEC = importlib.util.spec_from_file_location("h3_npu_group_norm_silu_test", _PATH)
assert _SPEC is not None and _SPEC.loader is not None
ops = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(ops)


@dataclass(frozen=True)
class Device:
    type: str = "npu"


def _backend(monkeypatch, fused=None, soc="Ascend910B4", queries=None):
    def get_device_name(device):
        if queries is not None:
            queries.append(device)
        return soc

    backend = ModuleType("torch_npu")
    if fused is not None:
        backend.npu_group_norm_silu = fused
    backend.npu = SimpleNamespace(get_device_name=get_device_name)
    monkeypatch.setitem(sys.modules, "torch_npu", backend)
    return backend


def test_non_npu_is_not_installed():
    model = nn.Module()
    model.encoder = nn.GroupNorm(4, 8)
    assert ops.install_npu_group_norm_silu(model, device=torch.device("cpu")) == 0
    assert not hasattr(model.encoder, "_omni_group_norm_silu_supported")


def test_scope_and_cpu_fallback():
    x = torch.randn(1, 8, 1, 3, 5)
    norm = nn.GroupNorm(4, 8).eval()
    assert not ops._eligible(x, norm, None)
    with pytest.raises(ValueError), ops.image_encode_context():
        assert ops._IMAGE_ENCODE.get()
        with torch.inference_mode():
            assert not ops._eligible(x, norm, None)
        raise ValueError("expected")
    assert not ops._IMAGE_ENCODE.get()


def norm_silu(x, norm, cond=None):
    if cond is None:
        return F.silu(norm(x))
    else:
        return F.silu(norm(x, cond))


class ResnetBlock3D(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.GroupNorm(4, 8)

    def forward(self, x):
        return norm_silu(x, self.norm) + x


class EncoderFCN3D(ResnetBlock3D):
    pass


def get_group_norm_3d():
    return nn.GroupNorm


def _merge_time_to_batch(x):
    batch, channels, frames, height, width = x.shape
    return x.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, 1, height, width)


def _split_time_from_batch(x, batch):
    _, channels, _, height, width = x.shape
    frames = x.shape[0] // batch
    return x.reshape(batch, frames, channels, height, width).permute(0, 2, 1, 3, 4).contiguous()


class TemporalIsolatedSpatialParallelGroupNorm(nn.GroupNorm):
    def forward(self, x):
        return _split_time_from_batch(super().forward(_merge_time_to_batch(x)), x.shape[0])


def test_private_dispatch_keeps_decoder_and_other_instances_unchanged(monkeypatch):
    calls = []

    def fused(x, weight, bias, groups, eps):
        calls.append(x)
        return (F.silu(F.group_norm(x, groups, weight, bias, eps)),)

    _backend(monkeypatch, fused)
    model = nn.Module()
    model.encoder = EncoderFCN3D().eval()
    model.decoder = ResnetBlock3D().eval()
    other = ResnetBlock3D().eval()
    global_helper = ResnetBlock3D.forward.__globals__["norm_silu"]
    device = Device()
    assert ops.install_npu_group_norm_silu(model, device=device) == 1
    assert ops.install_npu_group_norm_silu(model, device=device) == 1
    assert ResnetBlock3D.forward.__globals__["norm_silu"] is global_helper
    assert "forward" not in model.decoder.__dict__
    assert "forward" not in other.__dict__
    x = torch.randn(1, 8, 1, 3, 5)
    expected = global_helper(x, model.encoder.norm) + x
    assert torch.equal(model.encoder(x), expected)
    assert not calls
    monkeypatch.setattr(ops, "_eligible", lambda *_: True)
    assert torch.equal(model.encoder(x), expected)
    assert len(calls) == 1
    model.decoder(x)
    other(x)
    assert len(calls) == 1


def test_unknown_encoder_and_norm_subclasses_keep_original_forward(monkeypatch):
    impostor = type("EncoderFCN3D", (EncoderFCN3D,), {})
    model = nn.Module()
    model.encoder = impostor().eval()
    assert ops.install_npu_group_norm_silu(model, device=Device()) == 0
    assert "forward" not in model.encoder.__dict__

    _backend(monkeypatch, lambda *_: ())
    model.encoder = EncoderFCN3D().eval()
    other_norm = type("SpatialParallelGroupNorm", (nn.GroupNorm,), {})
    model.encoder.norm = other_norm(4, 8).eval()
    assert ops.install_npu_group_norm_silu(model, device=Device()) == 1
    assert not model.encoder.norm._omni_group_norm_silu_supported


def test_video_temporal_isolation_and_independent_scope(monkeypatch):
    calls = []

    def fused(x, weight, bias, groups, eps):
        calls.append(tuple(x.shape))
        return (F.silu(F.group_norm(x, groups, weight, bias, eps)),)

    _backend(monkeypatch, fused)
    model = nn.Module()
    model.encoder = EncoderFCN3D().eval()
    model.encoder.norm = TemporalIsolatedSpatialParallelGroupNorm(4, 8).eval()
    assert ops.install_npu_group_norm_silu(model, device=Device()) == 1
    monkeypatch.setattr(ops, "_eligible", lambda *_: ops._VIDEO_ENCODE.get())

    x = torch.randn(2, 8, 3, 3, 5)
    expected = norm_silu(x, model.encoder.norm) + x
    with torch.inference_mode(), ops.image_encode_context():
        assert torch.equal(model.encoder(x), expected)
    assert calls == []

    with torch.inference_mode(), ops.video_encode_context():
        assert torch.equal(model.encoder(x), expected)
    assert calls == [(6, 8, 1, 3, 5)]


def test_temporal_merge_materializes_contiguous_kernel_input(monkeypatch):
    merged_views = []
    merged_layouts = []
    fused_inputs = []

    def fused(x, weight, bias, groups, eps):
        fused_inputs.append(x)
        return (F.silu(F.group_norm(x, groups, weight, bias, eps)),)

    _backend(monkeypatch, fused)

    original_merge = _merge_time_to_batch

    def noncontiguous_merge(x):
        merged = original_merge(x)
        # Same values, deliberately non-contiguous layout (a strided view), so
        # the fused stub sees a non-contiguous buffer unless the production path
        # materialises it.
        padded = torch.zeros(*merged.shape[:-1], merged.shape[-1] * 2, dtype=merged.dtype)
        padded[..., ::2] = merged
        view = padded[..., ::2]
        merged_views.append(view)
        merged_layouts.append(view.is_contiguous())
        return view

    monkeypatch.setitem(get_group_norm_3d.__globals__, "_merge_time_to_batch", noncontiguous_merge)
    model = nn.Module()
    model.encoder = EncoderFCN3D().eval()
    model.encoder.norm = TemporalIsolatedSpatialParallelGroupNorm(4, 8).eval()
    assert ops.install_npu_group_norm_silu(model, device=Device()) == 1
    monkeypatch.setattr(ops, "_eligible", lambda *_: ops._VIDEO_ENCODE.get())

    x = torch.randn(2, 8, 3, 3, 5)
    norm = model.encoder.norm
    per_frame = torch.stack(
        [
            F.silu(F.group_norm(x[:, :, t], norm.num_groups, norm.weight, norm.bias, norm.eps))
            for t in range(x.shape[2])
        ],
        dim=2,
    )
    with torch.inference_mode(), ops.video_encode_context():
        actual = model.encoder(x)

    # Hard layout assertions: the merge view is non-contiguous, but the fused
    # stub must receive a materialised contiguous buffer.
    assert merged_layouts == [False]
    assert len(fused_inputs) == 1
    assert fused_inputs[0].is_contiguous()

    # Bitwise batched control: the same fused op on the materialised merged
    # view, split back to NCTHW and added to the residual, must match exactly.
    batched = F.silu(
        F.group_norm(merged_views[0].contiguous(), norm.num_groups, norm.weight, norm.bias, norm.eps)
    )
    batched_actual = _split_time_from_batch(batched, x.shape[0]) + x
    assert torch.equal(actual, batched_actual)

    # Per-frame mathematical reference: the batched reduction order can differ
    # from a per-frame reduction by 1 ULP (observed max_abs 1.19e-7, 1/720
    # elements, in the project CPU environment), so compare with a tight FP32
    # tolerance; the bitwise batched control above pins the layout path.
    torch.testing.assert_close(actual, per_frame + x, rtol=0, atol=1e-6)


def test_missing_backend_does_not_install(monkeypatch):
    _backend(monkeypatch)
    model = nn.Module()
    model.encoder = EncoderFCN3D().eval()
    assert ops.install_npu_group_norm_silu(model, device=Device()) == 0
    assert "forward" not in model.encoder.__dict__


def test_video_ordinary_group_norm_keeps_ncthw(monkeypatch):
    calls = []

    def fused(x, weight, bias, groups, eps):
        calls.append(tuple(x.shape))
        return (F.silu(F.group_norm(x, groups, weight, bias, eps)),)

    _backend(monkeypatch, fused)
    model = nn.Module()
    model.encoder = EncoderFCN3D().eval()
    assert ops.install_npu_group_norm_silu(model, device=Device()) == 1
    monkeypatch.setattr(ops, "_eligible", lambda *_: ops._VIDEO_ENCODE.get())

    x = torch.randn(2, 8, 3, 3, 5)
    expected = norm_silu(x, model.encoder.norm) + x
    with torch.inference_mode(), ops.video_encode_context():
        assert torch.equal(model.encoder(x), expected)
    assert calls == [(2, 8, 3, 3, 5)]


def test_temporal_helper_missing_falls_back_to_original_ncthw(monkeypatch):
    calls = []

    def fused(*args):
        calls.append(args[0])
        return (args[0],)

    _backend(monkeypatch, fused)
    namespace = get_group_norm_3d.__globals__
    merge_time = namespace["_merge_time_to_batch"]
    monkeypatch.setitem(namespace, "_merge_time_to_batch", None)
    model = nn.Module()
    model.encoder = EncoderFCN3D().eval()
    model.encoder.norm = TemporalIsolatedSpatialParallelGroupNorm(4, 8).eval()
    assert ops.install_npu_group_norm_silu(model, device=Device()) == 1
    monkeypatch.setitem(namespace, "_merge_time_to_batch", merge_time)
    monkeypatch.setattr(ops, "_eligible", lambda *_: True)

    x = torch.randn(2, 8, 3, 3, 5)
    expected = norm_silu(x, model.encoder.norm) + x
    with torch.inference_mode(), ops.video_encode_context():
        assert torch.equal(model.encoder(x), expected)
    assert calls == []


def _fused_calls():
    calls = []

    def fused(x, weight, bias, groups, eps):
        calls.append(tuple(x.shape))
        return (F.silu(F.group_norm(x, groups, weight, bias, eps)),)

    return calls, fused


def test_910b_target_device_installs_fusion(monkeypatch):
    calls, fused = _fused_calls()
    queries = []
    _backend(monkeypatch, fused, soc="Ascend910B4", queries=queries)
    model = nn.Module()
    model.encoder = EncoderFCN3D().eval()
    device = Device()
    assert ops.install_npu_group_norm_silu(model, device=device) == 1
    assert queries == [device]
    assert "forward" in model.encoder.__dict__
    monkeypatch.setattr(ops, "_eligible", lambda *_: True)
    x = torch.randn(1, 8, 1, 3, 5)
    assert torch.equal(model.encoder(x), norm_silu(x, model.encoder.norm) + x)
    assert calls == [(1, 8, 1, 3, 5)]


@pytest.mark.parametrize("soc", ["Ascend950PR_9579", "Ascend950DT_9582"])
def test_ascend950_target_device_installs_fusion(monkeypatch, soc):
    calls, fused = _fused_calls()
    queries = []
    _backend(monkeypatch, fused, soc=soc, queries=queries)
    model = nn.Module()
    model.encoder = EncoderFCN3D().eval()
    device = Device()
    assert ops.install_npu_group_norm_silu(model, device=device) == 1
    assert queries == [device]
    assert "forward" in model.encoder.__dict__
    monkeypatch.setattr(ops, "_eligible", lambda *_: True)
    x = torch.randn(1, 8, 1, 3, 5)
    assert torch.equal(model.encoder(x), norm_silu(x, model.encoder.norm) + x)
    assert calls == [(1, 8, 1, 3, 5)]


@pytest.mark.parametrize("soc", ["Ascend910_9392", "Ascend910C", "Ascend310P3", "", None])
def test_non_910b_or_unknown_soc_keeps_original_forward(monkeypatch, soc):
    calls, fused = _fused_calls()
    _backend(monkeypatch, fused, soc=soc)
    model = nn.Module()
    model.encoder = EncoderFCN3D().eval()
    assert ops.install_npu_group_norm_silu(model, device=Device()) == 0
    assert "forward" not in model.encoder.__dict__
    assert not hasattr(model.encoder.norm, "_omni_group_norm_silu_supported")
    x = torch.randn(1, 8, 1, 3, 5)
    with torch.inference_mode(), ops.image_encode_context():
        assert torch.equal(model.encoder(x), norm_silu(x, model.encoder.norm) + x)
    assert calls == []


def test_device_query_missing_or_failing_keeps_original_forward(monkeypatch):
    calls, fused = _fused_calls()
    backend = _backend(monkeypatch, fused)
    del backend.npu
    model = nn.Module()
    model.encoder = EncoderFCN3D().eval()
    assert ops.install_npu_group_norm_silu(model, device=Device()) == 0

    def failing(device):
        raise RuntimeError("device not initialized")

    backend.npu = SimpleNamespace(get_device_name=failing)
    assert ops.install_npu_group_norm_silu(model, device=Device()) == 0
    assert "forward" not in model.encoder.__dict__
    assert calls == []
