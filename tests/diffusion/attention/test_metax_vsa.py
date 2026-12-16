# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import sys
from contextlib import nullcontext
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, VideoTokenLayout, VideoTokenSpan
from vllm_omni.diffusion.attention.ops.block_sparse import resolve_block_sparse_provider
from vllm_omni.diffusion.attention.ops.metax_vsa import metax_vsa
from vllm_omni.diffusion.attention.selector import get_attn_backend_for_role
from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec
from vllm_omni.diffusion.models.minimax_h3.attention.fastvideo_h3 import MiniMaxH3VSAImpl
from vllm_omni.platforms import current_omni_platform
from vllm_omni.platforms.interface import OmniPlatform, OmniPlatformEnum

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture
def native(monkeypatch):
    mod = ModuleType("vllm_metax")
    api = Mock()
    monkeypatch.setattr(mod, "vsa", api, raising=False)
    monkeypatch.setitem(sys.modules, "vllm_metax", mod)
    monkeypatch.setattr(OmniPlatform, "_omni_enum", OmniPlatformEnum.CUDA, raising=False)
    monkeypatch.setattr(current_omni_platform, "get_fasth3_vsa_provider", OmniPlatform.get_fasth3_vsa_provider)
    resolve_block_sparse_provider.cache_clear()
    yield api
    resolve_block_sparse_provider.cache_clear()


def test_registration_and_device(native, monkeypatch):
    assert OmniPlatform.get_fasth3_vsa_provider("metax") is metax_vsa
    assert OmniPlatform.get_fasth3_vsa_provider("auto") is None
    monkeypatch.setattr(OmniPlatform, "_omni_enum", OmniPlatformEnum.NPU)
    assert OmniPlatform.get_fasth3_vsa_provider("metax") is None
    with pytest.raises(ValueError, match="C550"):
        metax_vsa.validate_device(torch.device("cpu"))
    device = Mock(spec=torch.device, type="cuda", index=2)
    native.is_available.return_value = False
    with pytest.raises(RuntimeError, match="USE_PRECOMPILED_KERNEL"):
        metax_vsa.validate_device(device)
    native.is_available.assert_called_once_with(device)
    monkeypatch.setitem(sys.modules, "vllm_metax", None)
    with pytest.raises(ImportError, match="source build"):
        metax_vsa.validate_device(device)


@pytest.fixture
def eager(native, monkeypatch):
    monkeypatch.setattr(metax_vsa, "validate_device", lambda device: None)
    module = SimpleNamespace(device=nullcontext, is_current_stream_capturing=Mock(return_value=False))
    monkeypatch.setattr(torch, "get_device_module", lambda device: module)
    return module


def test_h3_dispatch(native, eager):
    spec = AttentionSpec(backend="FASTVIDEO_VSA", fastvideo_vsa_provider="platform:metax", fastvideo_vsa_topk=1)
    _, selected = get_attn_backend_for_role("self", 128, AttentionConfig(default=spec))
    impl = MiniMaxH3VSAImpl(2, 128, 128**-0.5, backend_kwargs=selected.backend_kwargs())
    q = torch.ones(1, 192, 2, 128, dtype=torch.bfloat16)
    q[:, :, 1] = -1
    k = torch.zeros_like(q)
    k[:, 64:].view(1, 4, 4, 8, 2, 128)[:, :, :, :4] = 0.25
    v = torch.randn(q.shape, dtype=q.dtype, generator=torch.Generator().manual_seed(550))
    gate = torch.full_like(q, 0.5)
    meta = AttentionMetadata(
        extra={"vsa_h3_prefix_segments": (64,), "gate_compress": gate},
        video_layout=VideoTokenLayout(
            used_len=192, video_spans=(VideoTokenSpan(start=64, latent_grid=(4, 4, 8), role="target"),)
        ),
    )

    def forward(qh, kh, vh, ids, counts, tile, *, scale, check):
        assert tile == 64 and scale == 128**-0.5 and not check
        assert ids.dtype == counts.dtype == torch.int32
        assert counts.tolist() == [[[3, 2, 2], [3, 2, 2]]]
        assert all(x.shape == (1, 2, 192, 128) and x.is_contiguous() for x in (qh, kh, vh))
        return vh, None

    native.vsa_forward.side_effect = forward
    for sign in (1, -1):
        out = impl.forward(q, sign * k, v, meta)
        ids = native.vsa_forward.call_args.args[3]
        for head in range(2):
            picked = 1 if (head == 0) == (sign == 1) else 2
            assert ids[0, head].tolist() == [[0, 1, 2], [0, picked, -1], [0, picked, -1]]
        qh, kh, vh = native.vsa_forward.call_args.args[:3]
        qp, kp, vp = (x.float().reshape(1, 2, 3, 64, 128).mean(3) for x in (qh, kh, vh))
        coarse = ((qp @ kp.transpose(-1, -2)) * 128**-0.5).softmax(-1) @ vp
        expected = v + gate * coarse[:, :, 0:1].transpose(1, 2).to(v.dtype)
        torch.testing.assert_close(out, expected)


def test_reject_unsupported_inputs(native, eager, monkeypatch):
    q = torch.ones(1, 128, 2, 128, dtype=torch.bfloat16)
    mask = torch.ones(1, 2, 2, 2, dtype=torch.bool)
    sizes = torch.tensor([63, 64], dtype=torch.int32)
    args = (q, q, q, mask, sizes, 128**-0.5)
    with pytest.raises(ValueError, match="complete tiles"):
        metax_vsa(*args)
    eager.is_current_stream_capturing.return_value = True
    with pytest.raises(RuntimeError, match="graph capture"):
        metax_vsa(*args)
    monkeypatch.setattr(torch.compiler, "is_compiling", lambda: True)
    with pytest.raises(RuntimeError, match="eager"):
        metax_vsa(*args)
    native.vsa_forward.assert_not_called()
