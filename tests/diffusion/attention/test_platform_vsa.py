# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.attention.backends.abstract import (
    AttentionMetadata,
    PackedPaddingMetadata,
    VideoTokenLayout,
    VideoTokenSpan,
)
from vllm_omni.diffusion.attention.backends.fastvideo_vsa import FastVideoVSABackend, FastVideoVSAImpl
from vllm_omni.diffusion.attention.ops.block_sparse import resolve_block_sparse_provider
from vllm_omni.diffusion.attention.selector import get_attn_backend_for_role
from vllm_omni.diffusion.data import AttentionConfig, AttentionSpec
from vllm_omni.diffusion.models.minimax_h3.attention.fastvideo_h3 import MiniMaxH3VSAImpl
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]


@pytest.fixture
def provider(monkeypatch):
    kernel = Mock(supports_partial_tiles=True)
    lookup = Mock(side_effect=lambda name: kernel if name == "example" else None)
    monkeypatch.setattr(current_omni_platform, "get_fasth3_vsa_provider", lookup)
    resolve_block_sparse_provider.cache_clear()
    yield kernel, lookup
    resolve_block_sparse_provider.cache_clear()


def _spec(name="platform:example", precision="bf16"):
    return AttentionSpec(
        backend="FASTVIDEO_VSA", fastvideo_vsa_provider=name, fastvideo_vsa_precision=precision, fastvideo_vsa_topk=1
    )


def test_selection_is_explicit(provider):
    _, lookup = provider
    spec = _spec()
    lookup.assert_not_called()
    backend, selected = get_attn_backend_for_role("self", 128, AttentionConfig(default=spec))
    assert backend is FastVideoVSABackend
    assert selected.backend_kwargs() == {"provider": "platform:example", "topk": 1}
    lookup.assert_called_once_with("example")
    with pytest.raises(ValueError, match="Unknown FastH3"):
        get_attn_backend_for_role("self", 128, AttentionConfig(default=_spec("platform:missing")))
    with pytest.raises(ValueError, match="FastH3"):
        FastVideoVSAImpl(1, 128, 0.1, backend_kwargs=spec.backend_kwargs())
    with pytest.raises(ValueError, match="BF16"):
        _spec(precision="sage")
    with pytest.raises(ValueError, match="fastvideo_vsa_provider"):
        _spec("platform:")
    lookup.reset_mock()
    assert _spec("auto").backend_kwargs() == {"topk": 1}
    resolve_block_sparse_provider("auto", "bf16", torch.device("cpu"), torch.bfloat16, 128)
    lookup.assert_not_called()


def test_device_probe(provider):
    kernel, _ = provider
    device = torch.device("cpu:1")
    args = ("platform:example", "bf16", device, torch.bfloat16, 128)
    with pytest.raises(ValueError, match="tile64"):
        resolve_block_sparse_provider(*args, block_size=128)
    kernel.validate_device.assert_not_called()
    kernel.validate_device.side_effect = ImportError("missing kernel")
    with pytest.raises(ImportError, match="missing kernel"):
        resolve_block_sparse_provider(*args)
    kernel.validate_device.assert_called_once_with(device)


def _inputs():
    bounds = torch.tensor([0, 134], dtype=torch.int32)
    metadata = AttentionMetadata(
        packed_padding=PackedPaddingMetadata(q_length=134, kv_length=134, cu_seqlens_q=bounds, cu_seqlens_k=bounds),
        extra={"vsa_h3_prefix_segments": (6,)},
        video_layout=VideoTokenLayout(
            used_len=134, video_spans=(VideoTokenSpan(start=6, latent_grid=(4, 4, 8), role="target"),)
        ),
    )
    q = torch.ones(1, 192, 1, 128, dtype=torch.bfloat16)
    k = torch.zeros_like(q)
    k[:, 6:134].view(1, 4, 4, 8, 1, 128)[:, :, :, :4] = 0.25
    impl = MiniMaxH3VSAImpl(1, 128, 128**-0.5, backend_kwargs=_spec().backend_kwargs())
    return impl, metadata, q, k


def test_current_map_and_packed_output(provider):
    kernel, _ = provider
    kernel.side_effect = lambda q, k, v, mask, sizes, scale: v
    impl, meta, q, k = _inputs()
    v = torch.arange(192, dtype=q.dtype).view(1, 192, 1, 1).expand_as(q)
    for sign in (1, -1):
        out = impl.forward(q, sign * k, v, meta)
        _, _, _, mask, sizes, scale = kernel.call_args.args
        assert scale == 128**-0.5
        assert sizes.tolist() == [6, 64, 64]
        assert mask[0, 0, 0].all()
        assert mask[0, 0, 1:].tolist() == [[True, sign == 1, sign == -1]] * 2
        torch.testing.assert_close(out[:, :134], v[:, :134])
        assert not out[:, 134:].count_nonzero()


def test_no_silent_fallback(provider):
    kernel, _ = provider
    impl, meta, q, k = _inputs()
    kernel.supports_partial_tiles = False
    with pytest.raises(ValueError, match="complete tiles"):
        impl.forward(q, k, q, meta)
    kernel.assert_not_called()
    kernel.supports_partial_tiles = True
    kernel.return_value = q.float()
    with pytest.raises(ValueError, match="preserve"):
        impl.forward(q, k, q, meta)
    kernel.side_effect = RuntimeError("launch failed")
    with pytest.raises(RuntimeError, match="launch failed"):
        impl.forward(q, k, q, meta)
