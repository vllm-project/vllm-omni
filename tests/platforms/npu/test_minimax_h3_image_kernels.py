# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Numerical contract of the Ascend 910B MiniMax-H3-Image kernels."""

import pytest
import torch

pytest.importorskip("torch_npu")

from tests.helpers.mark import hardware_marks

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"npu": "A2"}, num_cards=1)]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("shape", [(64, 96), (32, 32), (256, 256)])
def test_vae_assembly_matches_unblended_neighbors(mocker, dtype, shape):
    from vllm_omni.diffusion.models.minimax_h3 import image_vae
    from vllm_omni.platforms.npu.models.minimax_h3_image_vae import assemble_image_vae_tiles

    generator = torch.Generator().manual_seed(47)
    tiles = torch.randn(2, 3, 1, 3, *shape, generator=generator).to("npu", dtype)
    rows = [list(row) for row in tiles]
    y_overlap, x_overlap = [9], [5, 12]
    expected = image_vae._assemble_tiles(rows, y_overlap, x_overlap)
    mocker.patch.object(image_vae, "_assemble_tiles", side_effect=AssertionError("Unexpected VAE tile fallback"))
    actual = assemble_image_vae_tiles(rows, y_overlap, x_overlap)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("width,oy,ox", [(384, 8, 8), (64, -1, 8), (64, 64, 8), (64, 8, -1), (64, 8, 65)])
def test_vae_assembly_falls_back_for_unsupported_geometry(mocker, width, oy, ox):
    from vllm_omni.diffusion.models.minimax_h3 import image_vae
    from vllm_omni.platforms.npu.models.minimax_h3_image_vae import assemble_image_vae_tiles

    tile = torch.empty(1, 3, 64, width, device="npu", dtype=torch.bfloat16)
    rows = [[tile, tile], [tile, tile]]
    fallback = mocker.patch.object(image_vae, "_assemble_tiles")
    assert assemble_image_vae_tiles(rows, [oy], [ox]) is fallback.return_value
    fallback.assert_called_once_with(rows, [oy], [ox])


@pytest.mark.parametrize("case", ["cpu", "rank", "kv_batch", "key_dtype", "value_dtype", "empty", "too_long"])
def test_packed_sdpa_rejects_unsupported_inputs(mocker, case):
    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, PackedPaddingMetadata
    from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl
    from vllm_omni.platforms.npu.models.minimax_h3_image_kernels import _MiniMaxH3ImageNPUSDPA

    device = "cpu" if case == "cpu" else "npu"
    q = torch.empty(1, 4096, 2, 128, device=device, dtype=torch.bfloat16)
    k = v = q
    if case == "rank":
        q = k = v = q.flatten(2)
    elif case == "kv_batch":
        k = v = q.expand(2, -1, -1, -1)
    elif case == "key_dtype":
        k = k.float()
    elif case == "value_dtype":
        v = v.float()
    length = {"empty": 0, "too_long": 4097}.get(case, 4096)
    cu = torch.tensor([0, 4096], device=device, dtype=torch.int32)
    metadata = AttentionMetadata(packed_padding=PackedPaddingMetadata(4096, length, cu, cu))
    fallback = mocker.patch.object(SDPAImpl, "forward_npu")
    impl = _MiniMaxH3ImageNPUSDPA(2, 128, 128**-0.5)
    assert impl.forward_npu(q, k, v, metadata) is fallback.return_value
    fallback.assert_called_once_with(q, k, v, metadata)


def test_packed_sdpa_keeps_padded_queries_and_excludes_padded_keys(mocker):
    import torch_npu

    from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, PackedPaddingMetadata
    from vllm_omni.diffusion.attention.backends.sdpa import SDPAImpl
    from vllm_omni.platforms.npu.models.minimax_h3_image_kernels import _MiniMaxH3ImageNPUSDPA

    generator = torch.Generator().manual_seed(17)
    q, k, v = torch.randn(3, 1, 4096, 2, 128, generator=generator).to("npu", torch.bfloat16)
    length = 4091
    v[:, length:] = 1000
    cu = torch.tensor([0, length], device="npu", dtype=torch.int32)
    metadata = AttentionMetadata(packed_padding=PackedPaddingMetadata(length, length, cu, cu))
    expected = SDPAImpl(2, 128, 128**-0.5).forward_npu(q, k, v, metadata)
    fusion = mocker.spy(torch_npu, "npu_fusion_attention")
    actual = _MiniMaxH3ImageNPUSDPA(2, 128, 128**-0.5).forward_npu(q, k, v, metadata)
    fusion.assert_called_once()
    assert actual.shape == q.shape
    torch.testing.assert_close(actual, expected, rtol=0.016, atol=0.001)


def test_image_resize_matches_pillow():
    from vllm_omni.diffusion.models.minimax_h3.pipeline_minimax_h3_image import minimax_h3_resize_image_output

    pixels = torch.randint(0, 256, (1, 3, 192, 256), dtype=torch.uint8, generator=torch.Generator().manual_seed(42))
    expected = minimax_h3_resize_image_output(pixels, 123, 85)
    actual = minimax_h3_resize_image_output(pixels.to("npu"), 123, 85)
    assert torch.equal(actual.cpu(), expected)


def test_projection_layout_is_idempotent(monkeypatch):
    import torch_npu

    from vllm_omni.platforms.npu.models import minimax_h3_image_kernels as kernels

    def candidate(x, up, down):
        return None

    monkeypatch.setattr(kernels, "_mindiesd_ffn", lambda: candidate)

    block = torch.nn.Module()
    block.attn = torch.nn.Module()
    block.mlp = torch.nn.Module()
    block.attn.qkv_proj = torch.nn.Linear(128, 384, bias=False)
    block.mlp.fc1 = torch.nn.Linear(128, 512, bias=False)
    block.mlp.fc2 = torch.nn.Linear(512, 128, bias=False)
    blocks = torch.nn.ModuleList([block]).to("npu", torch.bfloat16)
    expected = [weight.detach().cpu() for weight in blocks.parameters()]
    kernels.prepare_image_dit_weights(blocks)
    assert block.mlp.fused_ffn is candidate
    pointers = [weight.data_ptr() for weight in blocks.parameters()]
    kernels.prepare_image_dit_weights(blocks)
    assert block.mlp.fused_ffn is candidate
    for weight, original, pointer in zip(blocks.parameters(), expected, pointers):
        assert torch_npu.get_npu_format(weight) == 29
        assert weight.data_ptr() == pointer
        assert torch.equal(weight.detach().cpu(), original)


def test_image_ffn_rejects_missing_capability(monkeypatch):
    import sys

    from vllm_omni.platforms.npu.models.minimax_h3_image_kernels import _mindiesd_ffn

    monkeypatch.setitem(sys.modules, "mindiesd.layers", None)
    assert _mindiesd_ffn.__wrapped__() is None


def test_image_ffn_uses_only_supported_inputs(monkeypatch):
    import sys
    from types import ModuleType

    from vllm_omni.platforms.npu.models.minimax_h3_image_kernels import _mindiesd_ffn

    layer = ModuleType("mindiesd.layers")
    up = torch.zeros(8, 4)
    down = torch.zeros(4, 4)
    x = torch.zeros(2, 3, 4)

    def try_fused(value, w1, w2):
        assert value.is_contiguous() and w1 is up and w2 is down
        if value.shape != (6, 4):
            return None
        return value + 1

    monkeypatch.setattr(layer, "try_eagle_swiglu_ffn", try_fused, raising=False)
    monkeypatch.setitem(sys.modules, layer.__name__, layer)
    run = _mindiesd_ffn.__wrapped__()
    assert run is not None
    assert run(x[0], up, down) is None
    assert run(x.transpose(0, 1), up, down) is None
    assert torch.equal(run(x, up, down), x + 1)


def test_image_ffn_selected_kernel_error_propagates(monkeypatch):
    import sys
    from types import ModuleType

    from vllm_omni.platforms.npu.models.minimax_h3_image_kernels import _mindiesd_ffn

    layer = ModuleType("mindiesd.layers")

    def fail(*args):
        raise RuntimeError("native FFN failure")

    monkeypatch.setattr(layer, "try_eagle_swiglu_ffn", fail, raising=False)
    monkeypatch.setitem(sys.modules, layer.__name__, layer)
    run = _mindiesd_ffn.__wrapped__()
    assert run is not None
    with pytest.raises(RuntimeError, match="native FFN failure"):
        run(torch.zeros(2, 4), torch.zeros(8, 4), torch.zeros(4, 4))
