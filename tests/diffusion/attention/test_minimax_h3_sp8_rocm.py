# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fresh source-build numerical checks, including the padding document output."""

import pytest
import torch

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata, PackedPaddingMetadata
from vllm_omni.diffusion.attention.backends.flash_attn import FlashAttentionImpl
from vllm_omni.diffusion.models.minimax_h3.attention import rocm_sp8
from vllm_omni.diffusion.models.minimax_h3.rocm_kernels.build import default_output, validate_code_object
from vllm_omni.platforms import current_omni_platform

pytestmark = [
    pytest.mark.core_model,
    pytest.mark.diffusion,
    *hardware_marks(res={"rocm": "MI350"}, num_cards=1),
    pytest.mark.skipif(not current_omni_platform.is_rocm(), reason="ROCm required"),
]


def _implementations(monkeypatch):
    device = torch.device("cuda", torch.accelerator.current_device_index())
    backend = torch.get_device_module(device)
    if backend.get_device_properties(device).gcnArchName.split(":")[0] != "gfx950":
        pytest.skip("gfx950 required")
    if not default_output().is_file():
        pytest.skip("Build the optional assembly cache before this test")
    validate_code_object(default_output())
    monkeypatch.setenv("VLLM_OMNI_H3_SP8_FAST_ATTENTION", "1")
    stock = FlashAttentionImpl(num_heads=7, head_size=128, softmax_scale=128**-0.5)
    if stock._kernel_variant != "aiter":
        pytest.skip("Public AITER reference is required")
    fast = rocm_sp8.MiniMaxH3SP8FlashAttentionImpl(num_heads=7, head_size=128, softmax_scale=128**-0.5)
    module = rocm_sp8._module(device, backend)
    assert module is not None, "Optional source module failed to load"
    return device, backend, stock, fast, module


@pytest.mark.slow
@pytest.mark.parametrize("cut", sorted(rocm_sp8._CUTS))
@pytest.mark.parametrize("seed", [17, 93])
@torch.inference_mode()
def test_full_two_document_output_matches_public_aiter(cut, seed, monkeypatch):
    device, _, stock, fast, module = _implementations(monkeypatch)
    generator = torch.Generator(device=device).manual_seed(seed)
    query, key, value = (
        torch.randn(rocm_sp8._SHAPE, device=device, dtype=torch.bfloat16, generator=generator) for _ in range(3)
    )
    bounds = torch.tensor([0, cut, 37760], dtype=torch.int32, device=device)
    metadata = AttentionMetadata(
        extra={"cu_seqlens_q": bounds, "cu_seqlens_k": bounds, "max_seqlen_q": cut, "max_seqlen_k": cut},
        packed_padding=PackedPaddingMetadata(cut, cut, bounds[:2], bounds[:2]),
    )
    calls = []
    original = module.forward

    def witness(*args, **kwargs):
        calls.append(True)
        return original(*args, **kwargs)

    monkeypatch.setattr(module, "forward", witness)
    actual = fast.forward_hip(query, key, value, metadata)
    expected = stock.forward_hip(query, key, value, metadata)
    assert calls == [True], "Numerical comparison must execute the source-built specialization"
    torch.testing.assert_close(actual, expected, atol=1e-3, rtol=2e-2)
    assert torch.isfinite(actual).all()


@torch.inference_mode()
def test_nondefault_stream_and_retained_output(monkeypatch):
    device, backend, stock, _, module = _implementations(monkeypatch)
    generator = torch.Generator(device=device).manual_seed(9)
    query, key, value = (
        torch.randn(rocm_sp8._SHAPE, device=device, dtype=torch.bfloat16, generator=generator) for _ in range(3)
    )
    bounds = torch.tensor([0, 37750, 37760], dtype=torch.int32, device=device)
    metadata = AttentionMetadata(
        extra={"cu_seqlens_q": bounds, "cu_seqlens_k": bounds, "max_seqlen_q": 37750, "max_seqlen_k": 37750},
    )
    stream = torch.Stream(device=device)
    stream.wait_stream(backend.current_stream(device))
    with stream:
        prior = module.forward(query, key, value, bounds)
        snapshot = prior.clone()
        current = module.forward(query, key, value, bounds)
    backend.current_stream(device).wait_stream(stream)
    torch.testing.assert_close(prior, snapshot, atol=0, rtol=0)
    assert prior.data_ptr() != current.data_ptr()
    torch.testing.assert_close(prior, stock.forward_hip(query, key, value, metadata), atol=1e-3, rtol=2e-2)


@torch.inference_mode()
def test_prepared_module_graph_replay(monkeypatch):
    device, backend, stock, _, module = _implementations(monkeypatch)
    generator = torch.Generator(device=device).manual_seed(21)
    query, key, value = (
        torch.randn(rocm_sp8._SHAPE, device=device, dtype=torch.bfloat16, generator=generator) for _ in range(3)
    )
    bounds = torch.tensor([0, 37750, 37760], dtype=torch.int32, device=device)
    metadata = AttentionMetadata(
        extra={"cu_seqlens_q": bounds, "cu_seqlens_k": bounds, "max_seqlen_q": 37750, "max_seqlen_k": 37750},
    )
    outputs: list[torch.Tensor] = []

    def launch():
        outputs[:] = [module.forward(query, key, value, bounds)]

    for _ in range(3):
        launch()
    graph = current_omni_platform.capture_graph(launch)
    assert graph is not None
    for seed in (23, 89):
        generator.manual_seed(seed)
        for tensor in (query, key, value):
            tensor.normal_(generator=generator)
        current_omni_platform.replay_graph(graph, launch)
        torch.testing.assert_close(outputs[0], stock.forward_hip(query, key, value, metadata), atol=1e-3, rtol=2e-2)
