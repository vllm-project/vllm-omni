# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Numerical checks for Qwen-Image 2.1 decode and PIL conversion."""

import json
from types import SimpleNamespace

import pytest
import torch
from diffusers.image_processor import VaeImageProcessor
from diffusers.models.normalization import RMSNorm

from tests.helpers.device import DEVICE_TYPE
from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.models.qwen_image_21.decode_qkv import maybe_decode_qkv
from vllm_omni.diffusion.models.qwen_image_21.pipeline_qwen_image_21 import get_qwen_image_21_post_process_func
from vllm_omni.diffusion.models.qwen_image_21.qwen_image_21_transformer import _apply_qwen_image21_rotary_emb

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@pytest.mark.cpu
def test_decode_qkv_cpu_fallback():
    x = torch.empty(1, 3, 12288, dtype=torch.bfloat16)
    w = x.new_ones(128)
    freqs = torch.ones(3, 64, dtype=torch.complex64)
    prefix = x.new_zeros(1, 7, 32, 128)
    assert maybe_decode_qkv(x, w, w, freqs, prefix, prefix, 1e-6) is None


@hardware_test(res={"cuda": "H100"}, num_cards=1)
@torch.inference_mode()
def test_compiled_decode_qkv():
    device = torch.device(DEVICE_TYPE)
    if torch.get_device_module(device).get_device_capability(device) != (9, 0) or not str(torch.__version__).startswith(
        "2.14."
    ):
        pytest.skip("Only qualified on SM90 with PyTorch 2.14")
    torch.manual_seed(47)

    norm_q, norm_k = (RMSNorm(128, eps=1e-6).to(device=device, dtype=torch.bfloat16) for _ in range(2))
    norm_q.weight.normal_()
    norm_k.weight.normal_()

    def reference(x, freqs, pk, pv):
        # Match the actual attention graph. With dynamic shapes, chunk(3)
        # can give Inductor a different RMSNorm reduction from fixed splits.
        q, k, v = (t.unflatten(-1, (32, 128)) for t in x.split([4096, 4096, 4096], dim=-1))
        q = _apply_qwen_image21_rotary_emb(norm_q(q).to(v.dtype), freqs)
        k = _apply_qwen_image21_rotary_emb(norm_k(k).to(v.dtype), freqs)
        return q, torch.cat((pk, k), 1), torch.cat((pv, v), 1)

    expected = torch.compile(reference, fullgraph=True, dynamic=True)
    candidate = torch.compile(maybe_decode_qkv, fullgraph=True, dynamic=True)
    for length, prefix in [(1024, 25), (257, 1077), (4096, 4131)]:
        x = torch.randn(1, length, 12288, device=device, dtype=torch.bfloat16)
        pk = torch.randn(1, prefix, 32, 128, device=device, dtype=x.dtype)
        pv = torch.randn_like(pk)
        angles = torch.randn(length, 64, device=device)
        freqs = torch.polar(torch.ones_like(angles), angles)
        args = (x, norm_q.weight, norm_k.weight, freqs, pk, pv, norm_q.eps)
        assert maybe_decode_qkv(*args) is None
        out = candidate(*args)
        assert out is not None
        torch.testing.assert_close(out, expected(x, freqs, pk, pv), atol=0, rtol=0)

    assert candidate(*args[:3], freqs.unsqueeze(0), pk, pv, norm_q.eps) is None
    assert candidate(*args[:4], pk.float(), pv, norm_q.eps) is None
    assert candidate(*args[:4], pk, pv[:, 1:], norm_q.eps) is None


@hardware_test(res={"cuda": "L4"}, num_cards=1)
@torch.inference_mode()
def test_qwen21_bf16_postprocess_rgba(tmp_path):
    vae_dir = tmp_path / "vae"
    vae_dir.mkdir()
    (vae_dir / "config.json").write_text(json.dumps({"temperal_downsample": [False] * 4}))
    process = get_qwen_image_21_post_process_func(SimpleNamespace(model=str(tmp_path)))
    ref = VaeImageProcessor(vae_scale_factor=16)
    # Exercise every finite BF16 input, including rounding ties and clipping.
    values = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.bfloat16).nan_to_num()
    images = values.view(2, 4, 64, 128).to(DEVICE_TYPE)
    for image in (images, images.contiguous(memory_format=torch.channels_last)):
        before = image.clone()
        actual = process({"payload": {"image": image}, "metadata": {"tag": 1}})
        assert actual["metadata"] == {"tag": 1}
        output = actual["payload"]["image"]
        expected = ref.postprocess(image)
        assert len(output) == len(expected)
        for a, b in zip(output, expected, strict=True):
            assert a.mode == b.mode == "RGBA"
            assert a.size == b.size
            assert a.tobytes() == b.tobytes()
        assert torch.equal(image, before)
