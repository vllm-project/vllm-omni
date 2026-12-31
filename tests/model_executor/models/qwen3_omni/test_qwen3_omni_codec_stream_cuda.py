# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import gc
import weakref
from types import SimpleNamespace

import pytest
import torch
from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeCode2WavConfig
from vllm import envs

from tests.helpers.mark import hardware_marks
from vllm_omni.model_executor.models.qwen3_omni import codec_stream as codec_stream_mod
from vllm_omni.model_executor.models.qwen3_omni.codec_stream import (
    CodecStream,
    _supports_time_major_stream,
)
from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_code2wav import Qwen3OmniMoeCode2Wav

pytestmark = [pytest.mark.core_model, *hardware_marks(res={"cuda": "L4"}, num_cards=1)]


def _make_cuda_code2wav(
    dtype: torch.dtype = torch.bfloat16,
    *,
    time_major_conv: bool = True,
    decoder_dim: int = 32,
    hidden_size: int = 32,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 4,
    attention_bias: bool = False,
) -> Qwen3OmniMoeCode2Wav:
    config = Qwen3OmniMoeCode2WavConfig(
        hidden_size=hidden_size,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        attention_bias=attention_bias,
        num_quantizers=2,
        codebook_size=16,
        sliding_window=6,
        decoder_dim=decoder_dim,
        upsample_rates=[8, 5, 4, 3],
        upsampling_ratios=[2, 2],
    )
    config._attn_implementation = "sdpa"
    extra = {
        "codec_fused_snake": True,
        "codec_time_major_conv": time_major_conv,
        "codec_cudnn_fp32_fallback": False,
    }
    torch.manual_seed(0)
    model = (
        Qwen3OmniMoeCode2Wav(
            vllm_config=SimpleNamespace(
                model_config=SimpleNamespace(hf_config=config, stage_connector_config={"extra": extra}),
                device_config=SimpleNamespace(device="cuda"),
            )
        )
        .to(device="cuda", dtype=dtype)
        .eval()
    )
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith(("alpha", "beta")):
                param.uniform_(-0.5, 0.5)
            elif name.endswith("gamma"):
                param.uniform_(0.5, 1.0)
    model.precompute_snake_caches()
    model.enable_time_major_conv()
    assert (model._time_major_stack is not None) == time_major_conv
    return model


@pytest.mark.parametrize(
    ("dtype", "tol"),
    [(torch.float32, 2e-4), (torch.bfloat16, 5e-2), (torch.float16, 2e-2)],
)
@pytest.mark.parametrize(("first", "steady", "chunks"), [(1, 5, (1, 5, 5)), (4, 6, (4, 6, 6))])
@torch.inference_mode()
def test_time_major_stream_matches_full_decode(dtype, tol, first, steady, chunks):
    model = _make_cuda_code2wav(dtype=dtype, time_major_conv=True)
    total_frames = sum(chunks)
    gen = torch.Generator(device="cuda").manual_seed(719)
    codes = torch.randint(16, (3, 2, total_frames), generator=gen, device="cuda")

    expected = model(codes).float()

    stream = CodecStream(capacity=6, first=first, steady=steady)
    parts = []
    start = 0
    for step, width in enumerate(chunks):
        slots = torch.tensor([2, 0, 1] if step % 2 else [0, 1, 2], device="cuda", dtype=torch.long)
        inv = torch.argsort(slots)
        out = stream.decode(
            model,
            codes[slots, :, start : start + width],
            slots,
            torch.full_like(slots, start),
            step == 0,
        )
        assert stream._tm_decoder is not None
        parts.append(out[inv])
        start += width

    actual = torch.cat(parts, dim=-1).float()
    assert actual.shape == expected.shape
    scale = expected.abs().max().clamp_min(1e-6)
    torch.testing.assert_close(actual / scale, expected / scale, rtol=0, atol=tol)


@torch.inference_mode()
def test_time_major_stream_exercises_dilated_igemm_in_bf16():
    """Real decoder_dim=1536 hits the dilated implicit-GEMM and conv_out_taps kernels."""
    model = _make_cuda_code2wav(dtype=torch.bfloat16, time_major_conv=True, decoder_dim=1536)
    gen = torch.Generator(device="cuda").manual_seed(123)
    codes = torch.randint(16, (2, 2, 10), generator=gen, device="cuda")
    expected = model(codes).float()

    stream = CodecStream(capacity=4, first=4, steady=6)
    slots = torch.tensor([0, 1], device="cuda", dtype=torch.long)
    out0 = stream.decode(model, codes[:, :, :4], slots, torch.zeros_like(slots), True)
    out1 = stream.decode(model, codes[:, :, 4:], slots, torch.full_like(slots, 4), False)
    assert stream._tm_decoder is not None
    actual = torch.cat([out0, out1], dim=-1).float()

    assert actual.shape == expected.shape
    scale = expected.abs().max().clamp_min(1e-6)
    torch.testing.assert_close(actual / scale, expected / scale, rtol=0, atol=6e-2)


@torch.inference_mode()
def test_time_major_stream_slot_reuse_has_no_cross_request_leak():
    model = _make_cuda_code2wav(dtype=torch.bfloat16, time_major_conv=True)
    gen = torch.Generator(device="cuda").manual_seed(99)
    codes_a = torch.randint(16, (1, 2, 10), generator=gen, device="cuda")
    codes_b = torch.randint(16, (1, 2, 10), generator=gen, device="cuda")

    slots = torch.tensor([0], device="cuda", dtype=torch.long)
    s_dirty = CodecStream(capacity=2, first=4, steady=6)
    s_dirty.decode(model, codes_a[:, :, :4], slots, torch.zeros_like(slots), True)
    s_dirty.decode(model, codes_a[:, :, 4:], slots, torch.full_like(slots, 4), False)
    reused_0 = s_dirty.decode(model, codes_b[:, :, :4], slots, torch.zeros_like(slots), True)
    reused_1 = s_dirty.decode(model, codes_b[:, :, 4:], slots, torch.full_like(slots, 4), False)

    s_clean = CodecStream(capacity=2, first=4, steady=6)
    clean_0 = s_clean.decode(model, codes_b[:, :, :4], slots, torch.zeros_like(slots), True)
    clean_1 = s_clean.decode(model, codes_b[:, :, 4:], slots, torch.full_like(slots, 4), False)

    torch.testing.assert_close(reused_0, clean_0, rtol=0, atol=0)
    torch.testing.assert_close(reused_1, clean_1, rtol=0, atol=0)


@torch.inference_mode()
def test_time_major_stream_cudagraph_replay_and_partitioning_match_eager():
    model = _make_cuda_code2wav(dtype=torch.bfloat16, time_major_conv=True)
    gen = torch.Generator(device="cuda").manual_seed(314)
    codes = torch.randint(16, (3, 2, 10), generator=gen, device="cuda")

    stream = CodecStream(capacity=4, first=4, steady=6)
    stream.warmup(model, batch_sizes=[1, 2])
    assert stream._tm_decoder is not None

    out0 = stream.run(
        model,
        codes[:, :, :4],
        [4, 4, 4],
        [0, 0, 0],
        ["r0", "r1", "r2"],
        [0, 0, 0],
        [True, True, True],
    )
    out1 = stream.run(
        model,
        codes,
        [10, 8, 10],
        [4, 4, 4],
        ["r0", "r1", "r2"],
        [1, 1, 1],
        [False, False, False],
    )
    assert "r0" in stream.owners and "r1" not in stream.owners and "r2" in stream.owners

    eager = CodecStream(capacity=4, first=4, steady=6)
    slots = torch.tensor([0, 1, 2], device="cuda", dtype=torch.long)
    e0 = eager.decode(model, codes[:, :, :4], slots, torch.zeros_like(slots), True)
    e1 = eager.decode(model, codes[:, :, 4:], slots, torch.full_like(slots, 4), False)

    for idx in range(3):
        torch.testing.assert_close(out0[idx], e0[idx], rtol=0, atol=0)
    torch.testing.assert_close(out1[0], e1[0], rtol=0, atol=0)
    torch.testing.assert_close(out1[1], e1[1, :, : 4 * model.total_upsample], rtol=0, atol=0)
    torch.testing.assert_close(out1[2], e1[2], rtol=0, atol=0)


@torch.inference_mode()
def test_time_major_stream_rebuilds_on_reload_and_falls_back(monkeypatch):
    model = _make_cuda_code2wav(dtype=torch.float32, time_major_conv=True)
    codes = torch.randint(16, (1, 2, 4), device="cuda")
    slots = torch.tensor([0], device="cuda", dtype=torch.long)
    starts = torch.zeros_like(slots)

    stream = CodecStream(capacity=2, first=4, steady=4)
    before = stream.decode(model, codes, slots, starts, True)
    old_decoder = stream._tm_decoder
    assert old_decoder is not None

    model.disable_time_major_conv()
    fallback = stream.decode(model, codes, slots, starts, True)
    assert stream._tm_decoder is None
    torch.testing.assert_close(fallback, before, rtol=0, atol=2e-4)

    with torch.no_grad():
        model.decoder[-1].conv.bias.add_(0.25)
    model.precompute_snake_caches()
    model.enable_time_major_conv()
    after = stream.decode(model, codes, slots, starts, True)
    assert stream._tm_decoder is not None and stream._tm_decoder is not old_decoder
    assert not torch.allclose(after, before)
    torch.testing.assert_close(after, model(codes), rtol=0, atol=2e-4)

    monkeypatch.setattr(codec_stream_mod, "HAS_TRITON", False)
    no_triton = stream.decode(model, codes, slots, starts, True)
    assert stream._tm_decoder is None
    torch.testing.assert_close(no_triton, after, rtol=0, atol=2e-4)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"num_attention_heads": 4, "num_key_value_heads": 2},
        {"attention_bias": True},
        {"hidden_size": 48, "num_attention_heads": 4, "num_key_value_heads": 4},
    ],
)
@torch.inference_mode()
def test_time_major_stream_rejects_unsupported_model_configs(kwargs):
    model = _make_cuda_code2wav(dtype=torch.bfloat16, time_major_conv=True, **kwargs)
    assert not _supports_time_major_stream(model)


@torch.inference_mode()
def test_time_major_stream_respects_batch_invariant_flag(monkeypatch):
    model = _make_cuda_code2wav(dtype=torch.bfloat16, time_major_conv=True)
    assert _supports_time_major_stream(model)
    monkeypatch.setattr(envs, "VLLM_BATCH_INVARIANT", True)
    assert not _supports_time_major_stream(model)


@torch.inference_mode()
def test_time_major_stream_handles_none_head_dim_and_missing_norm_weight(monkeypatch):
    model = _make_cuda_code2wav(dtype=torch.float32, time_major_conv=True)
    codes = torch.randint(16, (1, 2, 4), device="cuda")
    slots = torch.tensor([0], device="cuda", dtype=torch.long)
    starts = torch.zeros_like(slots)

    monkeypatch.setattr(model.config, "head_dim", None, raising=False)
    stream = CodecStream(capacity=2, first=4, steady=4)
    out = stream.decode(model, codes, slots, starts, True)
    assert stream._tm_decoder is not None
    torch.testing.assert_close(out, model(codes), rtol=0, atol=2e-4)

    monkeypatch.setattr(model.pre_transformer, "norm", torch.nn.Identity())
    assert not _supports_time_major_stream(model)
    fallback = stream.decode(model, codes, slots, starts, True)
    assert stream._tm_decoder is None
    assert fallback.shape == out.shape


@torch.inference_mode()
def test_time_major_stream_has_no_reference_cycle():
    model = _make_cuda_code2wav(dtype=torch.bfloat16, time_major_conv=True)
    stream = CodecStream(capacity=2, first=4, steady=4)
    stream.warmup(model, batch_sizes=[1])
    assert stream._tm_decoder is not None

    model_ref = weakref.ref(model)
    stream_ref = weakref.ref(stream)
    stream.reset()
    assert stream._tm_decoder is None
    del stream, model
    gc.collect()
    assert model_ref() is None
    assert stream_ref() is None
