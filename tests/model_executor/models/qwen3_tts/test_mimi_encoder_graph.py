# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import pytest
import torch
from transformers.models.mimi.modeling_mimi import MimiConfig

from vllm_omni.model_executor.models.qwen3_tts.mimi_encoder_graph import (
    CUDAMimiEncoderGraphRunner,
    collect_causal_strided_convs,
)
from vllm_omni.model_executor.models.qwen3_tts.reference_encoder_graph import CapturedBucket
from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.modeling_qwen3_tts_tokenizer_v2 import (
    Qwen3TTSTokenizerV2Encoder,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def tiny_mimi() -> Qwen3TTSTokenizerV2Encoder:
    cfg = MimiConfig(
        audio_channels=1,
        num_filters=8,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        codebook_dim=16,
        codebook_size=32,
        num_quantizers=4,
        num_semantic_quantizers=1,
        upsampling_ratios=[2, 2, 2, 2],
        kernel_size=3,
        last_kernel_size=3,
        residual_kernel_size=3,
        num_residual_layers=1,
        compress=2,
        use_causal_conv=True,
        pad_mode="constant",
        sliding_window=32,
        use_cache=False,
        vector_quantization_hidden_dimension=16,
        upsample_groups=16,
        sampling_rate=24000,
    )
    return Qwen3TTSTokenizerV2Encoder(cfg).eval()


def test_valid_len_masking_matches_eager_fp32_at_non_multiple_lengths():
    torch.manual_seed(0)
    enc = tiny_mimi().to(torch.float32)
    strided, total_stride = collect_causal_strided_convs(enc)
    assert len(strided) == 5 and total_stride == 32

    runner = CUDAMimiEncoderGraphRunner(
        enc,
        device=torch.device("cpu"),
        dtype=torch.float32,
        downsample_rate=total_stride,
        num_quantizers=4,
        batch_buckets=(1, 2),
        frame_buckets=(8,),
    )
    features = []
    hook = enc.encoder_stages()[2].register_forward_hook(lambda _module, _args, output: features.append(output))
    runner.install_mask_hooks()
    try:
        for sample_len in (87, 96, 103, 145):
            valid_frames = (sample_len + total_stride - 1) // total_stride
            x = torch.randn(2, 1, sample_len, dtype=torch.float32)
            padded = torch.zeros(2, 1, 8 * total_stride, dtype=torch.float32)
            padded[:, :, :sample_len] = x
            with torch.inference_mode():
                runner.active_len_holder[0] = None
                ref = enc.encode(input_values=x, num_quantizers=4, return_dict=True).audio_codes[:, :4, :valid_frames]
                runner.active_len_holder[0] = torch.tensor(sample_len, dtype=torch.long)
                got = enc.encode(input_values=padded, num_quantizers=4, return_dict=True).audio_codes[
                    :, :4, :valid_frames
                ]
            expected, actual = features
            features.clear()
            torch.testing.assert_close(expected, actual[..., :valid_frames], atol=1e-5, rtol=1e-4)
            assert torch.equal(ref, got), f"Mismatch at sample_len={sample_len}"
    finally:
        hook.remove()
        runner.close()


def test_runner_fallbacks_rocm_oversize_clone_and_param_reallocation(monkeypatch):
    enc = tiny_mimi().to(torch.bfloat16)
    runner = CUDAMimiEncoderGraphRunner(
        enc,
        device=torch.device("cpu"),
        dtype=torch.bfloat16,
        downsample_rate=32,
        num_quantizers=4,
        batch_buckets=(1, 2),
        frame_buckets=(8,),
    )
    runner.capture()
    assert runner.maybe_encode(torch.randn(1, 1, 100, dtype=torch.bfloat16), 4) is None

    class FakeGraph:
        def replay(self):
            pass

    runner.param_ptrs = tuple(p.data_ptr() for p in runner.params)
    runner.captured[(2, 8)] = CapturedBucket(
        graph=FakeGraph(),
        static_in=torch.zeros(2, 1, 256, dtype=torch.bfloat16),
        static_len=torch.tensor(256, dtype=torch.long),
        static_out=torch.ones(2, 4, 8, dtype=torch.long),
    )

    with torch.inference_mode():
        o1 = runner.maybe_encode(torch.randn(2, 1, 100, dtype=torch.bfloat16), 4)
        assert o1 is not None and o1.shape == (2, 4, 4)
        o1.fill_(99)
        o2 = runner.maybe_encode(torch.randn(2, 1, 100, dtype=torch.bfloat16), 4)
        assert o2 is not None and int(o2[0, 0, 0]) == 1
        assert runner.maybe_encode(torch.randn(3, 1, 100, dtype=torch.bfloat16), 4) is None
        assert runner.maybe_encode(torch.randn(1, 1, 300, dtype=torch.bfloat16), 4) is None
        pinned = next(enc.parameters()).detach()
        enc.to(dtype=torch.float32)
        enc.to(dtype=torch.bfloat16)
        assert pinned.data_ptr() != next(enc.parameters()).data_ptr()
        assert runner.maybe_encode(torch.randn(2, 1, 100, dtype=torch.bfloat16), 4) is None

    monkeypatch.setattr(torch.version, "hip", "6.2.0", raising=False)
    rocm_runner = CUDAMimiEncoderGraphRunner(
        enc, device=torch.device("cuda:0"), dtype=torch.bfloat16, downsample_rate=32, num_quantizers=4
    )
    rocm_runner.device = torch.device("cuda:0")
    rocm_runner.capture()
    assert len(rocm_runner.captured) == 0


@pytest.mark.parametrize("failure", ["hook", "pool"])
def test_failed_capture_restores_forward(monkeypatch, failure):
    from vllm_omni.model_executor.models.qwen3_tts import mimi_encoder_graph as mimi

    enc = tiny_mimi()
    runner = CUDAMimiEncoderGraphRunner(
        enc, device=torch.device("cpu"), dtype=torch.float32, downsample_rate=32, num_quantizers=4
    )
    runner.device = torch.device("cuda")
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    original = [(conv, conv.forward) for conv, _ in runner.strided_convs]
    bind = mimi.MethodType

    def bind_hook(fn, conv):
        if failure == "hook" and conv is original[1][0]:
            raise RuntimeError("hook")
        return bind(fn, conv)

    def pool():
        raise RuntimeError("pool")

    monkeypatch.setattr(mimi, "MethodType", bind_hook)
    monkeypatch.setattr(torch.cuda, "graph_pool_handle", pool)
    for _ in range(2):
        with pytest.raises(RuntimeError, match=failure):
            runner.capture()
        assert all(conv.forward == forward for conv, forward in original)
        assert not runner.orig_forwards
        assert not runner.captured
        assert runner.active_len_holder[0] is None


@pytest.mark.parametrize("checkpoint", [False, True])
def test_reload_invalidates_mimi_state_before_writes(monkeypatch, checkpoint):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from transformers.models.mimi.modeling_mimi import MimiEuclideanCodebook
    from vllm.model_executor.model_loader.reload import inplace

    from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_talker import Qwen3TTSTalkerForConditionalGeneration

    model = Qwen3TTSTalkerForConditionalGeneration.__new__(Qwen3TTSTalkerForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.encoder = tiny_mimi()
    model._prompt_builder = Mock()
    old = model.mimi_graph_runner = Mock()
    model._prompt_builder.speaker_graph_runner = Mock()
    book = next(m for m in model.encoder.modules() if isinstance(m, MimiEuclideanCodebook))
    book.cluster_usage.fill_(1)
    book.embed_sum.zero_()
    book.embed_sum[1].fill_(2)
    query = torch.zeros(1, book.embed_sum.shape[1])
    assert book.quantize(query).item() == 0

    def write(config, target, weights, is_checkpoint_format, *, model_config=None, load_config=None):
        assert target is model and is_checkpoint_format == checkpoint
        assert model.mimi_graph_runner is None
        assert model._prompt_builder.speaker_graph_runner is None
        old.close.assert_called_once_with()
        model._prompt_builder.clear_weight_caches.assert_called_once_with()
        book.embed_sum.fill_(2)
        book.embed_sum[1].zero_()
        assert book.quantize(query).item() == 1
        raise RuntimeError("incomplete update")

    monkeypatch.setattr(inplace, "reload_weights_from_iterator", write)
    with pytest.raises(RuntimeError, match="incomplete update"):
        inplace.reload_weights(SimpleNamespace(), model, iter(()), None, checkpoint)
    assert model.mimi_graph_runner is None
    assert model._prompt_builder.speaker_graph_runner is None


@torch.inference_mode()
def test_streaming_mimi_skips_bucket_capture(monkeypatch):
    encoder = tiny_mimi()
    _, transformer, _ = encoder.encoder_stages()
    transformer.config.use_streaming = True
    runner = CUDAMimiEncoderGraphRunner(
        encoder, device=torch.device("cpu"), dtype=torch.float32, downsample_rate=32, num_quantizers=3
    )
    runner.device = torch.device("cuda")
    monkeypatch.setattr(torch.version, "hip", None, raising=False)
    runner.capture()
    assert not runner.captured
    values = torch.randn(1, 1, 2015)
    assert runner.maybe_encode(values, 3) is None
    eager = encoder.encode(input_values=values, num_quantizers=3, return_dict=True)
    assert eager.audio_codes.shape[-1] == 62
