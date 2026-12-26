# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""NPU codec graph routing preserves exact shapes and short-output chunks."""

import pytest
import torch

from vllm_omni.platforms.npu.models.code2wav_graph import NPUGraphDecoderWrapper

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class _ShortDecoder(torch.nn.Module):
    total_upsample = 4

    def forward(self, codes, *, graph_safe_mask=False):
        return codes[:, :1].float().repeat_interleave(4, dim=-1)[..., :-1]


def test_exact_shapes_and_outputs_are_preserved(monkeypatch):
    decoder = _ShortDecoder()
    wrapper = NPUGraphDecoderWrapper(decoder, 1)
    calls = []

    def run(operation, inputs, constants, compute):
        calls.append(tuple(inputs[0].shape))
        return compute(*inputs)

    monkeypatch.setattr(wrapper.runner, "run", run)
    for length in (3, 5, 3):
        codes = torch.arange(length).reshape(1, 1, length)
        torch.testing.assert_close(wrapper.decode(codes), decoder(codes), rtol=0, atol=0)
    assert calls == [(1, 1, 3), (1, 1, 5), (1, 1, 3)]


def test_chunked_decode_preserves_short_output_trim():
    decoder = _ShortDecoder()
    wrapper = NPUGraphDecoderWrapper(decoder, 1)
    codes = torch.arange(13).reshape(1, 1, 13)
    expected = torch.cat(
        [decoder(codes[..., :5]), decoder(codes[..., 3:10])[..., 8:], decoder(codes[..., 8:13])[..., 8:]], dim=-1
    )
    actual = wrapper.chunked_decode_with_cudagraph(codes, chunk_size=5, left_context_size=2)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


class _FunctionalGraph:
    def __init__(self, compute):
        self.compute = compute

    def replay(self, inputs):
        return tuple(output.detach().clone() for output in self.compute(*inputs))


def _capturing_wrapper(monkeypatch, decoder):
    wrapper = NPUGraphDecoderWrapper(decoder, 1)
    captured = []

    def capture(inputs, compute):
        captured.append(tuple(inputs[0].shape))
        return _FunctionalGraph(compute)

    monkeypatch.setattr(wrapper.runner, "_eligible", lambda inputs: True)
    monkeypatch.setattr(wrapper.runner, "capture", capture)
    return wrapper, captured


def test_warmup_captures_planned_shapes_then_serves_others_eagerly(monkeypatch):
    decoder = _ShortDecoder()
    wrapper, captured = _capturing_wrapper(monkeypatch, decoder)
    wrapper.warmup(torch.device("cpu"), [(1, 4), (2, 6)])
    assert captured == [(1, 1, 4), (2, 1, 6)]

    for shape in [(2, 1, 6), (3, 1, 6), (1, 1, 5)]:
        codes = torch.arange(shape[0] * shape[2]).reshape(*shape)
        torch.testing.assert_close(wrapper.decode(codes), decoder(codes), rtol=0, atol=0)
    assert captured == [(1, 1, 4), (2, 1, 6)]
    assert wrapper.runner.stats == {"captures": 2, "failed": 0, "hits": 1}


def test_default_streaming_plan_matches_talker_chunk_windows():
    from vllm_omni.platforms.npu.models.code2wav_graph import plan_code2wav_graph_shapes

    # initial_codec_chunk_frames=4, codec_chunk_frames=25, left context 25:
    # chunk 0 decodes 4 frames, chunk 1 decodes 4 + 25, then 25 + 25.
    shapes = plan_code2wav_graph_shapes(steady_window=50, start_windows=[4, 29], max_batch_size=64)
    assert shapes == [(1, 4), (1, 29), *((rows, 50) for rows in range(1, 31))]
    assert plan_code2wav_graph_shapes(steady_window=50, start_windows=[50], max_batch_size=8) == [
        (rows, 50) for rows in range(1, 9)
    ]
    assert plan_code2wav_graph_shapes(steady_window=50, batch_sizes=[4, 16, 2], max_batch_size=8) == [
        (1, 50),
        (2, 50),
        (4, 50),
    ]


@pytest.mark.parametrize(
    ("extra", "streaming", "expected_start"),
    [
        ({"initial_codec_chunk_frames": 4, "codec_chunk_frames": 25, "codec_left_context_frames": 25}, True, [4, 29]),
        (
            {"codec_chunk_ramp": [2, 8, 25], "codec_chunk_frames": 25, "codec_left_context_frames": 25},
            True,
            [2, 10, 35],
        ),
        ({"codec_chunk_frames": 25, "codec_left_context_frames": 25}, True, [25]),
        ({"codec_chunk_frames": 25, "codec_left_context_frames": 25}, False, [300]),
    ],
)
def test_qwen3_omni_plans_npu_shapes_from_connector_config(extra, streaming, expected_start):
    from types import SimpleNamespace

    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import Qwen3OmniMoeForConditionalGeneration

    model = object.__new__(Qwen3OmniMoeForConditionalGeneration)
    model.code2wav = SimpleNamespace(_max_decode_rows=8)
    model.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(stage_connector_config={"extra": extra}),
        scheduler_config=SimpleNamespace(max_num_seqs=4),
    )
    steady = 50 if streaming else 325
    shapes = model._plan_npu_code2wav_graph_shapes(streaming)
    if streaming:
        assert shapes == [*((1, window) for window in expected_start), *((rows, steady) for rows in range(1, 5))]
    else:
        assert shapes == [(rows, frames) for rows in range(1, 5) for frames in (300, 325)]


@pytest.mark.parametrize(
    ("max_num_seqs", "row_limit", "graph_budget", "expected_rows"),
    [(64, 8, 32, 8), (4, 8, 32, 4), (64, 3, 32, 3), (64, 24, 5, 2)],
)
def test_non_streaming_startup_plan_bounds_activation_size(
    monkeypatch, max_num_seqs, row_limit, graph_budget, expected_rows
):
    from types import SimpleNamespace

    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import Qwen3OmniMoeForConditionalGeneration
    from vllm_omni.platforms.npu.models import code2wav_graph

    model = object.__new__(Qwen3OmniMoeForConditionalGeneration)
    model.code2wav = SimpleNamespace(_max_decode_rows=row_limit)
    model.vllm_config = SimpleNamespace(scheduler_config=SimpleNamespace(max_num_seqs=max_num_seqs))
    monkeypatch.setattr(code2wav_graph, "MAX_CODE2WAV_GRAPHS", graph_budget)
    shapes = model._plan_npu_code2wav_graph_shapes(False)
    assert shapes == [(rows, frames) for rows in range(1, expected_rows + 1) for frames in (300, 325)]


@pytest.mark.parametrize("is_npu", [False, True])
def test_decoder_row_limit_is_initialized_with_graphs_disabled(monkeypatch, is_npu):
    from types import SimpleNamespace

    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeCode2WavConfig

    from vllm_omni.model_executor.models.qwen3_omni import qwen3_omni_code2wav
    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import Qwen3OmniMoeForConditionalGeneration

    monkeypatch.setattr(qwen3_omni_code2wav.current_omni_platform, "is_npu", lambda: is_npu)
    config = Qwen3OmniMoeCode2WavConfig(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=4,
        head_dim=8,
        decoder_dim=32,
        upsample_rates=[2, 2],
        upsampling_ratios=[2],
        codebook_size=16,
        num_quantizers=2,
    )
    vllm_config = SimpleNamespace(model_config=SimpleNamespace(hf_config=config, enforce_eager=True))
    decoder = qwen3_omni_code2wav.Qwen3OmniMoeCode2Wav(vllm_config=vllm_config)
    assert decoder._max_decode_rows == (8 if is_npu else None)
    model = object.__new__(Qwen3OmniMoeForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.vllm_config = vllm_config
    model.code2wav = decoder
    model._maybe_enable_code2wav_cudagraph()
    assert decoder._max_decode_rows == (8 if is_npu else None)
    assert not decoder._cudagraph_enabled
    assert decoder._cudagraph_wrapper is None


@pytest.mark.parametrize("graphs", [False, True])
@pytest.mark.parametrize("with_lengths", [False, True])
def test_non_streaming_split_preserves_audio_and_limits_eager_tail(graphs, with_lengths):
    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeCode2WavConfig

    from vllm_omni.model_executor.models.qwen3_omni import qwen3_omni_code2wav

    class BoundedDecoder(qwen3_omni_code2wav.Qwen3OmniMoeCode2Wav):
        def __init__(self):
            torch.nn.Module.__init__(self)
            self.config = Qwen3OmniMoeCode2WavConfig(num_quantizers=1)
            self.total_upsample = 4
            self._cudagraph_enabled = graphs
            self._cudagraph_wrapper = NPUGraphDecoderWrapper(self, 1) if graphs else None
            self._max_decode_rows = None
            self.calls = []

        def forward(self, codes, *, graph_safe_mask=False):
            self.calls.append(tuple(codes.shape))
            return codes[:, :1].float().repeat_interleave(4, dim=-1)[..., :-1]

    decoder = BoundedDecoder()
    codes = torch.arange(7 * 13).reshape(7, 1, 13)
    lengths = [13, 7, 11, 4, 13, 8, 12] if with_lengths else None
    expected = decoder.chunked_decode(codes, chunk_size=5, left_context_size=2, seq_token_counts=lengths)
    decoder.calls.clear()
    decoder._max_decode_rows = 3
    actual = decoder.chunked_decode(codes, chunk_size=5, left_context_size=2, seq_token_counts=lengths)
    assert len(actual) == len(expected) == 7
    assert {shape[0] for shape in decoder.calls} == {1, 3}
    assert {shape[-1] for shape in decoder.calls} == {5, 7}  # Includes uncaptured tail.
    for wave, reference in zip(actual, expected, strict=True):
        torch.testing.assert_close(wave, reference, rtol=0, atol=0)


def test_codec_captures_npu_graphs_before_enabling(monkeypatch):
    from unittest.mock import Mock

    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeCode2WavConfig

    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_code2wav import Qwen3OmniMoeCode2Wav
    from vllm_omni.platforms.npu.models import code2wav_graph

    decoder = object.__new__(Qwen3OmniMoeCode2Wav)
    torch.nn.Module.__init__(decoder)
    decoder.config = Qwen3OmniMoeCode2WavConfig()
    decoder._cudagraph_wrapper = None
    decoder._cudagraph_enabled = False
    wrapper = Mock()
    wrapper.return_value.warmup.side_effect = RuntimeError("capture failed")
    monkeypatch.setattr(code2wav_graph, "prepare_code2wav_graph_runtime", Mock())
    monkeypatch.setattr(code2wav_graph, "NPUGraphDecoderWrapper", wrapper)
    device = Mock(type="npu")

    with pytest.raises(RuntimeError, match="capture failed"):
        decoder.enable_cudagraph(device=device, npu_graph_shapes=[(1, 4)])
    assert not decoder._cudagraph_enabled
    assert decoder._cudagraph_wrapper is None

    wrapper.return_value.warmup.side_effect = None
    decoder.enable_cudagraph(device=device, npu_graph_shapes=[(1, 4), (2, 50)])
    wrapper.return_value.warmup.assert_called_with(device, [(1, 4), (2, 50)], padded_replay=False)
    assert decoder._cudagraph_enabled
    assert decoder._cudagraph_wrapper is wrapper.return_value


@pytest.mark.parametrize("length", [1, 7, 9, 19])
def test_graph_masks_match_transformers(length):
    from unittest.mock import Mock

    from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
    from transformers.models.qwen3_omni_moe.configuration_qwen3_omni_moe import Qwen3OmniMoeCode2WavConfig

    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_code2wav import Qwen3OmniMoeCode2Wav

    decoder = object.__new__(Qwen3OmniMoeCode2Wav)
    torch.nn.Module.__init__(decoder)
    decoder.config = Qwen3OmniMoeCode2WavConfig(sliding_window=8)
    decoder.config._attn_implementation = "eager"
    decoder.pre_transformer = Mock(has_sliding_layers=True)
    hidden = torch.empty(2, length, 16)
    actual = decoder._graph_attention_mask(hidden)
    args = dict(config=decoder.config, inputs_embeds=hidden, attention_mask=None, past_key_values=None)
    for name, create in [
        ("full_attention", create_causal_mask),
        ("sliding_attention", create_sliding_window_causal_mask),
    ]:
        expected = create(**args)
        torch.testing.assert_close(actual[name].expand_as(expected), expected, rtol=0, atol=0)


def test_replay_plan_pads_rows_and_frames_then_trims_owned_audio(monkeypatch):
    decoder = _ShortDecoder()
    wrapper, captured = _capturing_wrapper(monkeypatch, decoder)
    wrapper.warmup(torch.device("cpu"), [(2, 5), (4, 8)], padded_replay=True)
    assert captured == [(2, 1, 5), (4, 1, 8)]
    first = torch.arange(3).reshape(1, 1, 3)
    audio = wrapper.decode(first)
    for rows, frames in [(2, 4), (3, 7), (4, 8), (5, 3), (1, 9)]:
        codes = torch.arange(rows * frames).reshape(rows, 1, frames) + 1
        torch.testing.assert_close(wrapper.decode(codes), decoder(codes), rtol=0, atol=0)
    torch.testing.assert_close(audio, decoder(first), rtol=0, atol=0)
    assert wrapper.runner.stats == {"captures": 2, "failed": 0, "hits": 4}


def test_padded_replay_uses_ramp_and_scheduler_limits():
    from vllm_omni.platforms.npu.models.code2wav_graph import plan_code2wav_graph_shapes

    plan = plan_code2wav_graph_shapes(
        steady_window=50, start_windows=[1, 3, 7, 15, 31, 50], max_batch_size=64, padded_replay=True
    )
    assert sorted(plan) == [(n, t) for n in (1, 2, 4, 8, 16) for t in (1, 3, 7, 15, 31, 50)]
    custom = plan_code2wav_graph_shapes(
        steady_window=20, start_windows=[2, 6, 6], batch_sizes=[3, 3, 8], max_batch_size=4, padded_replay=True
    )
    assert sorted(custom) == [(n, t) for n in (1, 3) for t in (2, 6, 20)]


def test_padded_replay_prioritizes_steady_window_when_budget_is_tight():
    from vllm_omni.platforms.npu.models.code2wav_graph import plan_code2wav_graph_shapes

    plan = plan_code2wav_graph_shapes(
        steady_window=50, start_windows=[1, 3, 7, 15, 31], max_batch_size=64, max_graphs=3, padded_replay=True
    )
    assert len(set(plan)) == len(plan) == 3
    assert (1, 50) in plan


@pytest.mark.parametrize("stride", [2, 5, 8])
@torch.inference_mode()
def test_packed_upsampling_preserves_weights_and_trim(stride):
    from types import SimpleNamespace

    from vllm_omni.platforms.npu.layers.codec_upsample import TrimmedUpsampler

    conv = torch.nn.ConvTranspose1d(8, 4, 2 * stride, stride=stride)
    layer = TrimmedUpsampler(SimpleNamespace(conv=conv, left_pad=stride, right_pad=stride))
    for _ in range(2):
        conv.reset_parameters()
        layer.pack_weights()
        assert set(layer.state_dict()) == {"conv.weight", "conv.bias"}
        for length in [1, 2, 17]:
            x = torch.randn(3, 8, length)
            torch.testing.assert_close(layer(x), conv(x)[..., stride:-stride])


def test_streaming_groups_respect_replay_cost_and_coverage(monkeypatch):
    wrapper, _ = _capturing_wrapper(monkeypatch, _ShortDecoder())
    direct = [([0, 1], 50)]
    assert wrapper.plan_streaming_groups([1, 50], 50) == direct
    wrapper.warmup(torch.device("cpu"), [(1, 1), (1, 50), (2, 50), (16, 50)], padded_replay=True)
    assert wrapper.plan_streaming_groups([1, 50], 50) == direct
    assert wrapper.plan_streaming_groups([50, 1], 51) == [([0, 1], 51)]
    assert wrapper.plan_streaming_groups([51, 1], 51) == [([0, 1], 51)]
    assert wrapper.plan_streaming_groups([50] * 17, 50) == [([0], 50), (list(range(1, 17)), 50)]


def test_streaming_groups_restore_request_order_and_trim_context(monkeypatch):
    from types import SimpleNamespace

    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni_code2wav import Qwen3OmniMoeCode2Wav
    from vllm_omni.platforms.npu.models.code2wav_graph import plan_code2wav_graph_shapes

    decoder = _ShortDecoder()
    wrapper, captured = _capturing_wrapper(monkeypatch, decoder)
    plan = plan_code2wav_graph_shapes(steady_window=50, start_windows=[7], batch_sizes=[4], padded_replay=True)
    wrapper.warmup(torch.device("cpu"), plan, padded_replay=True)
    model = SimpleNamespace(
        config=SimpleNamespace(num_quantizers=1), total_upsample=4, _cudagraph_enabled=True, _cudagraph_wrapper=wrapper
    )
    lengths = [3, 50, 7, 1]
    left = [1, 25, 3, 0]
    codes = torch.arange(200).reshape(4, 1, 50)
    actual = Qwen3OmniMoeCode2Wav.chunked_decode_streaming(model, codes, left, lengths)
    assert wrapper.runner.stats["hits"] == 2
    assert len(captured) == 4
    for row, audio in enumerate(actual):
        expected = decoder(codes[row : row + 1, :, : lengths[row]])[0, :, max(0, left[row] * 4 - 1) :]
        torch.testing.assert_close(audio, expected, rtol=0, atol=0)


@pytest.mark.parametrize(("streaming", "enabled"), [(True, True), (True, False), (False, True)])
def test_padded_replay_is_opt_in_for_streaming_only(monkeypatch, streaming, enabled):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from vllm_omni.model_executor.models.qwen3_omni import qwen3_omni

    monkeypatch.setattr(qwen3_omni.current_omni_platform, "is_npu", lambda: True)
    extra = {
        "codec_chunk_frames": 12,
        "codec_left_context_frames": 8,
        "codec_chunk_ramp": [2, 4, 12],
        "codec_npu_padded_replay": enabled,
    }
    model = object.__new__(qwen3_omni.Qwen3OmniMoeForConditionalGeneration)
    model.code2wav = SimpleNamespace(enable_cudagraph=Mock(), _max_decode_rows=8)
    model.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(async_chunk=streaming, stage_connector_config={"extra": extra}),
        scheduler_config=SimpleNamespace(max_num_seqs=5),
    )
    model._maybe_enable_code2wav_cudagraph()
    args = model.code2wav.enable_cudagraph.call_args.kwargs
    assert args["npu_padded_replay"] is (streaming and enabled)
    shapes = args["npu_graph_shapes"]
    if streaming and enabled:
        assert sorted(shapes) == [(n, w) for n in (1, 2, 4) for w in (2, 6, 18, 20)]
    elif streaming:
        assert shapes == [(1, 2), (1, 6), (1, 18), *((n, 20) for n in range(1, 6))]
    else:
        assert shapes == [(n, w) for n in range(1, 6) for w in (300, 325)]
