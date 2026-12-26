# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.nn as nn

from tests.model_executor.models.qwen3_tts.test_qwen3_tts_incremental_decode import _make_small_decoder
from vllm_omni.data_entry_keys import to_dict
from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import PRECOMPUTED_TEXT_IDS_KEY
from vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code2wav import (
    Qwen3TTSCode2Wav,
)
from vllm_omni.model_executor.stage_input_processors.qwen3_tts import talker2code2wav_async_chunk
from vllm_omni.worker.omni_generation_model_runner import OmniGenerationModelRunner

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

_NUM_QUANTIZERS = 2
_TOTAL_UPSAMPLE = 4
_OUTPUT_SAMPLE_RATE = 24000


class _FakeDecoder(nn.Module):
    def __init__(self, total_upsample: int = _TOTAL_UPSAMPLE):
        super().__init__()
        self.total_upsample = total_upsample
        self.precompute_codebook_embeddings = Mock()
        self.decode_calls: list[dict[str, object]] = []
        self.batched_decode_calls: list[dict[str, object]] = []
        self.batched_decode_codes: list[torch.Tensor] = []
        self.decode_codes: list[torch.Tensor] = []
        self.cudagraph_calls: list[dict[str, int | torch.device]] = []

    def to(self, *args, **kwargs):
        return self

    def chunked_decode(
        self,
        codes: torch.Tensor,
        *,
        caches=None,
        chunk_size: int = 300,
        left_context_size: int = 25,
    ) -> torch.Tensor:
        self.decode_codes.append(codes.detach().cpu().clone())
        self.decode_calls.append(
            {
                "chunk_size": chunk_size,
                "left_context_size": left_context_size,
                "codes_shape": tuple(codes.shape),
            }
        )
        batch = codes.shape[0]
        frames = codes.shape[-1]
        wav_len = frames * self.total_upsample + 6
        wav = torch.arange(wav_len, dtype=torch.float32).view(1, 1, -1)
        offsets = torch.arange(batch, dtype=torch.float32).view(batch, 1, 1) * 1000
        return wav.expand(batch, 1, wav_len) + offsets

    def batched_chunked_decode(
        self,
        codes: torch.Tensor,
        lengths: list[int],
        *,
        caches=None,
        chunk_size: int = 300,
        left_context_size: int = 25,
        max_batch_size: int = 0,
    ) -> list[torch.Tensor]:
        self.batched_decode_codes.append(codes.detach().cpu().clone())
        self.batched_decode_calls.append(
            {
                "chunk_size": chunk_size,
                "left_context_size": left_context_size,
                "max_batch_size": max_batch_size,
                "codes_shape": tuple(codes.shape),
                "lengths": tuple(lengths),
                "caches": caches,
            }
        )
        if caches is not None:
            outputs = []
            for row, (length, cache) in enumerate(zip(lengths, caches, strict=True)):
                output = self.chunked_decode(
                    codes[row : row + 1, :, :length],
                    caches=cache,
                    chunk_size=chunk_size,
                    left_context_size=left_context_size,
                )
                outputs.append(output[0])
            return outputs

        batch = codes.shape[0]
        frames = codes.shape[-1]
        wav_len = frames * self.total_upsample + 6
        wav = torch.arange(wav_len, dtype=torch.float32).view(1, 1, -1)
        offsets = torch.arange(batch, dtype=torch.float32).view(batch, 1, 1) * 1000
        batched_outputs = wav.expand(batch, 1, wav_len) + offsets
        return [batched_outputs[row, :, : lengths[row] * self.total_upsample] for row in range(batch)]

    def enable_cudagraph(self, **kwargs):
        self.cudagraph_calls.append(kwargs)


def _fake_dec_config():
    return SimpleNamespace(
        num_quantizers=_NUM_QUANTIZERS,
        sliding_window=0,
    )


def _make_model(
    *,
    stage_connector_config=None,
    async_chunk: bool = False,
    device: torch.device | None = None,
) -> Qwen3TTSCode2Wav:
    dec_config = _fake_dec_config()
    tok_config = SimpleNamespace(
        decoder_config=dec_config,
        output_sample_rate=_OUTPUT_SAMPLE_RATE,
    )
    with (
        patch(
            "vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code2wav.Qwen3TTSTokenizerV2Config.from_pretrained",
            return_value=tok_config,
        ),
        patch(
            "vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code2wav.Qwen3TTSTokenizerV2Decoder._from_config",
            return_value=_FakeDecoder(),
        ),
    ):
        model = Qwen3TTSCode2Wav(
            vllm_config=SimpleNamespace(
                load_config=SimpleNamespace(),
                model_config=SimpleNamespace(
                    model="unused",
                    dtype=torch.bfloat16,
                    revision=None,
                    stage_connector_config=stage_connector_config,
                    async_chunk=async_chunk,
                ),
                device_config=SimpleNamespace(device=device or torch.device("cpu")),
            )
        )
    return model


def _load_weights_noop(model: Qwen3TTSCode2Wav) -> set[str]:
    class _FakeModelLoader:
        class Source:
            def __init__(self, **_: object):
                pass

        def __init__(self, _load_config: object):
            pass

        def _get_weights_iterator(self, _source: object):
            return iter(())

    class _FakeAutoWeightsLoader:
        def __init__(self, *_: object, **__: object):
            pass

        def load_weights(self, _weights: object, *, mapper: object | None = None) -> set[str]:
            # vLLM 0.29 dropped skip_prefixes from AutoWeightsLoader; the model
            # now passes the stage exclusions as a WeightsMapper instead.
            del mapper
            return {"decoder.fake_weight"}

    with (
        patch(
            "vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code2wav.DefaultModelLoader",
            _FakeModelLoader,
        ),
        patch(
            "vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code2wav.AutoWeightsLoader",
            _FakeAutoWeightsLoader,
        ),
    ):
        return model.load_weights(iter(()))


def test_forward_uses_decoder_audio_contract_on_exact_frame_boundaries():
    model = _make_model()

    out = model.forward(
        input_ids=torch.arange(12, dtype=torch.long),
        runtime_additional_information=[{"meta": {"left_context_size": 2}}],
    )

    audio = out.multimodal_outputs["model_outputs"][0]
    expected = torch.arange(8, 24, dtype=torch.float32)
    torch.testing.assert_close(audio, expected)


def test_forward_uses_decoder_audio_contract_without_context():
    model = _make_model()

    out = model.forward(
        input_ids=torch.arange(12, dtype=torch.long),
        runtime_additional_information=[{"meta": {"left_context_size": 0}}],
    )

    audio = out.multimodal_outputs["model_outputs"][0]
    expected = torch.arange(24, dtype=torch.float32)
    torch.testing.assert_close(audio, expected)


def test_streaming_backend_uses_scheduler_ids_and_releases_segment_state(mocker):
    model = _make_model(async_chunk=True)
    backend = mocker.Mock()
    backend.decode.return_value = [torch.ones(1, 4)]
    model._streaming_codec = backend
    out = model.forward(
        input_ids=torch.tensor([1, 2]),
        request_ids=["scheduler-id"],
        model_intermediate_buffer=[{"meta": {"request_id": "external-id", "is_segment_finished": True}}],
    )
    call = backend.decode.call_args.kwargs
    assert call["request_ids"] == ["scheduler-id"]
    assert call["terminal"] == [True]
    assert len(call["caches"]) == 1
    backend.release.assert_called_once_with(["scheduler-id"])
    assert model._decoder_state_cache == {}
    torch.testing.assert_close(out.multimodal_outputs["model_outputs"][0], torch.ones(4))


def test_empty_terminal_chunk_and_abort_release_streaming_slots(mocker):
    model = _make_model(async_chunk=True)
    backend = mocker.Mock()
    model._streaming_codec = backend
    model._decoder_state_cache["scheduler-id"] = {}
    out = model.forward(
        input_ids=torch.tensor([0]),
        request_ids=["scheduler-id"],
        model_intermediate_buffer=[{"meta": {"request_id": "external-id", "finished": True}}],
    )
    assert out.multimodal_outputs["model_outputs"][0].numel() == 0
    backend.decode.assert_not_called()
    backend.release.assert_called_once_with(["scheduler-id"])
    model.on_requests_finished({"aborted-id"})
    assert backend.release.call_args.args == ({"aborted-id"},)


def test_forward_reads_current_model_intermediate_buffer_for_full_payload():
    """Full-payload sync mode must decode connector codec ids, not placeholders."""
    model = _make_model()
    placeholder_ids = torch.zeros(12, dtype=torch.long)
    payload_codes = torch.arange(12, dtype=torch.long) + 17

    model.forward(
        input_ids=placeholder_ids,
        runtime_additional_information=[],
        model_intermediate_buffer=[
            {
                "codes": {"audio": payload_codes},
                "meta": {"left_context_size": 0},
            }
        ],
    )

    torch.testing.assert_close(model.decoder.batched_decode_codes[-1], payload_codes.reshape(1, _NUM_QUANTIZERS, 6))


@pytest.mark.parametrize("skipped_length", [0, 1], ids=["empty", "malformed"])
def test_stateless_batch_uses_original_request_index_for_left_context(skipped_length):
    model = _make_model()

    skipped_request = torch.zeros(skipped_length, dtype=torch.long)
    valid_request = torch.tensor([9, 8, 1, 2, 9, 8, 3, 4], dtype=torch.long)
    out = model.forward(
        input_ids=torch.cat([skipped_request, valid_request]),
        seq_token_counts=[skipped_length, valid_request.numel()],
        runtime_additional_information=[
            {
                "codes": {"audio": torch.zeros(skipped_length, dtype=torch.float32)},
                "meta": {"left_context_size": 0},
            },
            {
                "codes": {"audio": torch.zeros(8, dtype=torch.float32)},
                "meta": {"left_context_size": 2},
            },
        ],
    )
    wav_output = out.multimodal_outputs["model_outputs"]
    torch.testing.assert_close(wav_output[0], torch.empty(0))
    torch.testing.assert_close(wav_output[1], torch.arange(8, 16, dtype=torch.float32))


def test_stateless_forward_trims_reference_prefix_from_decoder_output():
    model = _make_model()

    def _incremental_decode(codes, lengths, *, caches, **_kwargs):
        return torch.arange(16, dtype=torch.float32).view(1, 1, -1)

    model.decoder.batched_chunked_decode = _incremental_decode
    out = model.forward(
        input_ids=torch.arange(8, dtype=torch.long),
        runtime_additional_information=[
            {
                "meta": {
                    "left_context_size": 2,
                    "ref_context_size": 2,
                    "ref_context_request_id": "rid",
                    "ref_context_included": True,
                }
            }
        ],
    )

    audio = out.multimodal_outputs["model_outputs"][0]
    torch.testing.assert_close(audio, torch.arange(8, 16, dtype=torch.float32))


def test_request_aware_forward_passes_only_delta_frames_to_decoder():
    model = _make_model(async_chunk=True)

    model.forward(
        input_ids=torch.arange(6, dtype=torch.long),
        runtime_additional_information=[{"meta": {"request_id": "rid", "left_context_size": 0}}],
    )
    model.forward(
        input_ids=torch.arange(4, dtype=torch.long),
        runtime_additional_information=[{"meta": {"request_id": "rid", "left_context_size": 0}}],
    )

    assert [tuple(codes.shape) for codes in model.decoder.decode_codes[-2:]] == [
        (1, _NUM_QUANTIZERS, 3),
        (1, _NUM_QUANTIZERS, 2),
    ]


def test_forward_reports_the_codec_frames_past_the_left_context():
    model = _make_model()

    out = model.forward(
        input_ids=torch.arange(12, dtype=torch.long),
        runtime_additional_information=[{"meta": {"left_context_size": 2}}],
    )

    # Codebook-major ids [[0..5], [6..11]]: the four frames after the two context
    # frames, one row of codebooks per frame.
    frames = out.multimodal_outputs["codec_frames"][0]
    torch.testing.assert_close(frames, torch.tensor([[2, 8], [3, 9], [4, 10], [5, 11]]))


def test_request_aware_forward_reports_each_delta_frame():
    model = _make_model(async_chunk=True)
    info = [{"meta": {"request_id": "rid", "left_context_size": 0}}]

    first = model.forward(input_ids=torch.arange(6, dtype=torch.long), runtime_additional_information=info)
    second = model.forward(input_ids=torch.arange(4, dtype=torch.long), runtime_additional_information=info)

    torch.testing.assert_close(first.multimodal_outputs["codec_frames"][0], torch.tensor([[0, 3], [1, 4], [2, 5]]))
    torch.testing.assert_close(second.multimodal_outputs["codec_frames"][0], torch.tensor([[0, 2], [1, 3]]))


def test_four_frame_first_chunk_uses_configured_initial_size_without_ramp():
    model = _make_model(
        async_chunk=True,
        stage_connector_config={
            "extra": {
                "codec_chunk_frames": 25,
                "initial_codec_chunk_frames": 4,
            }
        },
    )
    _load_weights_noop(model)

    model.forward(
        input_ids=torch.arange(8, dtype=torch.long),
        runtime_additional_information=[{"meta": {"request_id": "four-frame-request", "left_context_size": 0}}],
    )

    assert model.decoder._initial_codec_chunk_frames == 4
    assert model.decoder._incremental_chunk_ramp == []
    assert tuple(model.decoder.decode_codes[-1].shape) == (1, _NUM_QUANTIZERS, 4)


def test_connector_codec_chunking_does_not_override_decode_chunking():
    model = _make_model(
        async_chunk=True,
        stage_connector_config={
            "extra": {
                "codec_chunk_frames": 25,
                "codec_left_context_frames": 72,
            }
        },
    )

    loaded = _load_weights_noop(model)

    assert loaded == {"decoder.fake_weight"}
    assert model._decode_chunk_frames == 300
    assert model._decode_left_context_frames == 25

    model.forward(
        input_ids=torch.arange(12, dtype=torch.long),
        runtime_additional_information=[{"meta": {"request_id": "rid", "left_context_size": 0}}],
    )

    assert model.decoder.decode_calls[-1] == {
        "chunk_size": 300,
        "left_context_size": 25,
        "codes_shape": (1, _NUM_QUANTIZERS, 6),
    }


def test_decode_chunking_can_be_overridden_separately():
    model = _make_model(
        async_chunk=True,
        stage_connector_config={
            "extra": {
                "codec_chunk_frames": 25,
                "codec_left_context_frames": 72,
                "decode_chunk_frames": 400,
                "decode_left_context_frames": 17,
            }
        },
    )

    _load_weights_noop(model)

    assert model._decode_chunk_frames == 400
    assert model._decode_left_context_frames == 17


def test_malformed_codec_length_warning_is_rate_limited():
    model = _make_model()

    with patch("vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code2wav.logger.warning") as warning:
        out1 = model.forward(input_ids=torch.arange(1, dtype=torch.long))
        out2 = model.forward(input_ids=torch.arange(1, dtype=torch.long))

    assert warning.call_count == 1
    assert "not divisible by num_quantizers" in warning.call_args[0][0]
    assert "suppressing repeats" in warning.call_args[0][0]
    assert out1.multimodal_outputs["model_outputs"][0].numel() == 0
    assert out2.multimodal_outputs["model_outputs"][0].numel() == 0


def test_forward_emits_zero_samples_for_empty_codec_payload():
    """Consumer side of #4463.

    The empty-but-finished payload that ``talker2code2wav_full_payload`` now
    returns on a degenerate take carries a zero-length ``codes.audio``. Code2Wav
    must turn that into a 0-sample output (finishing the request) so the Stage-1
    wait gate releases, rather than stalling the pipeline to the connector
    timeout.
    """
    model = _make_model()

    out = model.forward(input_ids=torch.zeros(0, dtype=torch.long))

    assert out.multimodal_outputs["model_outputs"][0].numel() == 0


def test_forward_emits_one_empty_output_per_request_for_empty_batch():
    """Several silent finishes in one Stage3 step must not collapse to one output."""
    model = _make_model()

    out = model.forward(
        input_ids=torch.zeros(0, dtype=torch.long),
        request_ids=["req-0", "req-1", "req-2", "req-3"],
        seq_token_counts=[0, 0, 0, 0],
    )

    assert len(out.multimodal_outputs["model_outputs"]) == 4
    assert len(out.multimodal_outputs["sr"]) == 4
    assert all(audio.numel() == 0 for audio in out.multimodal_outputs["model_outputs"])
    payloads = OmniGenerationModelRunner._build_pooler_output(out, num_reqs=4)
    assert [payload["model_outputs"].numel() for payload in payloads] == [0, 0, 0, 0]


@pytest.mark.parametrize("buffer_key", ["runtime_additional_information", "model_intermediate_buffer"])
def test_forward_counts_empty_batch_from_runtime_info_without_runner_ids(buffer_key):
    model = _make_model()

    out = model.forward(
        input_ids=None,
        **{buffer_key: [{"meta": {"finished": torch.tensor(True)}} for _ in range(3)]},
    )

    assert len(out.multimodal_outputs["model_outputs"]) == 3
    assert len(out.multimodal_outputs["sr"]) == 3


def test_dummy_runtime_information_provides_finished_request_state():
    model = _make_model(async_chunk=True)

    runtime_info = model.get_dummy_runtime_additional_information(2)

    assert len(runtime_info) == 2
    assert [info["meta"]["request_id"] for info in runtime_info] == [
        "__qwen3_tts_dummy_run__0",
        "__qwen3_tts_dummy_run__1",
    ]
    assert all(info["meta"]["finished"] for info in runtime_info)


def test_dummy_request_state_is_marked_for_graph_stats_suppression():
    model = _make_model(async_chunk=True)
    runtime_info = model.get_dummy_runtime_additional_information(1)

    model.forward(
        input_ids=torch.arange(4, dtype=torch.long),
        runtime_additional_information=runtime_info,
    )

    cache = model.decoder.batched_decode_calls[0]["caches"][0]
    assert cache["_is_dummy_run"] is True
    assert model._decoder_state_cache == {}


def test_decoder_state_cache_capacity_warns_without_evicting_or_failing():
    model = _make_model(async_chunk=True)
    assert model._decoder_state_cache_warn_entries == 512
    model._decoder_state_cache.update({f"active-{index}": {"prefix_frames": 0} for index in range(512)})

    with patch("vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code2wav.logger.warning_once") as warning:
        model.forward(
            input_ids=torch.arange(4, dtype=torch.long),
            runtime_additional_information=[{"meta": {"request_id": "new-request"}}],
        )

    warning.assert_called_once()
    assert len(model._decoder_state_cache) == 513
    assert "new-request" in model._decoder_state_cache


def test_decoder_state_cache_uses_scheduler_request_id_for_finished_cleanup():
    model = _make_model(async_chunk=True)

    model.forward(
        input_ids=torch.arange(4, dtype=torch.long),
        request_ids=["internal-request-id"],
        runtime_additional_information=[{"meta": {"request_id": "external-request-id"}}],
    )

    assert "internal-request-id" in model._decoder_state_cache
    assert "external-request-id" not in model._decoder_state_cache

    model.on_requests_finished(["internal-request-id"])

    assert model._decoder_state_cache == {}


def test_forward_batches_equal_length_requests_in_one_decoder_call():
    model = _make_model()

    out = model.forward(
        input_ids=torch.arange(12, dtype=torch.long),
        seq_token_counts=[6, 6],
        runtime_additional_information=[
            {"meta": {"left_context_size": 0}},
            {"meta": {"left_context_size": 1}},
        ],
    )

    assert model.decoder.decode_calls == []
    assert model.decoder.batched_decode_calls == [
        {
            "chunk_size": 300,
            "left_context_size": 25,
            "max_batch_size": 0,
            "codes_shape": (2, _NUM_QUANTIZERS, 3),
            "lengths": (3, 3),
            "caches": None,
        }
    ]
    audios = out.multimodal_outputs["model_outputs"]
    torch.testing.assert_close(audios[0], torch.arange(12, dtype=torch.float32))
    torch.testing.assert_close(audios[1], torch.arange(1004, 1012, dtype=torch.float32))


def test_forward_batches_request_aware_decoder_states():
    model = _make_model(async_chunk=True)
    calls = []

    def _batched_chunked_decode(codes, lengths, caches, **kwargs):
        calls.append((codes, lengths, caches))
        return [torch.arange(16, dtype=torch.float32).view(1, -1) + row * 100 for row in range(2)]

    model.decoder.batched_chunked_decode = _batched_chunked_decode
    per_request = torch.tensor([9, 8, 1, 2, 9, 8, 3, 4], dtype=torch.long)
    out = model.forward(
        input_ids=torch.cat([per_request, per_request]),
        seq_token_counts=[8, 8],
        runtime_additional_information=[
            {
                "meta": {
                    "left_context_size": 2,
                    "ref_context_size": 2,
                    "ref_context_request_id": request_id,
                    "request_id": request_id,
                    "ref_context_included": True,
                }
            }
            for request_id in ("a", "b")
        ],
    )

    assert len(calls) == 1
    assert tuple(calls[0][0].shape) == (2, 2, 4)
    assert calls[0][1] == [4, 4]
    assert [cache["prefix_frames"] for cache in calls[0][2]] == [2, 2]
    audios = out.multimodal_outputs["model_outputs"]
    torch.testing.assert_close(audios[0], torch.arange(16, dtype=torch.float32))
    torch.testing.assert_close(audios[1], torch.arange(100, 116, dtype=torch.float32))


def test_forward_allows_followup_delta_without_reference_prefix():
    model = _make_model(async_chunk=True)
    first_codes = torch.tensor([9, 8, 1, 2, 9, 8, 3, 4], dtype=torch.long)
    model.forward(
        input_ids=first_codes,
        runtime_additional_information=[
            {
                "meta": {
                    "request_id": "rid",
                    "ref_context_request_id": "rid",
                    "ref_context_size": 2,
                    "ref_context_included": True,
                }
            }
        ],
    )

    model.forward(
        input_ids=torch.tensor([5, 6, 7, 15, 16, 17], dtype=torch.long),
        runtime_additional_information=[
            {
                "meta": {
                    "request_id": "rid",
                    "ref_context_request_id": "rid",
                    "ref_context_size": 2,
                    "ref_context_included": False,
                }
            }
        ],
    )

    assert [tuple(codes.shape) for codes in model.decoder.decode_codes[-2:]] == [
        (1, _NUM_QUANTIZERS, 4),
        (1, _NUM_QUANTIZERS, 3),
    ]


def test_forward_passes_variable_length_padded_batch_to_decoder():
    model = _make_model()

    out = model.forward(
        input_ids=torch.arange(12, dtype=torch.long),
        seq_token_counts=[4, 8],
        runtime_additional_information=[
            {"meta": {"left_context_size": 0}},
            {"meta": {"left_context_size": 2}},
        ],
    )

    assert model.decoder.decode_calls == []
    assert model.decoder.batched_decode_calls == [
        {
            "chunk_size": 300,
            "left_context_size": 25,
            "max_batch_size": 0,
            "codes_shape": (2, _NUM_QUANTIZERS, 4),
            "lengths": (2, 4),
            "caches": None,
        }
    ]
    audios = out.multimodal_outputs["model_outputs"]
    torch.testing.assert_close(audios[0], torch.arange(8, dtype=torch.float32))
    torch.testing.assert_close(audios[1], torch.arange(1008, 1016, dtype=torch.float32))


def test_decoder_graphs_are_captured_by_the_warmup_hook_not_load_weights():
    model = _make_model(async_chunk=True, device=torch.device("cuda"))

    _load_weights_noop(model)
    assert model.decoder.cudagraph_calls == []

    model.capture_auxiliary_graphs()
    model.capture_auxiliary_graphs()
    assert len(model.decoder.cudagraph_calls) == 1


def test_weight_reload_after_warmup_recaptures_decoder_graphs_at_once():
    model = _make_model(async_chunk=True, device=torch.device("cuda"))
    _load_weights_noop(model)
    model.capture_auxiliary_graphs()

    _load_weights_noop(model)

    assert len(model.decoder.cudagraph_calls) == 2


@pytest.mark.parametrize(
    ("rocm", "eager", "async_chunk", "expected"),
    [(True, True, True, 1), (False, True, True, 0), (True, False, True, 0), (True, True, False, 0)],
)
def test_rocm_eager_decoder_initialization_is_deferred_and_idempotent(rocm, eager, async_chunk, expected):
    model = _make_model(async_chunk=async_chunk, device=torch.device("cuda"))
    model.vllm_config.model_config.enforce_eager = eager
    with (
        patch("vllm_omni.platforms.current_omni_platform.is_rocm", return_value=rocm),
        patch.object(model, "_warmup_eager_decoder") as warmup,
    ):
        _load_weights_noop(model)
        warmup.assert_not_called()
        model.capture_auxiliary_graphs()
        model.capture_auxiliary_graphs()
        assert warmup.call_count == expected
        # Reloading weights must initialize the new decoder again.
        _load_weights_noop(model)
        assert warmup.call_count == expected * 2


@pytest.mark.parametrize("ramp", [[], [1, 4, 8, 16, 25]])
def test_eager_warmup_covers_partial_batches_without_retaining_request_state(ramp):
    model = _make_model(async_chunk=True)
    model.vllm_config.scheduler_config = SimpleNamespace(max_num_seqs=8)
    model._decode_batch_max_size = 4
    model._decoder_sliding_window = 72
    model.decoder._initial_codec_chunk_frames = 1
    model.decoder._incremental_chunk_frames = 25
    model.decoder._incremental_chunk_ramp = ramp
    model.decoder.capture_first_audio_state_only = True
    sentinel = {"existing-request": {"prefix_frames": 12}}
    model._decoder_state_cache = sentinel.copy()
    random_state = torch.random.get_rng_state().clone()
    with patch("torch.accelerator.synchronize") as synchronize:
        model._warmup_eager_decoder(torch.device("cpu"))
        synchronize.assert_called_once_with(torch.device("cpu"))
    calls = model.decoder.batched_decode_calls
    assert {call["codes_shape"][0] for call in calls} == {1, 2, 3, 4}
    assert {call["caches"][0]["prefix_frames"] for call in calls} == {0, 72}
    assert {call["caches"][0]["skip_first_audio"] for call in calls} == {False, True}
    assert all(call["codes_shape"][0] == len(call["caches"]) for call in calls)
    # Each simulated request owns its cache, including rows in the same batch.
    for call in calls:
        caches = call["caches"]
        assert len({id(cache) for cache in caches}) == len(caches)
    assert model._decoder_state_cache == sentinel
    torch.testing.assert_close(torch.random.get_rng_state(), random_state, rtol=0, atol=0)


def test_eager_warmup_preserves_uncapped_batching_startup():
    model = _make_model(async_chunk=True)
    assert model._decode_batch_max_size == 0
    with patch("torch.accelerator.synchronize") as synchronize:
        model._warmup_eager_decoder(torch.device("cpu"))
        synchronize.assert_not_called()
    assert model.decoder.batched_decode_calls == []


def test_streaming_codec_is_built_by_the_warmup_hook(monkeypatch):
    from vllm_omni.model_executor.models.qwen3_tts import streaming_code2wav
    from vllm_omni.platforms import current_omni_platform

    built = []
    monkeypatch.setattr(streaming_code2wav, "StreamingCode2Wav", lambda decoder, **kwargs: built.append(kwargs))
    monkeypatch.setattr(current_omni_platform, "is_cuda", lambda: True)
    model = _make_model(
        async_chunk=True,
        device=torch.device("cuda"),
        stage_connector_config={"extra": {"decode_streaming": True}},
    )
    model.vllm_config.scheduler_config = SimpleNamespace(max_num_seqs=4)

    _load_weights_noop(model)
    assert built == []
    model.decoder.precompute_codebook_embeddings.assert_not_called()

    model.capture_auxiliary_graphs()
    model.capture_auxiliary_graphs()
    assert len(built) == 1
    assert built[0]["num_slots"] == 4
    assert model.decoder.cudagraph_calls == []  # the streaming codec captures its own graphs


def test_decode_chunking_override_is_passed_to_cudagraph():
    model = _make_model(
        async_chunk=True,
        device=torch.device("cuda"),
        stage_connector_config={
            "extra": {
                "codec_chunk_frames": 25,
                "codec_left_context_frames": 72,
                "decode_chunk_frames": 400,
                "decode_left_context_frames": 17,
            }
        },
    )

    _load_weights_noop(model)
    model.capture_auxiliary_graphs()

    assert model.decoder.cudagraph_calls[-1] == {
        "capture_modes": ("icl", "xvec"),
        "capture_batch_sizes": None,
        "stateless_capture_sizes": None,
        "device": torch.device("cuda"),
        "codec_chunk_frames": 25,
        "codec_left_context_frames": 72,
        "initial_codec_chunk_frames": 1,
        "codec_chunk_ramp": None,
        "async_chunk": True,
        "decode_chunk_size": 400,
        "decode_left_context": 17,
    }


def test_cudagraph_batch_config_is_preserved():
    model = _make_model(
        async_chunk=True,
        device=torch.device("cuda"),
        stage_connector_config={
            "extra": {
                "decode_cudagraph_batch_sizes": [1, 2, 4, 8],
            }
        },
    )

    _load_weights_noop(model)
    model.capture_auxiliary_graphs()

    call = model.decoder.cudagraph_calls[-1]
    assert call["capture_batch_sizes"] == [1, 2, 4, 8]


def test_cudagraph_captures_only_modes_used_by_the_model():
    model = _make_model(async_chunk=True, device=torch.device("cuda"))
    model.decoder_cudagraph_modes = ("xvec",)
    _load_weights_noop(model)
    model.capture_auxiliary_graphs()
    assert model.decoder.cudagraph_calls[-1]["capture_modes"] == ("xvec",)


def test_stateless_cudagraph_capture_sizes_are_passed_from_config():
    model = _make_model(
        async_chunk=False,
        device=torch.device("cuda"),
        stage_connector_config={
            "extra": {
                "decode_cudagraph_capture_sizes": [97, 400],
            }
        },
    )

    _load_weights_noop(model)
    model.capture_auxiliary_graphs()

    assert model.decoder.cudagraph_calls[-1]["stateless_capture_sizes"] == [97, 400]


def test_async_cudagraph_ignores_stateless_capture_sizes():
    model = _make_model(
        async_chunk=True,
        device=torch.device("cuda"),
        stage_connector_config={
            "extra": {
                "decode_cudagraph_capture_sizes": [97, 400],
            }
        },
    )

    _load_weights_noop(model)
    model.capture_auxiliary_graphs()

    assert model.decoder.cudagraph_calls[-1]["stateless_capture_sizes"] is None


def test_decode_tf32_can_be_configured():
    old_matmul_tf32 = torch.backends.cuda.matmul.allow_tf32
    old_cudnn_tf32 = torch.backends.cudnn.allow_tf32
    old_matmul_precision = torch.get_float32_matmul_precision()
    try:
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.set_float32_matmul_precision("highest")
        model = _make_model(
            async_chunk=True,
            device=torch.device("cuda"),
            stage_connector_config={
                "extra": {
                    "decode_enable_tf32": "true",
                }
            },
        )

        _load_weights_noop(model)

        assert torch.backends.cuda.matmul.allow_tf32 is True
        assert torch.backends.cudnn.allow_tf32 is True
        assert torch.get_float32_matmul_precision() == "high"
    finally:
        torch.backends.cuda.matmul.allow_tf32 = old_matmul_tf32
        torch.backends.cudnn.allow_tf32 = old_cudnn_tf32
        torch.set_float32_matmul_precision(old_matmul_precision)


def test_decode_batch_max_size_can_be_configured():
    model = _make_model(
        async_chunk=True,
        stage_connector_config={
            "extra": {
                "decode_batch_max_size": 10,
            }
        },
    )

    _load_weights_noop(model)

    assert model._decode_batch_max_size == 10


def test_invalid_decode_batch_max_size_is_rejected():
    model = _make_model(
        async_chunk=True,
        stage_connector_config={
            "extra": {
                "decode_batch_max_size": -1,
            }
        },
    )

    with pytest.raises(ValueError, match="decode_batch_max_size"):
        _load_weights_noop(model)


def test_invalid_decode_chunking_is_rejected():
    model = _make_model(
        async_chunk=True,
        stage_connector_config={
            "extra": {
                "decode_chunk_frames": 0,
            }
        },
    )

    with pytest.raises(ValueError, match="decode_chunk_frames=0"):
        _load_weights_noop(model)


def _rho_meta(*, request_id: str = "rid", **meta: object) -> list[dict[str, object]]:
    """Build a single-request runtime meta dict for rho-stat tests."""
    payload = {"request_id": request_id, "left_context_size": 0}
    payload.update(meta)
    return [{"meta": payload}]


def _mock_logged_messages(mock_logger: Mock) -> list[str]:
    """Re-apply %-style formatting to the messages a patched logger recorded."""
    messages: list[str] = []
    for call in mock_logger.info.call_args_list:
        args = call.args
        if not args:
            messages.append("")
        elif len(args) == 1:
            messages.append(str(args[0]))
        else:
            messages.append(str(args[0]) % args[1:])
    return messages


def test_rho_stats_accumulate_across_forwards_and_reset_on_segment_finish():
    model = _make_model(async_chunk=True)

    model.forward(
        input_ids=torch.arange(8, dtype=torch.long),  # 4 codec frames
        runtime_additional_information=_rho_meta(request_text_tokens=8),
    )
    model.forward(
        input_ids=torch.arange(12, dtype=torch.long),  # 6 codec frames
        runtime_additional_information=_rho_meta(),
    )
    assert model._rho_stats._stats["rid"] == {
        "seg_frames": 10,
        "seg_forwards": 2,
        "seg_text_tokens": 8,
        "text_tokens_base": 0,
    }

    # Segment boundary: the final chunk (2 frames) is accumulated first, so the
    # logged ratio is 12 frames / 8 text tokens = 1.5, then counters reset. The
    # running base survives and now holds the 8 text tokens this segment covered.
    with patch("vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code2wav.logger") as mock_logger:
        model.forward(
            input_ids=torch.arange(4, dtype=torch.long),  # 2 codec frames
            runtime_additional_information=_rho_meta(is_segment_finished=torch.tensor(True, dtype=torch.bool)),
        )
    assert model._rho_stats._stats["rid"] == {
        "seg_frames": 0,
        "seg_forwards": 0,
        "seg_text_tokens": 0,
        "text_tokens_base": 8,
    }
    logged = _mock_logged_messages(mock_logger)
    assert any("segment rho" in text and "rho=1.500" in text for text in logged)


def test_rho_stats_disabled_without_async_chunk():
    model = _make_model(async_chunk=False)

    model.forward(
        input_ids=torch.arange(8, dtype=torch.long),
        runtime_additional_information=_rho_meta(request_text_tokens=8),
    )
    assert model._rho_stats._stats == {}


def test_rho_stats_excludes_ref_context_frames():
    model = _make_model(async_chunk=True)

    model.forward(
        input_ids=torch.arange(8, dtype=torch.long),  # 4 frames, 2 of them ref context
        runtime_additional_information=_rho_meta(
            ref_context_size=2,
            ref_context_included=True,
            request_text_tokens=6,
        ),
    )
    assert model._rho_stats._stats["rid"] == {
        "seg_frames": 2,
        "seg_forwards": 1,
        "seg_text_tokens": 6,
        "text_tokens_base": 0,
    }


def test_rho_stats_flushes_partial_segment_on_early_return_finish():
    model = _make_model(async_chunk=True)

    model.forward(
        input_ids=torch.arange(8, dtype=torch.long),  # 4 codec frames
        runtime_additional_information=_rho_meta(request_text_tokens=10),
    )

    # Malformed final payload (length not divisible by num_quantizers) with
    # finished=True: no valid codes, so forward() returns via the early
    # boundary-cleanup path and must still flush the partial segment.
    with patch("vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code2wav.logger") as mock_logger:
        model.forward(
            input_ids=torch.arange(3, dtype=torch.long),
            runtime_additional_information=_rho_meta(finished=torch.tensor(True, dtype=torch.bool)),
        )
    # 4 frames / 10 text tokens = 0.4, then the entry is dropped.
    assert "rid" not in model._rho_stats._stats
    logged = _mock_logged_messages(mock_logger)
    assert any("segment rho" in text and "rho=0.400" in text for text in logged)


def test_rho_stats_flush_on_empty_finished_input():
    """The talker adapter ends a request with an empty-finished payload.

    input_ids is empty, so forward() returns before the boundary-cleanup
    loop; the empty-input path must still honor the finish flag and flush the
    trailing segment.
    """
    model = _make_model(async_chunk=True)

    model.forward(
        input_ids=torch.arange(8, dtype=torch.long),  # 4 codec frames
        runtime_additional_information=_rho_meta(request_text_tokens=8),
    )
    assert model._rho_stats._stats["rid"] == {
        "seg_frames": 4,
        "seg_forwards": 1,
        "seg_text_tokens": 8,
        "text_tokens_base": 0,
    }

    with patch("vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code2wav.logger") as mock_logger:
        model.forward(
            input_ids=torch.tensor([], dtype=torch.long),  # empty-finished sentinel
            runtime_additional_information=_rho_meta(finished=torch.tensor(True, dtype=torch.bool)),
        )
    # 4 frames / 8 text tokens = 0.5, then the entry is dropped.
    assert "rid" not in model._rho_stats._stats
    logged = _mock_logged_messages(mock_logger)
    assert any("segment rho" in text and "rho=0.500" in text for text in logged)


def test_rho_stats_empty_payload_flush_uses_the_canonical_request_id():
    """Frame observations key on the scheduler-side ID, not the external one.

    The payload meta carries the external request ID, which may differ from the
    scheduler-side ID that keys ``observe_chunk``.  Keying the empty-payload
    flush on the payload ID would leave the observed segment unflushed and
    merge two segments into one ratio.
    """
    model = _make_model(async_chunk=True)

    model.forward(
        input_ids=torch.arange(8, dtype=torch.long),  # 4 codec frames
        runtime_additional_information=_rho_meta(request_id="external-rid", request_text_tokens=8),
        request_ids=["internal-rid"],
    )
    assert "internal-rid" in model._rho_stats._stats

    with patch("vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code2wav.logger") as mock_logger:
        model.forward(
            input_ids=torch.tensor([], dtype=torch.long),  # empty-finished sentinel
            runtime_additional_information=_rho_meta(
                request_id="external-rid", finished=torch.tensor(True, dtype=torch.bool)
            ),
            request_ids=["internal-rid"],
        )
    assert "internal-rid" not in model._rho_stats._stats
    logged = _mock_logged_messages(mock_logger)
    assert any("segment rho" in text and "rho=0.500" in text for text in logged)


def test_rho_stats_flush_on_requests_finished():
    """The trailing segment is logged when the runner reports the request finished.

    The final empty-finished payload may never reach this stage, so
    on_requests_finished must flush it.
    """
    model = _make_model(async_chunk=True)

    model.forward(
        input_ids=torch.arange(8, dtype=torch.long),  # 4 codec frames
        runtime_additional_information=_rho_meta(request_text_tokens=4),
    )
    assert "rid" in model._rho_stats._stats

    with patch("vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code2wav.logger") as mock_logger:
        model.on_requests_finished(["rid"])
    # 4 frames / 4 text tokens = 1.0, then the entry is dropped.
    assert "rid" not in model._rho_stats._stats
    logged = _mock_logged_messages(mock_logger)
    assert any("segment rho" in text and "rho=1.000" in text for text in logged)


def test_rho_stats_log_one_segment_count_per_boundary_not_the_request_total():
    """Two segment boundaries on one request ID: each n_k is the segment's own.

    A resumable request keeps one request ID while it is fed segment after
    segment, and the payloads carry the *running* text-token count of the
    request.  Segment 1 covers 10 text tokens and segment 2 adds 6 more, so
    segment 2's payloads report 16.  Pairing that 16 with segment 2's frames
    (the regression this pins) would log rho = 8/16 = 0.500 instead of 8/6.
    """
    model = _make_model(async_chunk=True)
    segment_finished = torch.tensor(True, dtype=torch.bool)
    request_finished = torch.tensor(True, dtype=torch.bool)

    # Segment 1: two chunks of 4 frames, running count 10 throughout.
    model.forward(
        input_ids=torch.arange(8, dtype=torch.long),  # 4 codec frames
        runtime_additional_information=_rho_meta(request_text_tokens=10),
    )
    with patch("vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code2wav.logger") as mock_logger:
        model.forward(
            input_ids=torch.arange(8, dtype=torch.long),  # 4 codec frames
            runtime_additional_information=_rho_meta(
                request_text_tokens=10,
                is_segment_finished=segment_finished,
            ),
        )
    logged = _mock_logged_messages(mock_logger)
    # 8 frames / the 10 text tokens of segment 1 = 0.8.
    assert any("segment rho" in text and "text_tokens=10" in text and "rho=0.800" in text for text in logged), logged

    # Segment 2: the running count now covers both segments (16 text tokens).
    model.forward(
        input_ids=torch.arange(8, dtype=torch.long),  # 4 codec frames
        runtime_additional_information=_rho_meta(request_text_tokens=16),
    )
    with patch("vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code2wav.logger") as mock_logger:
        model.forward(
            input_ids=torch.tensor([], dtype=torch.long),  # empty-finished sentinel
            runtime_additional_information=_rho_meta(
                request_text_tokens=16,
                finished=request_finished,
            ),
        )
    assert "rid" not in model._rho_stats._stats
    logged = _mock_logged_messages(mock_logger)
    # 4 frames / the 6 text tokens segment 2 added = 0.667, and never 16.
    assert any("segment rho" in text and "text_tokens=6" in text and "rho=0.667" in text for text in logged), logged
    assert not any("text_tokens=16" in text for text in logged), logged


def test_rho_stats_report_unknown_count_without_request_text_tokens():
    """Payloads carrying no running count leave n_k unknown, and log n/a."""
    model = _make_model(async_chunk=True)

    with patch("vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code2wav.logger") as mock_logger:
        model.forward(
            input_ids=torch.arange(8, dtype=torch.long),  # 4 codec frames
            runtime_additional_information=_rho_meta(is_segment_finished=torch.tensor(True, dtype=torch.bool)),
        )
    assert model._rho_stats._stats["rid"]["text_tokens_base"] == 0
    logged = _mock_logged_messages(mock_logger)
    assert any("segment rho" in text and "text_tokens=n/a" in text for text in logged), logged


def _producer_request(rid: str, n_text_ids: int) -> SimpleNamespace:
    entry = SimpleNamespace(list_data=[list(range(n_text_ids))])
    return SimpleNamespace(
        external_req_id=rid,
        is_finished=lambda: False,
        additional_information=SimpleNamespace(entries={PRECOMPUTED_TEXT_IDS_KEY: entry}),
    )


def _producer_transfer_manager(rid: str, n_frames: int) -> SimpleNamespace:
    extra = {"codec_chunk_frames": 25, "codec_left_context_frames": 25, "initial_codec_chunk_frames": 0}
    tm = SimpleNamespace(
        code_prompt_token_ids=defaultdict(list),
        scheduler_max_num_seqs=8,
        put_req_chunk=defaultdict(int),
        ramp_chunk_count=defaultdict(int),
        request_payload={},
        connector=SimpleNamespace(config={"extra": extra}),
    )
    tm.code_prompt_token_ids[rid] = [[1, 2, 3, 4][:] for _ in range(n_frames)]
    return tm


def test_producer_payload_feeds_rho_logging_end_to_end():
    """The real producer payload drives rho logging without further translation.

    Joins the two halves tested separately: the stage-input processor writes the
    request's running text-token count into the payload meta and Code2Wav must
    consume the serialized payload (to_dict shape) and log rho = realized
    frames / the segment's text tokens.
    """
    rid = "seam-rid"
    empty_codes = {"codes": {"audio": torch.zeros((0,))}}
    chunk_payload = talker2code2wav_async_chunk(
        transfer_manager=_producer_transfer_manager(rid, n_frames=2),
        multimodal_output=empty_codes,
        request=_producer_request(rid, n_text_ids=12),
        is_finished=False,
    )
    finished_payload = talker2code2wav_async_chunk(
        transfer_manager=_producer_transfer_manager(rid, n_frames=2),
        multimodal_output=empty_codes,
        request=_producer_request(rid, n_text_ids=12),
        is_finished=True,
    )
    model = _make_model(async_chunk=True)

    chunk_dict = to_dict(chunk_payload)
    assert chunk_dict["meta"]["request_text_tokens"] == 12
    model.forward(
        input_ids=torch.as_tensor(chunk_dict["codes"]["audio"], dtype=torch.long),  # 4 codec frames
        runtime_additional_information=[chunk_dict],
    )
    assert model._rho_stats._stats[rid]["seg_frames"] == 4
    assert model._rho_stats._stats[rid]["seg_text_tokens"] == 12

    finished_dict = to_dict(finished_payload)
    with patch("vllm_omni.model_executor.models.qwen3_tts.qwen3_tts_code2wav.logger") as mock_logger:
        model.forward(
            input_ids=torch.as_tensor(finished_dict["codes"]["audio"], dtype=torch.long),
            runtime_additional_information=[finished_dict],
        )
    # 4 + 4 frames / 12 text tokens = 0.667, then the entry is dropped.
    assert rid not in model._rho_stats._stats
    logged = _mock_logged_messages(mock_logger)
    assert any("segment rho" in text and "rho=0.667" in text for text in logged)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_load_weights_uses_model_dtype_before_precomputing_caches(dtype):
    model = _make_model()
    model.vllm_config.model_config.dtype = dtype
    model.decoder = nn.Linear(2, 2)
    cache_dtypes = []
    model.decoder.precompute_snake_caches = lambda: cache_dtypes.append(model.decoder.weight.dtype)

    assert _load_weights_noop(model) == {"decoder.fake_weight"}
    assert model.decoder.weight.dtype is dtype
    assert cache_dtypes == [dtype]


@torch.inference_mode()
def test_codebook_embeddings_reused_and_refreshed_on_reload():
    model = _make_model(device=torch.device("cuda"), async_chunk=True)
    decoder = model.decoder = _make_small_decoder().bfloat16()
    books = (decoder.quantizer.rvq_first, decoder.quantizer.rvq_rest)
    for i, rvq in enumerate(books):
        book = rvq.vq.layers[0]._codebook
        book.embedding_sum.fill_((i + 1) * 0.01)
        book.cluster_usage[:4] = torch.tensor([0, 1e-6, 0.5, 3])
    codes = torch.tensor([[[0, 2, 2], [3, 1, 0]], [[3, 1, 0], [1, 2, 3]]])
    expected = decoder.quantizer.decode(codes)
    keys = set(decoder.state_dict())

    with (
        patch("vllm_omni.platforms.current_omni_platform.is_cuda", return_value=True),
        patch.object(decoder, "to", return_value=decoder),
    ):
        _load_weights_noop(model)
        with patch.object(nn.functional, "embedding", wraps=nn.functional.embedding) as lookup:
            for _ in range(2):
                torch.testing.assert_close(decoder.quantizer.decode(codes), expected, rtol=0, atol=0)
        weights = [call.args[1] for call in lookup.call_args_list]
        assert len(weights) == 4
        assert weights[0] is weights[2] and weights[1] is weights[3]
        assert set(decoder.state_dict()) == keys

        for rvq in books:
            rvq.vq.layers[0]._codebook.embedding_sum.zero_()
        _load_weights_noop(model)
        assert torch.count_nonzero(decoder.quantizer.decode(codes)) == 0


@torch.no_grad()
def test_codebook_cache_invalidated_on_cast_and_state_dict_load():
    decoder = _make_small_decoder()
    book = decoder.quantizer.rvq_first.vq.layers[0]._codebook
    codes = torch.tensor([[0, 1]])
    book.embedding_sum.fill_(0.9)
    book.cluster_usage.fill_(3.0)
    decoder.precompute_codebook_embeddings()
    decoder.bfloat16()
    expected = book.embedding_sum[:2] / book.cluster_usage[:2, None]
    torch.testing.assert_close(book.decode(codes)[0], expected, rtol=0, atol=0)

    decoder.precompute_codebook_embeddings()
    with torch.enable_grad():
        assert book.decode(codes).requires_grad

    state = book.state_dict()
    state["embedding_sum"] = torch.zeros_like(book.embedding_sum)
    book.load_state_dict(state)
    assert torch.count_nonzero(book.decode(codes)) == 0


@pytest.mark.parametrize("capture_fails", [False, True])
def test_decode_autotune_restores_process_flags(mocker, monkeypatch, capture_fails):
    monkeypatch.setattr(torch.backends.cudnn, "benchmark", False)
    monkeypatch.setattr(torch.backends.cudnn, "benchmark_limit", 5)
    original = (torch.backends.cudnn.enabled, torch.backends.cudnn.deterministic, torch.backends.cudnn.allow_tf32)
    model = _make_model(
        async_chunk=True,
        device=torch.device("cuda"),
        stage_connector_config={"extra": {"decode_cudnn_benchmark": True}},
    )

    observed = []

    def capture(**kwargs):
        observed.append(
            (
                torch.backends.cudnn.benchmark,
                torch.backends.cudnn.benchmark_limit,
                torch.backends.cudnn.enabled,
                torch.backends.cudnn.deterministic,
                torch.backends.cudnn.allow_tf32,
            )
        )
        if capture_fails:
            raise RuntimeError("capture failed")

    capture_mock = mocker.patch.object(model, "_maybe_enable_decoder_cudagraph", side_effect=capture)
    _load_weights_noop(model)
    model.capture_auxiliary_graphs()
    capture_mock.assert_called_once()
    assert observed == [(True, 10, *original)]
    assert torch.backends.cudnn.benchmark is False
    assert torch.backends.cudnn.benchmark_limit == 5


def test_stage_post_warmup_memory_stats_omits_missing_snapshot():
    model = _make_model()

    assert model.get_stage_post_warmup_memory_stats() is None
