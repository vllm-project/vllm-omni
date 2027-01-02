# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from vllm.config import LoadConfig
from vllm.model_executor.model_loader.reload import inplace
from vllm.model_executor.model_loader.reload.layerwise import record_metadata_for_reloading
from vllm.model_executor.model_loader.weight_utils import finalize_model_weights

from tests.helpers.mark import hardware_marks, hardware_test
from tests.model_executor.models.qwen3_tts.test_mimi_encoder_graph import tiny_mimi
from tests.model_executor.models.qwen3_tts.test_time_major_decoder import _make_decoder
from vllm_omni.model_executor.models.qwen3_tts import first_frame_decoder, mimi_encoder_graph, speaker_encoder_graph
from vllm_omni.model_executor.models.qwen3_tts import qwen3_tts_talker as talker
from vllm_omni.model_executor.models.qwen3_tts.prompt_embeds_builder import (
    NORMALIZED_REF_AUDIO_KEY,
    PRECOMPUTED_TEXT_IDS_KEY,
    REF_AUDIO_CACHE_KEY,
    Qwen3TTSPromptEmbedsBuilder,
)
from vllm_omni.model_executor.models.qwen3_tts.tokenizer_12hz.streaming_decoder import StreamingCodecDecoder
from vllm_omni.platforms.npu.layers.mimi_encoder_graph import NPUMimiEncoderGraphRunner

pytestmark = [pytest.mark.core_model]


@pytest.fixture
def model(monkeypatch):
    cls = talker.Qwen3TTSTalkerForConditionalGeneration
    model = cls.__new__(cls)
    torch.nn.Module.__init__(model)
    model.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(model="A", revision=None, enforce_eager=False, quantization=None),
        device_config=SimpleNamespace(device=torch.device("cuda")),
        load_config=LoadConfig(),
        lora_config=None,
    )
    model.config = SimpleNamespace(tts_model_type="base", speaker_encoder_config=SimpleNamespace(mel_dim=128))
    model.encoder = Mock()
    model.encoder.modules.return_value = []
    model.speaker_encoder = torch.nn.LayerNorm(1, bias=False)
    monkeypatch.setattr(model.speaker_encoder, "to", Mock(return_value=model.speaker_encoder))
    model._encoder_downsample_rate = 1920
    model._encoder_valid_num_quantizers = 16
    model.text_embedding = torch.nn.Embedding(8, 4)
    model.codec_embedding = torch.nn.Embedding(8, 4)
    model._prompt_builder = Qwen3TTSPromptEmbedsBuilder(
        config=model.config,
        talker_config=None,
        model_path="test",
        text_embedding=model.text_embedding,
        text_projection=torch.nn.Identity(),
        codec_embed=model.codec_embedding,
        residual_code_embeddings=lambda: [],
        speaker_encoder=model.speaker_encoder,
        tts_pad_embed=torch.zeros(1, 4),
        encode_ref_audio_batch=Mock(),
    )
    model._init_runtime_buffers = Mock()
    model._init_silence_mask = Mock()
    model._build_stacked_codec_embed = Mock()
    model._stacked_codec_embed = None
    model.stream_decode = False
    model.stream_graph_batch_sizes = []
    model.stream_graphs = None
    model.stream_prime_graphs = None
    model.stream_prime_pieces = {}

    monkeypatch.setattr(talker, "current_platform", SimpleNamespace(is_cuda=lambda: True))
    monkeypatch.setattr(talker.DefaultModelLoader, "_get_weights_iterator", lambda loader, source: iter(()))
    monkeypatch.setattr(talker, "talker_first_audio_enabled", lambda _: False)
    monkeypatch.setattr(mimi_encoder_graph, "CUDAMimiEncoderGraphRunner", Mock(side_effect=graph))
    monkeypatch.setattr(speaker_encoder_graph, "ECAPASpeakerGraphRunner", Mock(side_effect=graph))
    return model


def graph(*args, **kwargs):
    return SimpleNamespace(captured={1: object()}, capture=Mock(), close=Mock())


def weights():
    return iter([("speaker_encoder.weight", torch.ones(1))])


def load_checkpoint(model, tensors):
    model.load_weights(tensors)
    finalize_model_weights(model)


@pytest.mark.cpu
@pytest.mark.parametrize("cuda_available", [False, True])
def test_reload_preallocates_staging_only_once_on_cuda(
    model: talker.Qwen3TTSTalkerForConditionalGeneration, monkeypatch: pytest.MonkeyPatch, cuda_available: bool
) -> None:
    allocate = Mock()
    monkeypatch.setattr(talker, "PinnedStagingRing", allocate)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: cuda_available)
    load_checkpoint(model, weights())
    load_checkpoint(model, weights())
    assert allocate.call_count == (3 if cuda_available else 0)
    model.mimi_graph_runner.capture.assert_called_once_with()
    model._prompt_builder.speaker_graph_runner.capture.assert_called_once_with()


@pytest.mark.cpu
@pytest.mark.parametrize("sample_rate", [None, 24000, 16000])
def test_batched_speaker_embeddings_follow_serial_sample_rate(
    model: talker.Qwen3TTSTalkerForConditionalGeneration, sample_rate: int | None
) -> None:
    if sample_rate is None:
        del model.config.speaker_encoder_config
    elif sample_rate != 24000:
        model.config.speaker_encoder_config.sample_rate = sample_rate
    sr = sample_rate or 24000
    builder = model._prompt_builder
    builder._speaker_encoder = torch.nn.Flatten()
    builder._encode_ref_audio_batch_fn.return_value = [
        torch.ones(1, 2, dtype=torch.long),
        torch.zeros(1, 2, dtype=torch.long),
    ]
    wavs = [np.zeros(2048, dtype=np.float32), np.linspace(-1, 1, 3072, dtype=np.float32)]
    requests = [
        {"task_type": ["Base"], "ref_audio": [(wav, sr)], PRECOMPUTED_TEXT_IDS_KEY: torch.tensor([1])} for wav in wavs
    ]
    builder.preprocess_infos_batch(req_infos=requests, device=torch.device("cpu"))
    for request, wav in zip(requests, wavs, strict=True):
        assert request[NORMALIZED_REF_AUDIO_KEY][1] == sr
        cached = builder.get_ref_audio_artifacts(request[REF_AUDIO_CACHE_KEY])
        assert torch.equal(cached["ref_spk_embedding"], builder.extract_speaker_embedding(wav, sr))


@pytest.mark.cpu
def test_reference_graphs_reloaded_and_cleared_on_failure(model):
    builder = model._prompt_builder
    for _ in range(2):
        load_checkpoint(model, weights())
        old = model.mimi_graph_runner
        speaker = builder.speaker_graph_runner
        old.capture.assert_called_once_with()
        speaker.capture.assert_called_once_with()
        builder._ref_audio_artifact_cache["cached"] = {}

        def failing_weights():
            assert not builder._ref_audio_artifact_cache
            assert builder.speaker_graph_runner is model.mimi_graph_runner is None
            old.close.assert_called_once_with()
            yield "speaker_encoder.weight", torch.ones(1)
            raise RuntimeError("incomplete checkpoint")

        with pytest.raises(RuntimeError, match="incomplete checkpoint"):
            load_checkpoint(model, failing_weights())
        assert builder.speaker_graph_runner is model.mimi_graph_runner is None

    load_checkpoint(model, weights())
    model._build_stacked_codec_embed.side_effect = RuntimeError("late failure")
    with pytest.raises(RuntimeError, match="late failure"):
        load_checkpoint(model, weights())
    assert builder.speaker_graph_runner is model.mimi_graph_runner is None


@pytest.mark.parametrize("failure", ["mimi", "speaker"])
@pytest.mark.cpu
def test_capture_failure_keeps_other_graph(model, failure):
    factory = (
        mimi_encoder_graph.CUDAMimiEncoderGraphRunner
        if failure == "mimi"
        else speaker_encoder_graph.ECAPASpeakerGraphRunner
    )
    broken = graph()
    broken.capture.side_effect = RuntimeError("capture failed")
    factory.side_effect = [broken]
    load_checkpoint(model, weights())
    broken.capture.assert_called_once_with()
    assert (model.mimi_graph_runner is None) == (failure == "mimi")
    assert (model._prompt_builder.speaker_graph_runner is None) == (failure == "speaker")


@pytest.mark.cpu
def test_reference_graph_guards_after_reload(model):
    load_checkpoint(model, weights())
    load_checkpoint(model, iter(()))
    assert model.mimi_graph_runner is not None
    assert model._prompt_builder.speaker_graph_runner is None
    model.vllm_config.model_config.enforce_eager = True
    load_checkpoint(model, weights())
    assert model.mimi_graph_runner is model._prompt_builder.speaker_graph_runner is None
    model.vllm_config.model_config.enforce_eager = False
    model.vllm_config.device_config.device = torch.device("cpu")
    load_checkpoint(model, weights())
    assert model.mimi_graph_runner is model._prompt_builder.speaker_graph_runner is None
    assert mimi_encoder_graph.CUDAMimiEncoderGraphRunner.call_count == 2
    assert speaker_encoder_graph.ECAPASpeakerGraphRunner.call_count == 1


@pytest.mark.parametrize("model_type", ["custom_voice", "voice_design"])
@pytest.mark.cpu
def test_non_clone_models_skip_capture(model, model_type):
    model.config.tts_model_type = model_type
    load_checkpoint(model, weights())
    mimi_encoder_graph.CUDAMimiEncoderGraphRunner.assert_not_called()
    speaker_encoder_graph.ECAPASpeakerGraphRunner.assert_not_called()


@pytest.mark.cpu
def test_npu_reference_graph_lifetime(model, monkeypatch):
    model.vllm_config.device_config.device = SimpleNamespace(type="npu")
    capture = Mock()
    monkeypatch.setattr(NPUMimiEncoderGraphRunner, "capture", capture)
    load_checkpoint(model, weights())
    capture.assert_called_once_with(model.encoder)
    assert model.mimi_graph_runner is capture.return_value
    assert model._prompt_builder.speaker_graph_runner is None
    original = model.mimi_graph_runner
    capture.return_value = Mock()
    inplace.reload_weights(model.vllm_config, model, iter(()), None, is_checkpoint_format=False)
    original.close.assert_called_once_with()
    assert capture.call_count == 2
    assert model.mimi_graph_runner is capture.return_value


@pytest.mark.cpu
def test_npu_capture_failure_aborts_loading(model, monkeypatch):
    model.vllm_config.device_config.device = SimpleNamespace(type="npu")
    monkeypatch.setattr(NPUMimiEncoderGraphRunner, "capture", Mock(side_effect=RuntimeError("NPUGraph capture failed")))
    with pytest.raises(RuntimeError, match="NPUGraph capture failed"):
        load_checkpoint(model, weights())
    assert model.mimi_graph_runner is None
    assert model._prompt_builder.speaker_graph_runner is None


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "device_type,with_table",
    [
        pytest.param("cpu", False, marks=pytest.mark.cpu),
        pytest.param("cuda", False, marks=hardware_marks(res={"cuda": "L4"})),
        pytest.param("cuda", True, marks=hardware_marks(res={"cuda": "L4"})),
    ],
)
@torch.inference_mode()
def test_kernel_reload_refreshes_embeddings_and_graphs(model, device_type, with_table, dtype):
    if device_type == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    model.to(device=device_type, dtype=dtype)
    builder = model._prompt_builder
    device = model.text_embedding.weight.device
    model.text_embedding.weight.fill_(3)
    model.codec_embedding.weight.fill_(7)
    load_checkpoint(model, weights())
    old_mimi = model.mimi_graph_runner
    old_speaker = builder.speaker_graph_runner
    model.stream_decode = with_table
    if with_table:
        builder.build_projected_text_table()
        assert builder._projected_text_table is not None
    assert (builder._projected_tokens([1, 2], device) == 3).all()
    assert (builder._codec_embeds([1, 2], device) == 7).all()

    replacements = [
        ("text_embedding.weight", torch.full_like(model.text_embedding.weight, 13)),
        ("codec_embedding.weight", torch.full_like(model.codec_embedding.weight, 17)),
    ]
    inplace.reload_weights(model.vllm_config, model, iter(replacements), None, is_checkpoint_format=False)

    assert (builder._projected_text_table is not None) == with_table
    for ids in ([1, 2], [3, 4]):
        assert (builder._projected_tokens(ids, device) == 13).all()
        assert (builder._codec_embeds(ids, device) == 17).all()
    old_mimi.close.assert_called_once_with()
    assert model.mimi_graph_runner is not old_mimi
    assert builder.speaker_graph_runner is not old_speaker
    model.mimi_graph_runner.capture.assert_called_once_with()
    builder.speaker_graph_runner.capture.assert_called_once_with()


@pytest.mark.parametrize(
    "device",
    [pytest.param("cpu", marks=pytest.mark.cpu), pytest.param("cuda", marks=hardware_marks(res={"cuda": "L4"}))],
)
@torch.inference_mode()
def test_mtp_residual_embeddings_survive_kernel_reload(model, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    del model._build_stacked_codec_embed
    model._embedding_dtype = torch.float32
    model.talker_config = SimpleNamespace(num_code_groups=3)
    model._codebook_vocab_size = 8
    model._subtalker_sampling_params = {}
    model.residual = torch.nn.ModuleList([torch.nn.Embedding(8, 4) for _ in range(2)])
    model.to(device)
    codes = torch.tensor([[1, 2, 3]], device=device)
    model.code_predictor = Mock(return_value=codes)
    model.code_predictor.get_input_embeddings.return_value = model.residual
    load_checkpoint(model, weights())
    table = model._stacked_codec_embed
    hidden = torch.zeros(1, 4, device=device)
    args = (codes[:, 0], hidden, hidden, hidden)
    before, _ = model.talker_mtp(*args)
    if device == "cuda":
        captured = torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured):
            replayed, _ = model.talker_mtp(*args)
    replacements = [
        (f"residual.{i}.weight", torch.full_like(layer.weight, i + 2)) for i, layer in enumerate(model.residual)
    ]
    inplace.reload_weights(model.vllm_config, model, iter(replacements), None, is_checkpoint_format=False)
    eager, _ = model.talker_mtp(*args)
    assert table.data_ptr() == model._stacked_codec_embed.data_ptr()
    assert not torch.equal(before, eager)
    torch.testing.assert_close(eager, torch.full_like(hidden, 5))
    if device == "cuda":
        captured.replay()
        torch.testing.assert_close(replayed, eager)
    model.residual.double()
    with pytest.raises(RuntimeError, match="model restart"):
        model._build_stacked_codec_embed()
    assert model._stacked_codec_embed is table


@pytest.mark.cpu
@torch.inference_mode()
@pytest.mark.parametrize("flat", [True, False])
def test_checkpoint_reload_uses_active_speech_tokenizer(model, monkeypatch, flat):
    torch.manual_seed(42)
    model.vllm_config.device_config.device = torch.device("cpu")
    model.encoder = tiny_mimi()
    state = model.encoder.state_dict()
    sources = []

    def checkpoint_weights(loader, source):
        sources.append((source.model_or_path, source.subfolder))
        index = {"A": 1, "B": 2}[source.model_or_path]
        for name, tensor in state.items():
            if name.endswith(".embed_sum"):
                tensor = torch.full_like(tensor, 100)
                tensor[index].zero_()
            elif name.endswith(".cluster_usage"):
                tensor = torch.ones_like(tensor)
            if flat:
                name = name.replace("encoder.encoder_seanet.", "encoder.")
                name = name.replace("encoder.encoder_transformer.", "encoder_transformer.")
                name = name.replace("encoder.downsample.", "downsample.")
            yield f"encoder.{name}", tensor

    monkeypatch.setattr(talker.DefaultModelLoader, "_get_weights_iterator", checkpoint_weights)
    monkeypatch.setattr(talker, "talker_first_audio_enabled", lambda _: True)
    decoder = Mock()
    decoder.return_value.load.return_value = set()
    monkeypatch.setattr(first_frame_decoder, "Qwen3TTSFirstFrameDecoder", decoder)
    values = torch.randn(1, 1, 831, dtype=torch.bfloat16)
    record_metadata_for_reloading(model)
    for path, index in (("A", 1), ("B", 2)):
        model.vllm_config.model_config.model = path
        if path == "A":
            load_checkpoint(model, weights())
        else:
            inplace.reload_weights(model.vllm_config, model, weights(), None, is_checkpoint_format=True)
        decoder.assert_called_with(path)
        codes = model.encoder.encode(input_values=values, num_quantizers=3, return_dict=True).audio_codes
        assert codes.numel() and (codes == index).all()
    assert sources == [("A", "speech_tokenizer"), ("B", "speech_tokenizer")]


@hardware_test(res={"cuda": "L4"})
@torch.inference_mode()
def test_stream_decoder_reload_recaptures_priming_and_pcm(model, monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("requires CUDA")
    model.stream_decode = True
    model.stream_ref_context_frames = model.stream_chunk_frames = 4
    model.vllm_config.scheduler_config = SimpleNamespace(max_num_seqs=1, max_num_batched_tokens=8)
    model._prompt_builder.build_projected_text_table = Mock()
    model.to("cuda")

    def make_holder(path):
        decoder = _make_decoder().to(device="cuda", dtype=torch.bfloat16)
        decoder.config.head_dim = decoder.config.hidden_size // decoder.config.num_attention_heads
        decoder.decoder[-1].conv.bias.fill_({"A": -0.25, "B": 0.25}[path])
        return SimpleNamespace(decoder=decoder, sample_rate=24000, load=Mock(return_value=set()))

    monkeypatch.setattr(first_frame_decoder, "Qwen3TTSFirstFrameDecoder", make_holder)
    load_checkpoint(model, weights())
    model.capture_stream_decode_graphs([1])
    old = model.stream_decoder
    ref = torch.arange(12, device="cuda", dtype=torch.int32).reshape(6, 2)
    codes = torch.ones(1, 1, 2, device="cuda", dtype=torch.int32)
    slots = torch.zeros(1, device="cuda", dtype=torch.int32)
    pos = torch.full_like(slots, 6)
    model.prime_stream_decoder([(0, ref)])
    before = model.stream_graphs(codes, slots, pos).clone()
    model.vllm_config.model_config.model = "B"
    model.load_weights(weights())
    assert model.stream_decoder is not old
    assert (model.stream_graphs, model.stream_prime_graphs) == (None, None)
    assert not model.stream_prime_pieces
    finalize_model_weights(model)
    assert model.stream_graphs.sd is model.stream_decoder
    assert model.stream_prime_graphs.sd is model.stream_decoder
    assert model.stream_prime_pieces[2].sd is model.stream_decoder
    model.prime_stream_decoder([(0, ref)])
    actual = model.stream_graphs(codes, slots, pos)
    oracle = StreamingCodecDecoder(make_holder("B").decoder, 1)
    oracle(ref[:4].unsqueeze(0), slots, torch.zeros_like(pos))
    oracle(ref[4:].unsqueeze(0), slots, torch.full_like(pos, 4))
    expected = oracle(codes, slots, pos)
    assert not torch.equal(before, actual)
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
