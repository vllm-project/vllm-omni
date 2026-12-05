# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.entrypoints.openai.tts_adapters.base import SpeechServingContext
from vllm_omni.entrypoints.openai.tts_adapters.ming_tts import (
    MingTTSAdapter,
    parse_ming_instruction_fields,
)
from vllm_omni.model_executor.models.common.ming.aggregator import Aggregator
from vllm_omni.model_executor.models.common.ming.audio_vae import AudioVAE, AudioVAEConfig, Encoder
from vllm_omni.model_executor.models.common.ming.cfm_cudagraph import CFMGraphExecutor, CFMSampler
from vllm_omni.model_executor.models.common.ming.cfm_dit import DiT
from vllm_omni.model_executor.models.common.ming.cfm_head import FlowLoss
from vllm_omni.model_executor.models.common.ming.cfm_solver import Solver, get_epss_timesteps
from vllm_omni.model_executor.models.common.ming.speaker_extractor import SpeakerEmbeddingExtractor
from vllm_omni.model_executor.models.common.ming.spk_embedding import SpkembExtractor
from vllm_omni.model_executor.models.ming_tts.audio_prep import pad_prompt_waveform
from vllm_omni.model_executor.models.ming_tts.config_ming_tts import KEY_LATENT_HISTORY, KEY_REQUEST_ID, MingTTSConfig
from vllm_omni.model_executor.models.ming_tts.constants import (
    AGGREGATOR_HIDDEN_SIZE,
    HISTORY_PATCH_SIZE,
    KEY_SPEAKER_EMBEDDING,
    KEY_SPEAKER_SAMPLE_RATES,
    KEY_SPEAKER_WAVEFORM,
    KEY_SPEAKER_WAVEFORM_LENGTHS,
    LATENT_DIM,
    LLM_HIDDEN_SIZE,
    LLM_VOCAB_SIZE,
    PATCH_SIZE,
    SAMPLE_RATE,
    SPEAKER_EMBEDDING_DIM,
    VAE_PATCH_SIZE,
)
from vllm_omni.model_executor.models.ming_tts.ming_tts import MingTTSForConditionalGeneration
from vllm_omni.model_executor.models.ming_tts.ming_tts_llm import MingLLMModel
from vllm_omni.model_executor.models.ming_tts.prompt_assembly import build_ming_dense_prompt
from vllm_omni.model_executor.models.ming_tts.prompt_encoder import _encode_prompt_waveform_to_latents
from vllm_omni.model_executor.models.ming_tts.speaker_extractor import _resolve_speaker_embeddings
from vllm_omni.model_executor.models.ming_tts.validation import validate_ming_tts_config
from vllm_omni.model_executor.models.output_templates import OmniOutput
from vllm_omni.utils.speaker_cache import SpeakerEmbeddingCache

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.tts]


def test_ming_tts_audio_vae_uses_common_config():
    """AudioVAEConfig is shared by Ming dense and Ming flash modules."""
    cfg = AudioVAEConfig(sample_rate=16000, patch_size=-1)

    assert cfg.sample_rate == 16000
    assert cfg.patch_size == -1


def test_audio_vae_encoder_and_aggregator_keep_independent_depths():
    backbone = {
        "vocab_size": 1,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 6,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "max_position_embeddings": 16,
    }

    encoder = Encoder(backbone, input_dim=4, hop_size=4, latent_dim=2, patch_size=2)

    assert encoder.encoder.config.num_hidden_layers == 6
    assert len(encoder.encoder.layers) == 6
    assert encoder.aggregator.config.num_hidden_layers == 4
    assert len(encoder.aggregator.layers) == 4


def test_audio_vae_builds_only_requested_components():
    backbone = {
        "vocab_size": 1,
        "hidden_size": 8,
        "intermediate_size": 16,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "max_position_embeddings": 16,
    }
    config = AudioVAEConfig(
        patch_size=2,
        enc_kwargs={"backbone": backbone, "input_dim": 4, "hop_size": 4, "latent_dim": 2},
        dec_kwargs={"backbone": backbone, "output_dim": 4, "latent_dim": 2},
    )

    decoder_only = AudioVAE(config, build_encoder=False)
    encoder_only = AudioVAE(config, build_decoder=False)

    assert decoder_only.encoder is None
    assert all(not name.startswith("encoder.") for name in decoder_only.state_dict())
    assert any(name.startswith("decoder.") for name in decoder_only.state_dict())
    assert encoder_only.decoder is None
    assert all(not name.startswith("decoder.") for name in encoder_only.state_dict())
    assert any(name.startswith("encoder.") for name in encoder_only.state_dict())
    with pytest.raises(RuntimeError, match="decoder-only mode"):
        decoder_only.encode_latent(torch.zeros((1, 4)), torch.tensor([4]))
    with pytest.raises(RuntimeError, match="encoder-only mode"):
        encoder_only.decode(torch.zeros((1, 1, 2)))
    with pytest.raises(ValueError, match="at least one"):
        AudioVAE(config, build_encoder=False, build_decoder=False)


class _FixedPosteriorEncoder:
    def __init__(self, parameters):
        self.parameters = parameters

    def __call__(self, waveform):
        return self.parameters.to(waveform), None


def test_audio_vae_samples_softplus_posterior_with_request_rng():
    encoded = torch.tensor([[[1.0, 0.0], [2.0, 4.0]]])
    vae = SimpleNamespace(
        config=SimpleNamespace(enc_kwargs={"input_dim": 1}, patch_size=-1),
        encoder=_FixedPosteriorEncoder(encoded),
    )
    generator = torch.Generator().manual_seed(17)
    expected_generator = torch.Generator().manual_seed(17)
    mean, scale = torch.chunk(encoded.transpose(1, 2), 2, dim=1)
    std = torch.nn.functional.softplus(scale) + 1e-4
    expected_noise = torch.randn(mean.shape, generator=expected_generator)

    actual, lengths = AudioVAE.encode_latent(
        vae,
        torch.zeros((1, 2)),
        torch.tensor([2]),
        generator=generator,
    )

    torch.testing.assert_close(actual, (mean + std * expected_noise).transpose(1, 2))
    assert torch.equal(lengths, torch.tensor([2], dtype=torch.int32))
    assert torch.equal(generator.get_state(), expected_generator.get_state())


@torch.inference_mode()
def test_feed_forward_fused_gelu_is_cuda_only():
    from vllm_omni.model_executor.models.common.ming.dit_blocks import FeedForward

    torch.manual_seed(0)
    module = FeedForward(16, mult=4, approximate="tanh").eval()
    x = torch.randn(2, 3, 16)
    expected = module(x)
    module.fused_gelu = True
    # CPU addmm activations use the exact GELU, so the flag keeps the module path.
    torch.testing.assert_close(module(x), expected, rtol=0, atol=0)


def test_ming_tts_cfm_solver_uses_common_implementation():
    """Ming dense imports the shared solver implementation directly."""
    assert Solver.__module__ == "vllm_omni.model_executor.models.common.ming.cfm_solver"


@pytest.mark.parametrize(
    ("symbol", "expected_module"),
    [
        (Aggregator, "vllm_omni.model_executor.models.common.ming.aggregator"),
        (DiT, "vllm_omni.model_executor.models.common.ming.cfm_dit"),
        (FlowLoss, "vllm_omni.model_executor.models.common.ming.cfm_head"),
        (CFMGraphExecutor, "vllm_omni.model_executor.models.common.ming.cfm_cudagraph"),
        (CFMSampler, "vllm_omni.model_executor.models.common.ming.cfm_cudagraph"),
        (SpeakerEmbeddingExtractor, "vllm_omni.model_executor.models.common.ming.speaker_extractor"),
        (SpkembExtractor, "vllm_omni.model_executor.models.common.ming.spk_embedding"),
    ],
)
def test_ming_tts_reusable_modules_live_in_common(symbol, expected_module):
    """The pieces a second Ming-family TTS model reuses live under common/ming.

    Guards the promotion: if an implementation drifts back into `ming_tts`
    (or into another model package), a second model would have to reach across
    packages to get it.
    """
    assert symbol.__module__ == expected_module


def test_ming_flash_talker_uses_the_shared_aggregator():
    """Ming flash no longer carries its own copy of the aggregator.

    Both Ming packages ran near-identical aggregators one directory apart,
    which is the duplication this module layout exists to remove.
    """
    from vllm_omni.model_executor.models.ming_flash_omni import talker_module

    assert talker_module.Aggregator is Aggregator
    assert not any(
        isinstance(obj, type) and obj.__module__ == talker_module.__name__ and name == "Aggregator"
        for name, obj in vars(talker_module).items()
    )


def test_shared_aggregator_matches_the_ming_flash_construction():
    """The shared aggregator reproduces Ming flash's former default geometry.

    `talker_module.Aggregator` defaulted to `in_channels=64` while the
    shared class defaults to 4, so the call site now passes `latent_dim`
    explicitly. This pins the resulting shapes rather than the default.
    """
    latent_dim, llm_hidden = 64, 32
    aggregator = Aggregator(
        in_channels=latent_dim,
        llm_input_dim=llm_hidden,
        hidden_size=16,
        depth=1,
        num_heads=2,
    )

    assert aggregator.x_embedder.in_features == latent_dim
    assert aggregator.final_layer.linear.out_features == llm_hidden

    out = aggregator(torch.randn(1, 3, latent_dim))
    # Keeps only the CLS projection: [B, T, D] -> [B, 1, llm_hidden].
    assert out.shape == (1, 1, llm_hidden)


def test_shared_aggregator_rejects_mismatched_latent_width():
    """Wrong-width input fails loudly instead of silently projecting incorrect."""
    aggregator = Aggregator(in_channels=64, llm_input_dim=32, hidden_size=16, depth=1, num_heads=2)

    with pytest.raises(ValueError, match="feature dim mismatch"):
        aggregator(torch.randn(1, 3, 4))


def test_cfm_solver_owns_the_timestep_schedule():
    """get_epss_timesteps sits with the solver, not with the DiT blocks."""
    from vllm_omni.model_executor.models.common.ming import dit_blocks

    assert not hasattr(dit_blocks, "get_epss_timesteps")

    t = get_epss_timesteps(10, device="cpu", dtype=torch.float32)
    assert t.shape == (11,)
    assert float(t[0]) == 0.0 and float(t[-1]) == 1.0


def test_ming_tts_flowloss_preserves_checkpoint_prefix():
    flowloss = FlowLoss(z_channels=4, llm_cond_dim=8, hidden_size=16, depth=1, num_heads=2)

    assert any(name.startswith("cfm.model.") for name in flowloss.state_dict())


@pytest.mark.parametrize(("patch", "history"), [(1, 1), (4, 32)])
def test_dense_flow_and_vae_patch_geometry(patch, history):
    cfg = MingTTSConfig(
        patch_size=patch,
        history_patch_size=history,
        audio_tokenizer_config=AudioVAEConfig(patch_size=4, sample_rate=SAMPLE_RATE),
    )
    validate_ming_tts_config(cfg)
    cfg.history_patch_size = history + 1
    with pytest.raises(ValueError, match="history_patch_size"):
        validate_ming_tts_config(cfg)


@pytest.mark.parametrize(
    ("patch_size", "instruction_end", "reference_patches"),
    [(1, "<|im_end|>", 4), (4, "<|endoftext|>", 1)],
)
def test_dense_reference_prompt_matches_checkpoint(patch_size, instruction_end, reference_patches, mocker):
    tokenizer = mocker.Mock(unk_token_id=None)
    tokenizer.convert_tokens_to_ids.return_value = 100
    tokenizer.encode.side_effect = lambda text: [2] if text == instruction_end else [1]
    prompt = build_ming_dense_prompt(
        tokenizer,
        model_variant="dense",
        prompt="Read aloud.",
        text="Hello.",
        instruction="Speak calmly.",
        prompt_waveform=torch.zeros(4 * 3528),
        prompt_text="Good morning.",
        patch_size=patch_size,
    )
    assert prompt["prompt_token_ids"][-(3 + reference_patches) :] == [1, 2, 1] + [100] * reference_patches


@pytest.mark.parametrize(
    ("patch_size", "expected_len"),
    [(1, 3528), (4, 14112)],
)
def test_pad_prompt_waveform_prepends_zeros_for_dense(patch_size, expected_len):
    waveform = pad_prompt_waveform(torch.ones(3527), patch_size=patch_size, pad_side="left")
    assert waveform.shape == (1, expected_len)
    assert waveform[0, [0, -1]].tolist() == [0.0, 1.0]


@pytest.mark.parametrize(
    ("patch_size", "expected_len"),
    [(1, 3528), (4, 14112)],
)
def test_pad_prompt_waveform_keeps_right_padding_by_default(patch_size, expected_len):
    waveform = pad_prompt_waveform(torch.ones(3527), patch_size=patch_size)
    assert waveform.shape == (1, expected_len)
    assert waveform[0, [0, -1]].tolist() == [1.0, 0.0]


def test_pad_prompt_waveform_rejects_unknown_side():
    with pytest.raises(ValueError, match="pad_side"):
        pad_prompt_waveform(torch.ones(3527), patch_size=1, pad_side="middle")


@pytest.mark.parametrize(
    ("model_variant", "expected"),
    [("dense", [0.0, 1.0]), ("moe", [1.0, 0.0])],
)
def test_ming_prompt_waveform_pad_side_follows_model_variant(mocker, model_variant, expected):
    tokenizer = mocker.Mock(unk_token_id=None)
    tokenizer.convert_tokens_to_ids.return_value = 100
    tokenizer.encode.return_value = [1]
    prompt = build_ming_dense_prompt(
        tokenizer,
        model_variant=model_variant,
        patch_size=1,
        prompt="Read aloud.",
        text="Hello.",
        prompt_text="Good morning.",
        prompt_waveform=torch.ones(3527),
    )
    wave = prompt["additional_information"]["prompt_waveform"]
    assert wave.shape == (1, 3528)
    assert wave[0, [0, -1]].tolist() == expected


@pytest.mark.parametrize(
    ("model_variant", "expected"),
    [("dense", [0.0, 1.0]), ("moe", [1.0, 0.0])],
)
def test_prompt_encoder_pad_side_follows_model_variant(mocker, model_variant, expected):
    captured = {}

    def _fake_forward(encoder, waveform):
        captured["waveform"] = waveform
        return torch.zeros(1)

    wrapper = SimpleNamespace(
        ming_config=SimpleNamespace(
            model_variant=model_variant,
            patch_size=1,
            sample_rate=SAMPLE_RATE,
            latent_dim=LATENT_DIM,
        ),
        _prompt_encoder=mocker.Mock(),
        _prompt_encoder_forward=_fake_forward,
    )
    wrapper._prompt_encoder.encode_latent.return_value = (torch.zeros(4, LATENT_DIM), None)
    _encode_prompt_waveform_to_latents(wrapper, torch.ones(3527))
    wave = captured["waveform"]
    assert wave.shape == (1, 3528)
    assert wave[0, [0, -1]].tolist() == expected


@pytest.mark.parametrize(("single_frame", "expected"), [(False, 0.0), (True, 0.5)])
def test_dense_flow_final_noise(single_frame, expected):
    class ZeroVelocity(torch.nn.Module):
        def forward_with_cfg(self, *, x, **kwargs):
            return torch.zeros_like(x).repeat(2, 1, 1)

    state = torch.zeros(1, 1, 1, dtype=torch.bfloat16)
    sampler = CFMSampler(ZeroVelocity(), steps=1, include_final_noise=single_frame)
    result = sampler(state, state, state, torch.tensor([0.0, 1.0]), (2.0, 0.5, 1.0), torch.ones_like(state)[None])
    torch.testing.assert_close(result, torch.full_like(state, expected))


def test_dense_single_frame_uncond_eager_and_generator_cleanup():
    seen_c: list[torch.Tensor] = []

    class RecordingDiT(torch.nn.Module):
        def forward(self, *, x, t, c, latent_history):
            del t, latent_history
            seen_c.append(c.clone())
            return torch.zeros_like(x)

        def forward_with_cfg(self, **kwargs):
            raise AssertionError(f"cfg < 1e-5 must not call forward_with_cfg: {kwargs}")

    model = object.__new__(MingLLMModel)
    torch.nn.Module.__init__(model)
    model.ming_config = MingTTSConfig(patch_size=1, history_patch_size=1, llm_hidden_size=4, latent_dim=2)
    model.fm_dtype = torch.bfloat16
    model._dense_single_frame = True
    model._cfm_graph_enabled = False
    model._request_generators = {}
    model._pending_postprocess_updates = {}
    flowloss = object.__new__(FlowLoss)
    torch.nn.Module.__init__(flowloss)
    flowloss.z_channels = 2
    flowloss._timesteps_cache = {}
    flowloss.cfm = torch.nn.Module()
    flowloss.cfm.model = RecordingDiT()
    model.flowloss = flowloss
    model.linear_proj_audio = lambda x: torch.zeros((x.shape[0], 1, 4), dtype=x.dtype)
    model.stop_head = torch.nn.Linear(4, 2, dtype=torch.bfloat16)

    req_info = {KEY_REQUEST_ID: "payload-id", "req_id": "runner-id", "tts_local_seed": 7}
    gen = model._get_request_generator(req_info, torch.device("cpu"))
    assert gen is not None
    assert "runner-id" in model._request_generators
    model.on_requests_finished({"runner-id"})
    assert not model._request_generators

    model._decode_one_step(
        hidden_states=torch.ones((1, 4), dtype=torch.bfloat16),
        latent_history=torch.zeros((1, 1, 2), dtype=torch.bfloat16),
        cfg_scale=0.0,
        sigma=0.25,
        temperature=0.0,
    )
    assert seen_c and all(c.abs().max().item() == 0.0 for c in seen_c)


def test_ming_dense_validation_rejects_semantic_audio_vae_config():
    """Dense 0.5B validation rejects semantic AudioVAE configs."""
    cfg = SimpleNamespace(
        audio_dummy_token_id=151705,
        audio_eos_token_id=151704,
        text_eos_token_id=151669,
        audio_tokenizer_config=AudioVAEConfig(
            sample_rate=SAMPLE_RATE,
            patch_size=VAE_PATCH_SIZE,
            semantic_module_kwargs={"whisper_encoder": {}},
            enc_kwargs={"latent_dim": LATENT_DIM, "input_dim": 882, "hop_size": 882},
            dec_kwargs={"latent_dim": LATENT_DIM, "output_dim": 882},
        ),
        latent_dim=LATENT_DIM,
        patch_size=PATCH_SIZE,
        history_patch_size=HISTORY_PATCH_SIZE,
        llm_hidden_size=LLM_HIDDEN_SIZE,
        llm_vocab_size=LLM_VOCAB_SIZE,
        sample_rate=SAMPLE_RATE,
        vae_patch_size=VAE_PATCH_SIZE,
        llm_config={"hidden_size": LLM_HIDDEN_SIZE},
        aggregator_config={"hidden_size": AGGREGATOR_HIDDEN_SIZE},
        ditar_config={"hidden_size": AGGREGATOR_HIDDEN_SIZE},
        latent_chunk_size=1,
        latent_left_context=0,
        max_decode_steps=1,
        stop_head_threshold=0.5,
        stop_head_min_steps=0,
    )

    with pytest.raises(ValueError, match="semantic_module_kwargs"):
        validate_ming_tts_config(cfg)


def test_ming_instruction_parser_preserves_dense_and_flash_defaults():
    """Ming dense and Ming flash keep distinct instruction defaults."""
    serving = SimpleNamespace(uploaded_speakers={"uploaded": {}})
    adapter = MingTTSAdapter(SpeechServingContext(server=serving))

    dense_plain = adapter._parse_ming_instruction(SimpleNamespace(instructions="calm", language=None, voice=None))
    assert dense_plain == "calm"

    dense_with_fields = adapter._parse_ming_instruction(
        SimpleNamespace(instructions="calm", language="Auto", voice="灵小甄")
    )
    assert dense_with_fields == {"IP": "灵小甄", "风格": "calm"}

    flash_fields = parse_ming_instruction_fields(
        serving, SimpleNamespace(instructions="calm", language="粤语", voice="灵小甄")
    )
    assert flash_fields == {"风格": "calm"}


class _FakeMingSpeakerExtractor:
    def __init__(self):
        self.calls: list[tuple[torch.Tensor, int]] = []

    def extract_from_waveform(self, waveform, sample_rate):
        waveform = torch.as_tensor(waveform).detach().clone()
        self.calls.append((waveform, int(sample_rate)))
        return torch.full((SPEAKER_EMBEDDING_DIM,), float(len(self.calls)), dtype=torch.float32)


def _make_ming_speaker_wrapper():
    return SimpleNamespace(
        _speaker_cache=SpeakerEmbeddingCache(max_bytes=1024 * 1024),
        _speaker_extractor=_FakeMingSpeakerExtractor(),
        ming_config=SimpleNamespace(sample_rate=SAMPLE_RATE),
    )


def test_ming_stage0_speaker_cache_extracts_once_and_honors_created_at():
    wrapper = _make_ming_speaker_wrapper()
    waveform = torch.arange(12, dtype=torch.float32).reshape(1, -1)
    info = {
        KEY_SPEAKER_WAVEFORM: waveform,
        KEY_SPEAKER_WAVEFORM_LENGTHS: torch.tensor([12]),
        "voice_name": "UploadedVoice",
        "voice_created_at": 123,
    }

    first = _resolve_speaker_embeddings(wrapper, info)
    cached = _resolve_speaker_embeddings(
        wrapper,
        {
            "voice_name": "uploadedvoice",
            "voice_created_at": 123,
        },
    )
    refreshed = _resolve_speaker_embeddings(
        wrapper,
        {
            **info,
            "voice_created_at": 124,
        },
    )

    assert first is not None and cached is not None and refreshed is not None
    torch.testing.assert_close(first[0], cached[0])
    assert torch.all(first[0] == 1)
    assert torch.all(refreshed[0] == 2)
    assert len(wrapper._speaker_extractor.calls) == 2


def test_ming_stage0_speaker_extraction_splits_multiple_waveforms():
    wrapper = _make_ming_speaker_wrapper()

    embeddings = _resolve_speaker_embeddings(
        wrapper,
        {
            KEY_SPEAKER_WAVEFORM: torch.arange(10, dtype=torch.float32).reshape(1, -1),
            KEY_SPEAKER_WAVEFORM_LENGTHS: torch.tensor([4, 6]),
            KEY_SPEAKER_SAMPLE_RATES: torch.tensor([16000, 24000]),
        },
    )

    assert embeddings is not None and len(embeddings) == 2
    assert [call[0].shape[-1] for call in wrapper._speaker_extractor.calls] == [4, 6]
    assert [call[1] for call in wrapper._speaker_extractor.calls] == [16000, 24000]


def test_ming_stage0_speaker_extraction_rejects_mismatched_sample_rates():
    wrapper = _make_ming_speaker_wrapper()

    with pytest.raises(ValueError, match="Invalid Ming speaker sample rates"):
        _resolve_speaker_embeddings(
            wrapper,
            {
                KEY_SPEAKER_WAVEFORM: torch.arange(10, dtype=torch.float32).reshape(1, -1),
                KEY_SPEAKER_WAVEFORM_LENGTHS: torch.tensor([4, 6]),
                KEY_SPEAKER_SAMPLE_RATES: torch.tensor([16000]),
            },
        )


def test_ming_stage0_prompt_waveform_does_not_trigger_speaker_extraction():
    wrapper = _make_ming_speaker_wrapper()

    embeddings = _resolve_speaker_embeddings(
        wrapper,
        {
            "prompt_waveform": torch.ones((1, 10)),
            "prompt_text": "Reference transcript.",
        },
    )

    assert embeddings is None
    assert not wrapper._speaker_extractor.calls


def test_ming_stage0_direct_speaker_embedding_bypasses_extractor():
    wrapper = _make_ming_speaker_wrapper()
    direct = torch.full((SPEAKER_EMBEDDING_DIM,), 0.25)

    embeddings = _resolve_speaker_embeddings(
        wrapper,
        {
            KEY_SPEAKER_EMBEDDING: direct,
            KEY_SPEAKER_WAVEFORM: torch.ones((1, 10)),
            "voice_name": "direct",
            "voice_created_at": 1,
        },
    )

    assert embeddings is not None
    torch.testing.assert_close(embeddings[0], direct)
    assert not wrapper._speaker_extractor.calls


def _make_ming_logits_model(vocab_size=8):
    model = object.__new__(MingLLMModel)
    model.ming_config = SimpleNamespace(
        llm_vocab_size=vocab_size,
        max_decode_steps=1,
        stop_head_min_steps=0,
        text_eos_token_id=7,
    )
    model._last_text_mode = False
    model._last_ming_next_token_ids = None
    return model


def _make_ming_forward_model():
    class FakeBackbone:
        def __call__(self, input_ids, positions, intermediate_tensors, inputs_embeds):
            return inputs_embeds

    model = _make_ming_logits_model()
    model.ming_config = SimpleNamespace(
        llm_vocab_size=8,
        llm_hidden_size=4,
        latent_dim=2,
        patch_size=1,
        history_patch_size=2,
        cfg=2.0,
        sigma=0.25,
        temperature=1.0,
        max_decode_steps=8,
        stop_head_threshold=0.5,
        stop_head_min_steps=0,
        audio_dummy_token_id=6,
        text_eos_token_id=7,
    )
    model.model = FakeBackbone()
    model.fm_dtype = torch.float32
    model.vectorize_cfm_decode = True
    model._draw_request_cfm_noises = lambda generators, device: (
        torch.zeros((len(generators), 1, 2), device=device),
        torch.zeros((10, len(generators), 1, 2), device=device),
    )
    model._pending_postprocess_updates = {}
    model._validate_decode_window = lambda request_infos: None
    model._get_request_generator = lambda request_info, device: None
    model._on_stop_decision = lambda request_info, stop_reason: None
    model._resolve_stop_decision = lambda **kwargs: (
        "continue",
        False,
        False,
        0,
        kwargs["audio_dummy_token_id"],
    )
    model.stop_reason_codes = {"continue": 0}
    return model


def _run_ming_batched_forward(request_token_spans, request_sample_eligible):
    model = _make_ming_forward_model()
    decoded_hidden = []

    def decode_one_step(*, hidden_states, latent_history, **kwargs):
        decoded_hidden.append(hidden_states.detach().clone())
        batch_size = hidden_states.shape[0]
        return (
            hidden_states.new_ones((batch_size, 1, 2)),
            hidden_states.new_ones((batch_size, 1, 4)),
            latent_history.clone(),
            hidden_states.new_zeros((batch_size,)),
        )

    model._decode_one_step = decode_one_step
    inputs_embeds = torch.arange(20, dtype=torch.float32).reshape(5, 4)
    request_infos = [
        {KEY_REQUEST_ID: "req-0", KEY_LATENT_HISTORY: torch.zeros((2, 2))},
        {KEY_REQUEST_ID: "req-1", KEY_LATENT_HISTORY: torch.zeros((2, 2))},
    ]
    output = MingLLMModel.forward(
        model,
        input_ids=torch.arange(5),
        positions=torch.arange(5),
        inputs_embeds=inputs_embeds,
        model_intermediate_buffer=request_infos,
        request_token_spans=request_token_spans,
        request_sample_eligible=request_sample_eligible,
    )
    return model, output, inputs_embeds, decoded_hidden


def test_ming_forward_aligns_uneven_request_spans_with_sampler_rows():
    model, output, inputs_embeds, decoded_hidden = _run_ming_batched_forward(
        [(0, 2), (2, 5)],
        [True, True],
    )

    assert isinstance(output, OmniOutput)
    assert output.multimodal_outputs is not None
    assert model._last_ming_next_token_ids == [6, 6]
    assert len(decoded_hidden) == 1
    torch.testing.assert_close(decoded_hidden[0], inputs_embeds[[1, 4]])
    assert output.multimodal_outputs[model.has_patch_key].tolist() == [False, True, False, False, True]

    logits = MingLLMModel.compute_logits(model, torch.zeros((2, 4)), SimpleNamespace())
    assert logits is not None
    assert logits[:, 6].tolist() == [0.0, 0.0]


def test_ming_forward_skips_ineligible_chunked_prefill_without_losing_batch_alignment():
    model, output, inputs_embeds, decoded_hidden = _run_ming_batched_forward(
        [(0, 1), (1, 5)],
        [True, False],
    )

    assert isinstance(output, OmniOutput)
    assert output.multimodal_outputs is not None
    assert model._last_ming_next_token_ids == [6, 7]
    torch.testing.assert_close(torch.cat(decoded_hidden), inputs_embeds[[0]])
    assert output.multimodal_outputs[model.has_patch_key].tolist() == [True, False, False, False, False]

    logits = MingLLMModel.compute_logits(model, torch.zeros((2, 4)), SimpleNamespace())
    assert logits is not None
    assert logits[0, 6].item() == 0.0
    assert logits[1, 7].item() == 0.0


def test_ming_compute_logits_uses_cached_forced_next_token_ids():
    model = _make_ming_logits_model()
    model._last_ming_next_token_ids = [2, 5]

    logits = MingLLMModel.compute_logits(model, torch.zeros((2, 4)), SimpleNamespace())
    assert logits is not None

    assert logits.shape == (2, 8)
    assert logits[0, 2].item() == 0.0
    assert logits[1, 5].item() == 0.0
    assert torch.isneginf(logits[0, [0, 1, 3, 4, 5, 6, 7]]).all()
    assert torch.isneginf(logits[1, [0, 1, 2, 3, 4, 6, 7]]).all()
    assert model._last_ming_next_token_ids is None


def test_ming_compute_logits_falls_back_to_dummy_token_id():
    model = _make_ming_logits_model()

    logits = MingLLMModel.compute_logits(model, torch.zeros((1, 4)), SimpleNamespace())
    assert logits is not None
    assert logits.shape == (1, 8)
    assert logits[0, 7].item() == 0.0
    assert torch.isneginf(logits[0, [0, 1, 2, 3, 4, 5, 6]]).all()


def test_ming_forward_non_decode_return_clears_cached_forced_next_token_ids():
    class FakeBackbone:
        # MingLLMModel.forward calls the backbone positionally
        # (input_ids, positions, intermediate_tensors, inputs_embeds) so the
        # same signature works for both Qwen2Model (``positions``) and
        # BailingMoeModel (``position_ids``).
        def __call__(self, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs):
            return inputs_embeds

    model = _make_ming_logits_model()
    model.model = FakeBackbone()
    model._last_ming_next_token_ids = [2]

    output = MingLLMModel.forward(
        model,
        input_ids=torch.tensor([1]),
        positions=torch.tensor([0]),
        inputs_embeds=torch.zeros((1, 4)),
        model_intermediate_buffer=[],
    )

    assert isinstance(output, OmniOutput)
    assert output.multimodal_outputs is None
    assert model._last_ming_next_token_ids is None


def test_ming_compute_logits_rejects_forced_token_batch_mismatch():
    model = _make_ming_logits_model()
    model._last_ming_next_token_ids = [2]

    with pytest.raises(RuntimeError, match="batch mismatch"):
        MingLLMModel.compute_logits(model, torch.zeros((2, 4)), SimpleNamespace())


def test_ming_compute_logits_text_mode_delegates_to_backbone():
    class FakeBackbone:
        def __init__(self):
            self.hidden_states = None

        def compute_logits(self, hidden_states):
            self.hidden_states = hidden_states
            return torch.ones((hidden_states.shape[0], 3))

    model = _make_ming_logits_model(vocab_size=3)
    model._last_text_mode = True
    model.model = FakeBackbone()
    hidden_states = torch.zeros((2, 4))

    logits = MingLLMModel.compute_logits(model, hidden_states, SimpleNamespace())

    assert torch.equal(model.model.hidden_states, hidden_states)
    assert torch.equal(logits, torch.ones((2, 3)))


def test_cfm_solver_accepts_precomputed_per_step_noise():
    y0 = torch.zeros((1, 1, 1))
    timesteps = torch.tensor([0.0, 0.5, 1.0])
    noise = torch.tensor([[[[2.0]]], [[[99.0]]]])

    solution = Solver(
        lambda _timestep, state: torch.zeros_like(state),
        y0,
        sigma=1.0,
        temperature=1.0,
        noise=noise,
    ).integrate(timesteps)

    assert torch.allclose(solution[-1], torch.full_like(y0, 2.0 * (0.5**0.5)))


@torch.inference_mode()
def test_seeded_voice_clone_prefill_uses_request_generator():
    cfg = MingTTSConfig(patch_size=1, history_patch_size=4, latent_dim=2, llm_hidden_size=2, sample_rate=SAMPLE_RATE)
    vae = SimpleNamespace(config=SimpleNamespace(enc_kwargs={"input_dim": 882}, patch_size=-1), encoder=True)
    vae.encode_latent = lambda *args, **kwargs: AudioVAE.encode_latent(vae, *args, **kwargs)
    llm = SimpleNamespace(
        ming_config=cfg,
        fm_dtype=torch.float32,
        _dense_single_frame=True,
        _request_generators={},
        _generator_key=MingLLMModel._generator_key,
        linear_proj_audio=lambda patches: patches,
    )
    llm._get_request_generator = lambda info, dev: MingLLMModel._get_request_generator(llm, info, dev)
    wrapper = SimpleNamespace(
        ming_config=cfg,
        model=llm,
        _speaker_cache=None,
        _prompt_encoder=vae,
        _prompt_encoder_forward=lambda _enc, wav: torch.zeros((1, wav.shape[-1] // 882, 4)),
    )
    ids = torch.tensor([1, cfg.audio_start_token_id] + [cfg.audio_dummy_token_id] * 4)

    def _clone(req_id: str, seed: int, global_seed: int):
        torch.manual_seed(global_seed)
        info = {"req_id": req_id, "prompt_waveform": torch.zeros((1, 3528)), "tts_local_seed": seed}
        _, embeds, update = MingTTSForConditionalGeneration._prefill_preprocess(
            wrapper, ids, torch.zeros((6, 2)), **info
        )
        return embeds, update[KEY_LATENT_HISTORY]

    embeds_1, history_1 = _clone("clone-1", seed=42, global_seed=1)
    embeds_2, history_2 = _clone("clone-2", seed=42, global_seed=9999)
    _, history_other = _clone("clone-3", seed=43, global_seed=1)
    assert torch.equal(embeds_1, embeds_2) and torch.equal(history_1, history_2)
    assert not torch.equal(history_1, history_other)
