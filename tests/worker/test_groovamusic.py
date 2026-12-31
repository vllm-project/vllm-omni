# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""GroovaMusic checkpoint, serving and streaming lifecycle regressions."""

import json
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.models.groovamusic.model_state import AudioSnapshot, LatentRing
from vllm_omni.model_executor.models.groovamusic.vae import Decode, MsVAE, WindowDecoder

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_mixed_graph_pads_tokens_but_flow_only_receives_real_requests():
    from unittest.mock import Mock

    from vllm_omni.model_executor.models.groovamusic.model import GroovaMusicForConditionalGeneration

    model = GroovaMusicForConditionalGeneration.__new__(GroovaMusicForConditionalGeneration)
    torch.nn.Module.__init__(model)
    model.capture_phase = None
    model.full_metadata = True
    model.max_requests = 4
    model.prefill_buckets = (8,)
    hidden = torch.arange(8).view(8, 1).float()
    static = (torch.empty_like(hidden), torch.empty(8, dtype=torch.long), torch.ones(8, 1, dtype=torch.bool))
    model.graphs = {("audio", 8): (Mock(), static, (hidden, hidden + 10)), ("abc", 8): Mock()}
    request = model.get_runner_assisted_full_attention_metadata_request(
        num_reqs=2, num_scheduled_tokens=[1, 3], num_computed_tokens=[5, 0], num_prompt_tokens=[5, 3]
    )
    assert (request.num_reqs_padded, request.num_tokens_padded) == (4, 8)
    state = Mock(feedback=hidden, history=hidden, history_valid=hidden.bool())
    state.flow_noise.return_value = (None, None)
    batch = SimpleNamespace(
        abc=False,
        state=state,
        slots=torch.tensor([2, 0]),
        row_indices=torch.tensor([0, 1, 1, 1]),
        decode_mask=torch.tensor([[True], [False], [False], [False]]),
        last=torch.tensor([0, 3]),
    )
    model.embed_input_ids = lambda ids: ids[:, None].float()

    def replay_flow(*args):
        # A later graph in the same pool may reuse the LM output storage.
        hidden.fill_(-1)
        return None, None, None

    model._flow = Mock(side_effect=replay_flow)
    result = model(torch.arange(8), torch.arange(8), groova_batch=batch)
    model.graphs["audio", 8][0].replay.assert_called_once()
    assert static[0].flatten().tolist() == [2, 1, 2, 3, 0, 0, 0, 0]
    torch.testing.assert_close(result, torch.arange(4).float().view(4, 1))
    h, acoustic = model._flow.call_args.args[:2]
    assert h.flatten().tolist() == [0, 3]
    assert acoustic.flatten().tolist() == [10, 13]


def test_audio_feedback_survives_in_place_base_lm():
    """Keep the previous patch for decode rows and zero feedback for prompt rows."""
    from unittest.mock import Mock

    from vllm_omni.model_executor.models.groovamusic.model import GroovaMusicForConditionalGeneration

    model = Mock(residual_no_rope=False)
    model._base.side_effect = lambda x, positions: x.fill_(99)
    model.fsq_layer = torch.nn.Identity()
    model.residual.return_value = torch.zeros(2, 1)
    rows = torch.arange(2)
    GroovaMusicForConditionalGeneration._audio_lm(
        model, torch.tensor([[3.0], [7.0]]), rows, torch.tensor([[False], [True]])
    )
    fused = model.fusion_concat_proj.call_args.args[0]
    torch.testing.assert_close(fused[:, -1], torch.tensor([0.0, 7.0]))


class FrameDecoder:
    """Make the final sample depend on right context so an overrun is observable."""

    decode_chunk_size = 1
    msvae_dtype = torch.float32

    def _synthesize(self, x):
        x = x.transpose(1, 2).clone()
        x[:, :, :-1] += x[:, :, 1:].clone()
        return x


def _step(ring, decoder, offset, ended=False, valid=True):
    step = ring.append(torch.arange(offset, offset + 4).float()[:, None])
    pending = decoder.submit([Decode(0, ring, w) for w in step.regular])
    return AudioSnapshot(decoder, [(ring, step)], torch.tensor([[valid], [ended]]), pending)


@pytest.mark.parametrize("end", [296, 300, 804], ids=["speculative-crossing", "stop-on-window", "ring-wrap"])
def test_stop_snapshot_never_reads_next_patch_or_loses_overlap(end):
    ring = LatentRing(torch.empty(368, 1))
    decoder = WindowDecoder(FrameDecoder(), torch.device("cpu"), 2)
    chunks = []
    for start in range(0, end, 4):
        out = _step(ring, decoder, start, start + 4 == end)
        if start + 4 == end:
            stale = _step(ring, decoder, end, valid=False)
        pcm = out.get_output()[0]
        if pcm:
            chunks.append(pcm["model_outputs"])
    assert stale.get_output() == [None]
    expected = decoder.decoder._synthesize(torch.arange(end).float().view(1, end, 1))
    torch.testing.assert_close(torch.cat(chunks, -1), expected[0])
    assert ring.generated_frames == ring.submitted_frames == ring.consumed_frames == end


def test_cancelled_tail_cannot_read_reused_slot():
    storage = torch.empty(368, 1)
    decoder = WindowDecoder(FrameDecoder(), torch.device("cpu"), 2)
    old = LatentRing(storage)
    late = _step(old, decoder, 0, ended=True)
    old.cancel()
    new = LatentRing(storage)
    fresh = _step(new, decoder, 100, ended=True)
    assert late.get_output() == [None]
    assert fresh.get_output()[0]["model_outputs"].tolist() == [[201, 203, 205, 103]]


def test_alternation_preserves_running_slots_and_waiting_order(monkeypatch):
    from unittest.mock import Mock

    from vllm.v1.core.sched.request_queue import FCFSRequestQueue

    from vllm_omni.model_executor.models.groovamusic.scheduler import GroovaMusicScheduler, OmniARAsyncScheduler

    scheduler = object.__new__(GroovaMusicScheduler)

    def req(phase):
        return Mock(sampling_params=Mock(extra_args={"groova_phase": phase}))

    a, m, next_a, next_m = req("abc"), req("audio"), req("abc"), req("audio")
    scheduler.running = [a, m]
    scheduler.waiting = FCFSRequestQueue([next_m, next_a])
    scheduler.kv_holding_waiting = FCFSRequestQueue()
    scheduler.async_kv_waiting = FCFSRequestQueue()
    scheduler.max_num_active_reqs = 2
    monkeypatch.setattr(scheduler, "_drop_aborted_queued_requests", lambda: None)

    def select(self, throttle):
        assert self.max_num_active_reqs == 1
        return [*self.running, *self.waiting]

    monkeypatch.setattr(OmniARAsyncScheduler, "schedule", select)
    assert scheduler.schedule() == [a, next_a]
    assert scheduler.schedule() == [m, next_m]
    assert set(scheduler.running) == {m, a}
    assert scheduler.max_num_active_reqs == 2


@pytest.fixture
def producer_checkpoint(tmp_path):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    root = tmp_path / "groova"
    root.mkdir()
    (tmp_path / "config.json").write_text('{"model_type": "groovamusic"}')
    producer = {
        "model_type": "qwen2",
        "max_length": 256,
        "lm_config": {"hidden_size": 64, "num_attention_heads": 4, "num_key_value_heads": 2},
        "encoder_config": {"num_layers": 2},
        "dit_config": {"cfm_config": {"history_noise_enabled": True}},
        "abc_enabled": True,
        "abc_max_tokens": 32,
    }
    (root / "config.json").write_text(json.dumps(producer))
    Tokenizer(WordLevel({"style": 0, "lyrics": 1})).save(str(root / "tokenizer.json"))
    ids = dict(
        style_start_token=11,
        style_end_token=12,
        lyrics_start_token=13,
        lyrics_end_token=14,
        abc_start_token=15,
        abc_end_token=16,
        audio_start_token=17,
    )
    (root / "tokenizer_config.json").write_text(json.dumps({"groova_special_tokens": ids}))
    return tmp_path


def test_producer_config_survives_round_trip_without_checkpoint(producer_checkpoint):
    from transformers import AutoConfig, LlamaConfig

    from vllm_omni.transformers_utils.configs.groovamusic import GroovaMusicConfig

    config = AutoConfig.from_pretrained(producer_checkpoint)
    exported = producer_checkpoint / "exported"
    config.save_pretrained(exported)
    restored = GroovaMusicConfig.from_pretrained(exported)
    assert isinstance(restored.lm_config, LlamaConfig)
    assert restored.max_position_embeddings == restored.lm_config.max_position_embeddings == 256
    assert restored.head_dim == restored.lm_config.head_dim == 16
    assert restored.lm_config.qkv_bias and not restored.lm_config.attention_bias
    assert restored.encoder_config.num_layers == 2
    assert restored.dit_config.cfm_config.history_noise_enabled


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({}, None),
        ({"instructions": "  "}, "requires instructions"),
        ({"input": " "}, "requires instructions"),
        ({"extra_params": {"cot": 1}}, "boolean"),
        ({"extra_params": {"abc": "score"}}, "boolean"),
        ({"ref_audio": "audio.wav"}, "reference audio"),
        ({"speaker_embedding": [0.5]}, "speaker embeddings"),
        ({"max_new_tokens": 10}, "at least 11"),
        ({"max_new_tokens": 2501}, "cannot exceed 2500"),
    ],
)
def test_groovamusic_request_contract(overrides, error):
    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
    from vllm_omni.entrypoints.openai.tts_adapters.groovamusic import GroovaMusicAdapter

    request = OpenAICreateSpeechRequest(**({"input": "lyrics", "instructions": "style"} | overrides))
    result = GroovaMusicAdapter(SimpleNamespace()).validate(request)
    if error is None:
        assert result is None
    else:
        assert error in result


@pytest.mark.asyncio
@pytest.mark.parametrize(("seed", "isolate"), [(None, False), (0, False), (42, True)])
async def test_abc_planning_preserves_seed_isolation_and_audio_boundaries(seed, isolate, producer_checkpoint):
    from transformers import AutoConfig
    from vllm.sampling_params import RequestOutputKind, SamplingParams

    from vllm_omni.core.sched.seeded_isolation import request_is_seeded
    from vllm_omni.entrypoints.openai.protocol.audio import OpenAICreateSpeechRequest
    from vllm_omni.entrypoints.openai.tts_adapters.groovamusic import GroovaMusicAdapter

    async def generate(**kwargs):
        assert kwargs["prompt"]["prompt_token_ids"] == [11, 0, 12, 13, 1, 14, 15]
        plan = kwargs["sampling_params_list"][0]
        assert plan.max_tokens == 32
        assert plan.stop_token_ids == [16]
        assert plan.output_kind == RequestOutputKind.FINAL_ONLY
        assert plan.seed == (42 if seed is None else seed)
        assert plan.extra_args["groova_phase"] == "abc"
        assert request_is_seeded(plan) is isolate
        yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=[1, 9, 16])])

    config = AutoConfig.from_pretrained(producer_checkpoint)
    engine = SimpleNamespace(
        model_config=SimpleNamespace(model="inclusionAI/GroovaMusic", max_model_len=8192, hf_config=config),
        stage_configs=[SimpleNamespace(model_config=SimpleNamespace(model=str(producer_checkpoint)))],
        generate=generate,
    )
    adapter = GroovaMusicAdapter(SimpleNamespace(engine_client=engine))
    await adapter.warmup()
    (producer_checkpoint / "groova" / "tokenizer.json").unlink()
    request = OpenAICreateSpeechRequest(
        input="lyrics",
        instructions="style",
        extra_params={"cot": True},
        seed=seed,
        seeded_isolation=isolate,
        max_new_tokens=12,
        stream_format="audio",
        response_format="pcm",
    )
    prepared = await adapter.build(request, [], False)
    assert prepared.prompt["prompt_token_ids"] == [11, 0, 12, 13, 1, 14, 15, 1, 9, 16, 17]
    # The same request must respect the serving layer's choice of output policy.
    for kind in (RequestOutputKind.DELTA, RequestOutputKind.FINAL_ONLY, RequestOutputKind.CUMULATIVE):
        audio = adapter.apply_sampling_overrides([SamplingParams(output_kind=kind)], request)[0]
        assert audio.stop_token_ids == [1]
        assert audio.output_kind == kind


@torch.inference_mode()
def test_encoder_checkpoint_preserves_bidirectional_feedback():
    """The feedback token must see the rest of the patch even after QKV packing."""
    from transformers import Qwen2Config, Qwen2Model

    from vllm_omni.model_executor.models.groovamusic.acoustic import AudioEncoder, Weights

    config = Qwen2Config(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        vocab_size=1,
        rope_theta=10000.0,
        rms_norm_eps=1e-6,
    )
    encoder = Qwen2Model(config).eval()
    del encoder.embed_tokens
    projection = torch.nn.Linear(8, 16)
    cls = torch.randn(1, 1, 1, 16)
    state = {"feat_encoder.encoder." + k: v for k, v in encoder.state_dict().items()}
    state.update({"feat_encoder.in_proj." + k: v for k, v in projection.state_dict().items()})
    state["feat_encoder.special_token"] = cls
    cfg = SimpleNamespace(patch_size=4, encoder_config=SimpleNamespace(hidden_dim=16, num_heads=2, num_layers=1))
    native = AudioEncoder(Weights(state, "cpu", torch.float32), cfg)
    assert not state
    patch = torch.randn(2, 4, 8)
    tokens = torch.cat((cls[:, 0].expand(2, -1, -1), projection(patch)), 1)
    ref = encoder(inputs_embeds=tokens, attention_mask=torch.zeros(2, 1, 5, 5), use_cache=False)
    torch.testing.assert_close(native(patch), ref.last_hidden_state[:, 0], atol=1e-5, rtol=1e-5)


@torch.inference_mode()
def test_msvae_loads_stereo_filters_and_folds_weight_norm(tmp_path):
    """Preserve saved resampling filters and BF16 rounding through FP32 synthesis."""

    from safetensors.torch import save_file

    from vllm_omni.model_executor.models.common.alias_free_activation import AliasFreeActivation1d

    config = dict(
        num_mels=64,
        upsample_rates=[40, 48],
        upsample_kernel_sizes=[80, 96],
        upsample_initial_channel=8,
        activation="snakebeta",
        resblock="1",
        snake_logscale=True,
        resblock_kernel_sizes=[3],
        resblock_dilation_sizes=[[1]],
    )
    (tmp_path / "bigvgan_v2_48khz_25hz_base_vae64.json").write_text(json.dumps(config))
    decoder = MsVAE(config)
    state = {"module.decoder." + k: v for k, v in decoder.state_dict().items()}
    for name, layer in decoder.named_modules():
        if isinstance(layer, AliasFreeActivation1d):
            layer.downsample.filter.mul_(0.8)
            state[f"module.decoder.{name}.upsample.filter"] = layer.upsample.filter
            state[f"module.decoder.{name}.downsample.lowpass.filter"] = layer.downsample.filter
    save_file(state, tmp_path / "model.safetensors")
    loaded = MsVAE.from_checkpoint(tmp_path, torch.bfloat16, "cpu")
    assert not any("parametrizations" in key for key in loaded.state_dict())
    frames = torch.randn(2, 1, 64)
    pcm = loaded._synthesize(frames)
    assert pcm.shape == (2, 2, 1920)
    torch.testing.assert_close(pcm, decoder.bfloat16().float()._synthesize(frames))
