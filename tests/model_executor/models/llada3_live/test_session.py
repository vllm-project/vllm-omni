# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import re
from datetime import datetime, timezone
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from transformers import AutoConfig

from vllm_omni.model_executor.models.llada3_live.protocol import DuplexProtocol
from vllm_omni.model_executor.models.llada3_live.session import ThinkerSession
from vllm_omni.model_executor.models.llada3_live.stream import stream_thinker

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class Tokenizer:
    vocab = dict(
        zip(
            "<|im_start|> <|im_end|> <|audio_start|> <|audio_pad|> <|audio_end|> <silence> <listen> <response> <backchannel> <|turn_eos|> <delegation> </delegation> <|喜悦|>".split(),
            range(128, 141),
            strict=True,
        )
    )
    all_special_ids = list(vocab.values())
    eos_token_id = 129

    def encode(self, text, add_special_tokens=False):
        return [self.vocab[p] if p in self.vocab else ord(p) % 128 for p in re.findall(r"<[^>]+>|.", text, re.S)]

    def decode(self, ids, skip_special_tokens=False):
        return "".join(map(chr, ids))

    def get_vocab(self):
        return self.vocab


@pytest.fixture
def config():
    return AutoConfig.for_model(
        "llada3_live",
        audio_token_id=131,
        thinker_config=dict(
            audio_token_id=131,
            tie_word_embeddings=False,
            text_config=dict(
                vocab_size=152,
                hidden_size=16,
                num_hidden_layers=2,
                num_attention_heads=2,
                head_dim=8,
                layer_group_size=2,
                first_k_dense_replace=2,
                intermediate_size=32,
                q_lora_rank=8,
                kv_lora_rank=8,
                qk_head_dim=8,
                qk_nope_head_dim=4,
                qk_rope_head_dim=4,
                v_head_dim=8,
                rope_theta=10000,
                rms_norm_eps=1e-6,
                short_conv_kernel_size=4,
                kda_lower_bound=-5,
                max_position_embeddings=1024,
                mask_token_id=145,
                pad_token_id=0,
                eos_token_id=129,
                tie_word_embeddings=False,
                self_spec_config=dict(block_size=8, valid_vocab_size=146),
            ),
            audio_config=dict(
                d_model=8,
                downsample_hidden_size=4,
                num_mel_bins=8,
                n_window=50,
                n_window_infer=800,
                encoder_layers=1,
                encoder_attention_heads=2,
                encoder_ffn_dim=16,
                adapter_hidden_dim=8,
                adapter_output_dim=16,
            ),
        ),
        duplex=dict(
            audio_left_context_chunks=8,
            system_prompt="hello",
            feature_extractor={"feature_size": 8},
            protocol=dict(
                format="chatml_duplex_imend_400ms5_strict_v2",
                chunk_ms=400,
                max_text_tokens=5,
                ids=dict(silence=133, listen=134, response=135, backchannel=136, turn_eos=137, im_end=129),
            ),
        ),
    )


def test_framing(config):
    p = DuplexProtocol(Tokenizer(), config)
    now = datetime(2026, 12, 30, 18, tzinfo=timezone.utc)
    stamp = "当前日期（北京时间）：2026年12月31日，星期四。"
    assert p.system("hello", now) == Tokenizer().encode(f"<|im_start|>system\nhello\n\n{stamp}<|im_end|>\n")
    first, i = p.chunk(True)
    assert first[i : i + 6] == [131] * 5 + [132]
    assert p.chunk(False, "x") == ([10] + first[: i + 6] + [10, 120] + first[i + 6 :], i + 1)
    with pytest.raises(ValueError, match="boundary"):
        p.chunk(False, "<|im_end|>")


def test_private_tasks(config):
    p = DuplexProtocol(Tokenizer(), config)
    d = p.parse([135, 140, 65, 138, 66, 129])
    assert d.speech_ids == (65,) and d.attributes == ("喜悦",) and not d.delegations
    d = p.parse([135, 67, 139, 137, 129])
    assert d.delegations == ("BC",) and not d.speech_ids and d.turn_eos
    p.parse([135, 138, 65, 129])
    p.parse([134, 129])
    with pytest.raises(ValueError):
        p.parse([135, 139, 129])


@pytest.mark.parametrize(
    "output", [[135, 65], [134, 65, 129], [135, 138, 65, 137, 129], [135, 65, 137, 66, 129], [135, 138, 138, 129]]
)
def test_bad_block_closes_session(config, output):
    s = ThinkerSession(config, Tokenizer())
    s.append(np.zeros(6400))
    with pytest.raises(ValueError):
        s.commit(output)
    assert s.closed and not s.audio and not s.tokens


def test_bad_input_does_not_advance(config):
    s = ThinkerSession(config, Tokenizer())
    for wave in (np.zeros(6399), np.full(6400, np.nan)):
        with pytest.raises(ValueError):
            s.append(wave)
    with pytest.raises(ValueError, match="exhausted"):
        s.append(np.zeros(6400), "a" * 1024)
    assert not s.audio and not s.pending
    s.append(np.zeros(6400))
    with pytest.raises(ValueError, match="cache"):
        s.commit([134, 129], cache_length=0)
    assert s.closed


@pytest.mark.asyncio
async def test_segment_deltas(config):
    session = ThinkerSession(config, Tokenizer())

    async def chunks():
        for _ in range(2):
            yield np.zeros(6400), ""

    async def generate(prompt, request_id, sampling_params_list):
        assert sampling_params_list[0].max_tokens == 13
        async for item in prompt:
            ids = item.prompt["prompt_token_ids"]
            assert ids[0] == (129 if session.audio else 128)
            for delta in ([135], [65, 137, 129]):
                yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=delta, finish_reason=None)])

    results = [d async for d in stream_thinker(SimpleNamespace(generate=generate), "a", session, chunks())]
    assert [d.speech_ids for d in results] == [(65,), (65,)]
    assert session.closed


def test_scheduler_retains_one_terminator(config):
    from vllm.sampling_params import SamplingParams
    from vllm.v1.core.sched.scheduler import Scheduler

    from vllm_omni.core.sched.streaming_session import StreamingUpdateFence, extend_streaming_session_upstream
    from vllm_omni.request import OmniRequest, OmniStreamingUpdate

    s = ThinkerSession(config, Tokenizer())
    scheduler = SimpleNamespace(
        num_sampled_tokens_per_step=1,
        max_model_len=1024,
        hash_block_size=16,
        collect_stats=False,
        _refresh_queued_workload=lambda req: None,
        _streaming_update_overflows=lambda req, update: False,
    )
    request = None
    for ids in ([134, 129], [135, 65, 129], [136, 66, 137, 129]):
        chunk = s.append(np.zeros(6400))
        prompt = s.streaming_prompt()
        new = OmniRequest(
            request_id="r", sampling_params=SamplingParams(max_tokens=13), pooling_params=None, resumable=True, **prompt
        )
        if request is None:
            request = new
        else:
            update = OmniStreamingUpdate.from_request(new)
            fence = StreamingUpdateFence("r", None, None, list(request.output_token_ids), 129, (None, None))
            assert extend_streaming_session_upstream(
                scheduler,
                request,
                update,
                fence,
                lambda req, upd: Scheduler._update_request_as_session(scheduler, req, upd),
            )
        assert request.prompt_token_ids == s.tokens + chunk.ids
        assert request.num_prompt_tokens == request.model_intermediate_buffer["llada_audio"]["prompt_length"]
        request.append_output_token_ids(list(ids))
        request.num_computed_tokens = request.num_tokens - 1
        s.commit(list(ids), cache_length=request.num_tokens)


@torch.inference_mode()
def test_hf_continuous_parity(config):
    """Optional: put the official LLaDA3.0-Live/hf checkout on PYTHONPATH.

    Force only the reference head to emit valid blocks. Independently recompute
    the native prompt with the same tiny KDA + MLA weights and compare every
    recurrent tensor, convolution history and KV tensor after each block.
    """
    hf = pytest.importorskip("llada_live_thinker")
    from vllm_omni.model_executor.models.llada3_live.audio import AudioEncoder, AudioProjector
    from vllm_omni.model_executor.models.llada3_live.session import apply_audio

    hf_cfg = hf.LLaDA3LiveConfig(thinker_config=config.thinker_config, duplex=config.duplex, tie_word_embeddings=False)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(3)
        model = hf.LLaDA3LiveForConditionalGeneration(hf_cfg).eval()
        encoder = AudioEncoder(config.audio_config).eval()
        projector = AudioProjector(config.audio_config).eval()
    encoder.load_state_dict(model.thinker.audio_encoder.state_dict())
    projector.load_state_dict(model.thinker.multi_modal_projector.state_dict())
    s = ThinkerSession(config, Tokenizer())
    reference = model.new_duplex_session(Tokenizer(), mode="ar", capacity=1024)
    cache = model.new_cache(1024)
    deferred = model.new_cache(1024)
    rng = np.random.default_rng(7)
    for seq in range(11):
        wave = rng.normal(0, 0.1, 6400).astype(np.float32)
        feedback = "result" if seq == 2 else ""
        s.append(wave, feedback)
        prompt = s.streaming_prompt()
        audio = prompt["model_intermediate_buffer"]["llada_audio"]
        assert len(audio["mel"]) == min(seq + 1, 9)
        block = ([134, 129], [135, 140, 65, 129], [135, 66, 137, 129], [136, 67, 137, 129])[seq % 4]
        tokens = iter([*block, 129])

        raw_logits = []

        def force(module, inputs, logits):
            raw_logits.append(logits[-1].clone())
            logits.zero_()
            logits[..., next(tokens)] = 1

        with model.get_output_embeddings().register_forward_hook(force):
            expected = reference.step(wave, prefix=feedback)
        ids = prompt["prompt_token_ids"][int(seq > 0) :]
        embeds = model.get_input_embeddings()(torch.tensor(ids))
        split = audio["offset"] - cache.length + 2
        full = apply_audio(encoder, projector, embeds, audio, cache.length)
        parts = [
            apply_audio(encoder, projector, embeds[:split], audio, cache.length),
            apply_audio(encoder, projector, embeds[split:], audio, cache.length + split),
        ]
        torch.testing.assert_close(torch.cat(parts), full)
        scores = model(inputs_embeds=full[None], past_key_values=cache, logits_to_keep=1).logits
        for i, token in enumerate(block):
            # Compare scores before the reference hook forces a valid block.
            torch.testing.assert_close(scores[0, -1], raw_logits[i], rtol=1e-4, atol=1e-5)
            assert scores[0, -1].argmax() == raw_logits[i].argmax()
            if i == len(block) - 1:
                before_end = cache.layers
            scores = model(input_ids=torch.tensor([[token]]), past_key_values=cache, logits_to_keep=1).logits
        # The scheduler processes the prior im_end with the next prompt.
        # Keep it uncomputed on this path until that prompt arrives.
        resumed = model.get_input_embeddings()(torch.tensor(prompt["prompt_token_ids"]))
        resumed = apply_audio(encoder, projector, resumed, audio, deferred.length)
        model(inputs_embeds=resumed[None], past_key_values=deferred, logits_to_keep=1)
        for token in block[:-1]:
            model(input_ids=torch.tensor([[token]]), past_key_values=deferred, logits_to_keep=1)
        assert deferred.length == reference.cache.length - 1
        torch.testing.assert_close(deferred.layers, before_end, rtol=1e-4, atol=1e-5)
        decision = s.commit(block, cache_length=cache.length)
        assert expected["token_ids"] == block
        assert expected["state"] == decision.state
        assert expected["text_token_ids"] == list(decision.speech_ids)
        assert expected["attributes"] == list(decision.attributes)
        assert expected["cache_tokens"] == cache.length == len(s.tokens)
        torch.testing.assert_close(cache.layers, reference.cache.layers, rtol=1e-4, atol=1e-5)


def test_native_stage(config, monkeypatch):
    from vllm_omni.config.pipeline_registry import OMNI_PIPELINES
    from vllm_omni.model_executor.models.llada3_live import thinker
    from vllm_omni.model_executor.models.registry import OmniModelRegistry

    arch = OMNI_PIPELINES["llada3_live"].stages[0].model_arch
    cls = OmniModelRegistry._try_load_model_cls(arch)
    assert cls is thinker.LLaDA3LiveForConditionalGeneration
    assert config.get_text_config().model_type == "bailing_hybrid"

    class Decoder(torch.nn.Module):
        def __init__(self, *, vllm_config, prefix):
            super().__init__()
            self.embedding = torch.nn.Embedding(vllm_config.vocab_size, vllm_config.hidden_size)
            self.make_empty_intermediate_tensors = None

        def embed_input_ids(self, ids):
            return self.embedding(ids)

        def compute_logits(self, hidden_states):
            return hidden_states

    monkeypatch.setattr(thinker, "BailingMoeV3ForCausalLM", Decoder)
    cfg = SimpleNamespace(
        additional_config={},
        model_config=SimpleNamespace(hf_config=config),
        with_hf_config=lambda text, architectures: text,
    )
    model = cls(vllm_config=cfg)
    weight = torch.ones_like(model.audio_encoder.conv1.weight)
    loaded = model.load_weights(
        [
            ("thinker.audio_encoder.conv1.weight", weight),
            ("thinker.language_model.model.layers.0.attention.q_conv1d_right.weight", torch.ones(1)),
        ]
    )
    assert loaded == {"audio_encoder.conv1.weight"}
    torch.testing.assert_close(model.audio_encoder.conv1.weight, weight)
    scores = model.compute_logits(torch.zeros(1, 152))
    assert torch.isneginf(scores[:, 145:]).all() and torch.isfinite(scores[:, :145]).all()
    s = ThinkerSession(config, Tokenizer())
    s.append(np.zeros(6400))
    prompt = s.streaming_prompt()
    ids = torch.tensor(prompt["prompt_token_ids"])
    buf = prompt["model_intermediate_buffer"]
    _, embeds, _ = model.preprocess(
        ids, _omni_is_prefill=True, _omni_prompt_len=len(ids), _omni_num_computed_tokens=0, **buf
    )
    changed = (model.embed_input_ids(ids) != embeds).any(dim=1)
    assert torch.equal(changed, ids == 131)
    assert isinstance(buf["llada_audio"]["mel"][0][0][0], float)
    _, wire_embeds, _ = model.preprocess(
        ids, _omni_is_prefill=True, _omni_prompt_len=len(ids), _omni_num_computed_tokens=0, **buf
    )
    torch.testing.assert_close(wire_embeds, embeds)
    _, _, updates = model.preprocess(
        ids, _omni_is_prefill=True, _omni_prompt_len=len(ids) - 1, _omni_num_computed_tokens=0, **buf
    )
    assert "im_end" in updates["request_error"]


def test_left8_session_isolation(config):
    first, second = (ThinkerSession(config, Tokenizer()) for _ in range(2))
    history = []
    for i in range(11):
        wave = np.random.default_rng(i).normal(size=6400)
        history.append(first.append(wave).mel)
        buf = first.streaming_prompt()["model_intermediate_buffer"]["llada_audio"]
        torch.testing.assert_close(torch.tensor(buf["mel"]), torch.stack(history[-9:]))
        first.commit([134, 129])
        if i == 3:
            second.append(np.zeros(6400))
            second.commit([135, 138, 65, 129])
    assert len(second.audio) == 1
    assert len(first.audio) == 8
    first.close()
    second.append(np.zeros(6400))
    assert second.commit([135, 66, 139, 129]).delegations == ("AB",)


def test_deploy_contract():
    from vllm_omni.config.omni_config import VllmOmniConfig
    from vllm_omni.config.pipeline_registry import resolve_pipeline_config
    from vllm_omni.model_executor.models.llada3_live.protocol import MAX_OUTPUT

    pipeline = resolve_pipeline_config("llada3_live")
    assert pipeline.stages[0].recompute_preemption == "fail"
    (stage,) = VllmOmniConfig.from_pipeline_config(pipeline).stage_configs
    assert stage.cache_config.enable_prefix_caching is False
    assert stage.scheduler_config.async_scheduling is False
    assert stage.model_config.default_sampling_params["max_tokens"] == MAX_OUTPUT
    assert stage.model_config.default_sampling_params["detokenize"] is False


@pytest.mark.asyncio
async def test_early_close_releases_request(config):
    session = ThinkerSession(config, Tokenizer())
    released = []

    async def chunks():
        yield np.zeros(6400), ""

    async def generate(prompt, request_id, sampling_params_list):
        await anext(prompt)
        try:
            yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=[134, 129], finish_reason="stop")])
        finally:
            released.append(request_id)
            await prompt.aclose()

    decisions = stream_thinker(SimpleNamespace(generate=generate), "cancel", session, chunks())
    assert (await anext(decisions)).state == "listen"
    await decisions.aclose()
    assert session.closed and released == ["cancel"]


@pytest.mark.asyncio
async def test_plugin_queued_audio(config, monkeypatch):
    from vllm_omni.engine.duplex.config import DuplexSessionConfig
    from vllm_omni.engine.duplex.contracts import DuplexFence
    from vllm_omni.engine.duplex.plugin import load_duplex_plugin
    from vllm_omni.model_executor.models.llada3_live.pipeline import LLADA3_LIVE_PIPELINE

    plugin = load_duplex_plugin(LLADA3_LIVE_PIPELINE.duplex_plugin, lambda *args: None)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *args, **kwargs: Tokenizer())
    runtime = await plugin.prepare_runtime_config(
        DuplexSessionConfig(), model_config=SimpleNamespace(hf_config=config, tokenizer="local")
    )
    assert plugin.capabilities(max_sessions=1).default_output_modalities == ("text",)
    assert plugin.create_session_state().audio_buffer is not None
    plane = plugin.data_plane
    plane.begin_request("r")
    reference = ThinkerSession(config, Tokenizer())
    for i in range(2):
        prompt = plugin.plan_append(
            request_id="r", fence=DuplexFence("s"), runtime_config=runtime, payload=plugin.silence_unit_payload()
        ).prompt
        plugin.commit_append_plan("r")
        reference.append(np.zeros(6400))
        expected = reference.streaming_prompt()
        assert prompt["prompt_token_ids"] == expected["prompt_token_ids"]
        audio = prompt["model_intermediate_buffer"]["llada_audio"]
        actual = expected["model_intermediate_buffer"]["llada_audio"]
        assert actual["prompt_length"] - audio["offset_from_end"] == actual["offset"]
        assert audio["mel"] == np.asarray(actual["mel"], dtype=np.float32).tobytes()
        reference.commit([134, 129])

    def emit(ids):
        output = SimpleNamespace(request_id="r", outputs=[SimpleNamespace(token_ids=ids)])
        return list(plane.project({"data_plane_outputs": [output]}))

    assert not emit([135, 65, 138])
    assert emit([66, 139, 137, 129])[0]["text"] == "A"
    assert emit([134, 129])[0]["is_listen"]
    plane.close_session("s", active_request_id="r")
    assert not plane.streams


@pytest.mark.asyncio
async def test_talker_stream(config):
    from vllm_omni.model_executor.models.llada3_live.talker import LiveTalker

    session = ThinkerSession(config, Tokenizer())
    blocks = [[135, 140, 65, 129], [135, 66, 137, 129], [136, 67, 138, 68, 139, 129]]

    async def chunks():
        for _ in blocks:
            yield np.zeros(6400), ""

    async def generate(prompt, **kwargs):
        async for _ in prompt:
            yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=next(outputs))])

    outputs = iter(blocks)
    calls = []

    def synthesize(text, **kwargs):
        calls.append(("".join(text), kwargs["instruct"], kwargs["language"]))
        yield np.zeros(1920)

    talker = LiveTalker(SimpleNamespace(synthesize_stream=synthesize), lambda attrs: "".join(attrs))
    result = [event async for event in talker.stream(SimpleNamespace(generate=generate), "r", session, chunks())]
    assert "".join(event.text for event in result) == "ABC"
    assert calls == [("AB", "喜悦", "english"), ("C", "", "english")]
    assert [event.pcm.shape for event in result if event.pcm is not None] == [(1920,), (1920,)]
    assert session.closed and not talker.busy


def test_duplex_profile():
    from tests.helpers.stage_config import get_deploy_config_path
    from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
    from vllm_omni.model_executor.models.llada3_live.pipeline import LLADA3_LIVE_PIPELINE

    deploy = load_deploy_config(get_deploy_config_path("llada3_live_duplex.yaml"))
    assert deploy.session_mode == "duplex" and deploy.duplex_session.max_sessions == 1
    assert deploy.stages[0].max_model_len == 4096
    assert len(merge_pipeline_deploy(LLADA3_LIVE_PIPELINE, deploy)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["interrupt", "failure", "close"])
async def test_talker_lifecycle(config, mode):
    import asyncio
    from contextlib import aclosing
    from threading import Event

    from vllm_omni.model_executor.models.llada3_live.talker import LiveTalker

    session = ThinkerSession(config, Tokenizer())
    started = Event()

    async def chunks():
        yield np.zeros(6400), ""
        assert await asyncio.to_thread(started.wait, 2)
        if mode == "interrupt":
            yield np.zeros(6400), ""
        else:
            await asyncio.Event().wait()

    async def generate(prompt, **kwargs):
        blocks = iter([[135, 65, 129], [134, 129]])
        async for _ in prompt:
            yield SimpleNamespace(outputs=[SimpleNamespace(token_ids=next(blocks))])

    def synthesize(text, **kwargs):
        assert next(text) == "A"
        started.set()
        if mode == "failure":
            raise RuntimeError("synthesis failed")
        if mode == "interrupt":
            assert list(text) == []
        yield np.ones(1920)

    talker = LiveTalker(SimpleNamespace(synthesize_stream=synthesize), lambda attrs: "")
    async with (
        asyncio.timeout(5),
        aclosing(talker.stream(SimpleNamespace(generate=generate), "r", session, chunks())) as stream,
    ):
        assert (await anext(stream)).text == "A"
        if mode == "failure":
            with pytest.raises(RuntimeError, match="synthesis failed"):
                await anext(stream)
        elif mode == "interrupt":
            assert [(event.state, event.epoch) async for event in stream] == [("listen", 1)]
        else:
            assert (await anext(stream)).pcm.shape == (1920,)
    assert session.closed and not talker.busy


def test_native_talker_pending_and_interrupt(monkeypatch):
    from vllm_omni.model_executor.models.llada3_live import stage1

    monkeypatch.setattr(stage1, "step_batch", lambda streams: [s.step() for s in streams])
    from vllm_omni.model_executor.models.llada3_live.stage1 import LLaDA3LiveTalkerStage

    stage = LLaDA3LiveTalkerStage(
        vllm_config=SimpleNamespace(
            additional_config={},
            model_config=SimpleNamespace(model="/test/thinker", hf_config=None),
            scheduler_config=SimpleNamespace(max_num_seqs=4),
            device_config=SimpleNamespace(device="cpu"),
        )
    )
    calls = []

    class Decoder:
        def __init__(self, language, instruct):
            calls.append([])
            self.frames = []
            self.finished = False

        def append(self, text, end):
            calls[-1].append(text)
            self.frames.append(torch.ones(1920))
            if end:
                self.frames.append(torch.zeros(1920))
                self.finished = True

        def step(self):
            return self.frames.pop(0) if self.frames else None

    stage.model = SimpleNamespace(begin=Decoder)

    def step(text, end=False, interrupt=False):
        unit = dict(text=text, end=end, interrupt=interrupt, epoch=int(interrupt), attributes=[])
        return stage(request_ids=["r"], runtime_additional_information=[{"llada_speech": unit}]).multimodal_outputs

    for text in ["a", "b"]:
        assert step(text)["model_outputs"][0].numel() == 1920
        assert stage.get_pending_generation_request_ids() == {"r"}
        assert stage(request_ids=["r"]).multimodal_outputs["model_outputs"][0].numel() == 0
        assert not stage.get_pending_generation_request_ids()
    assert not step("", True, True)["model_outputs"][0].numel()
    assert stage.requests["r"].stream is None
    assert step("c", True)["model_outputs"][0].numel() == 1920
    tail = stage(request_ids=["r"]).multimodal_outputs
    assert tail["model_outputs"][0].shape == (1920,)
    assert tail["model_outputs"][0].dtype == torch.int16
    assert stage(request_ids=["r"]).multimodal_outputs["meta.turn_end"][0]
    assert calls == [["a", "b"], ["c"]]
    stage.on_requests_finished({"r"})
    assert not stage.requests

    def payload(text, epoch, interrupt=False):
        return {"llada_speech": dict(text=text, end=True, interrupt=interrupt, epoch=epoch, attributes=[])}

    stage(request_ids=["a", "b"], runtime_additional_information=[payload("d", 5), payload("e", 9)])
    assert stage.get_pending_generation_request_ids() == {"a", "b"}
    out = stage(request_ids=["b", "a"], runtime_additional_information=[{}, payload("", 6, True)]).multimodal_outputs
    assert [x.numel() for x in out["model_outputs"]] == [1920, 0]
    assert [x.item() for x in out["meta.duplex_audio_cache_epoch"]] == [9, 6]
    assert [x.item() for x in out["meta.turn_end"]] == [False, True]
    stage.on_requests_finished({"a"})
    assert stage.get_pending_generation_request_ids() == {"b"}
    assert stage(request_ids=["b"]).multimodal_outputs["meta.turn_end"][0]


@pytest.mark.asyncio
async def test_speech_bridge_interrupt(config, monkeypatch):
    from tests.helpers.stage_config import get_deploy_config_path
    from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
    from vllm_omni.engine.duplex.config import DuplexSessionConfig
    from vllm_omni.engine.duplex.contracts import DuplexFence
    from vllm_omni.engine.duplex.plugin import load_duplex_plugin
    from vllm_omni.model_executor.models.llada3_live.duplex import thinker_to_talker
    from vllm_omni.model_executor.models.llada3_live.pipeline import LLADA3_LIVE_SPEECH_PIPELINE

    pipeline = LLADA3_LIVE_SPEECH_PIPELINE

    deploy = load_deploy_config(get_deploy_config_path("llada3_live_speech.yaml"))
    assert len(merge_pipeline_deploy(pipeline, deploy)) == 2
    plugin = load_duplex_plugin(pipeline.duplex_plugin, lambda *args: "audio" if args[0] is not None else None)
    plugin.configure_pipeline(pipeline)
    monkeypatch.setattr("transformers.AutoTokenizer.from_pretrained", lambda *args, **kwargs: Tokenizer())
    runtime = await plugin.prepare_runtime_config(
        DuplexSessionConfig(), model_config=SimpleNamespace(hf_config=config, tokenizer="local")
    )
    assert plugin.capabilities(max_sessions=1).supports_barge_in
    assert not plugin.capabilities(max_sessions=1).supports_multi_session
    assert plugin.capabilities(max_sessions=4).supports_multi_session_same_replica
    params = plugin.configure_sampling_params(runtime_config=runtime, defaults=(None, None))
    assert params[0].stop_token_ids == [129]
    plane = plugin.data_plane
    plane.begin_request("r")
    ctx = SimpleNamespace(bridge_states={})

    def submit(ids, control=False):
        plugin.plan_append(
            request_id="r",
            fence=DuplexFence("s", turn_id=3),
            runtime_config=runtime,
            payload=plugin.interruption_payload() if control else plugin.silence_unit_payload(),
        )
        plugin.commit_append_plan("r")
        output = SimpleNamespace(request_id="r", stage_id=0, outputs=[SimpleNamespace(token_ids=ids)])
        plugin.decide_output(stage_id=0, final_stage_id=1, output=output, streaming_context=ctx)
        events = list(plane.project({"data_plane_outputs": [output]}))
        inputs = thinker_to_talker([output], None, False, ctx)
        return events, inputs[0]["model_intermediate_buffer"]["llada_speech"] if inputs else None

    def pcm(epoch):
        mm = {
            "model_outputs": torch.ones(1920),
            "sr": torch.tensor(24000),
            "meta.duplex_audio_cache_epoch": torch.tensor(epoch),
        }
        output = SimpleNamespace(request_id="r", stage_id=1, outputs=[SimpleNamespace(multimodal_output=mm)])
        return list(plane.project({"data_plane_outputs": [output]}))

    _, unit = submit([135, 140, 65, 129])
    assert unit["attributes"] == ["喜悦"] and unit["text"] == "A"
    assert pcm(0)[0]["audio_duration_ms"] == 80
    events, control = submit([135, 66, 129], True)
    assert control["interrupt"] and control["text"] == ""
    assert events[0]["interruption_completed"] and events[0]["model_turn_id"] == 3
    assert pcm(0) == []
    assert submit([135, 67, 129]) == ([], None)
    assert submit([133, 129]) == ([], None)
    _, unit = submit([136, 68, 138, 69, 139, 129])
    assert unit["text"] == "D" and unit["end"] and unit["epoch"] == 1
    assert pcm(1)[0]["audio_data"] == "audio"


def test_duplex_mel_wire_roundtrip(config):
    from vllm_omni.model_executor.models.llada3_live.session import apply_audio

    session = ThinkerSession(config, Tokenizer())
    history = []
    for i in range(11):
        prompt = session.queued_prompt(np.random.default_rng(i).normal(size=6400))
        audio = prompt["model_intermediate_buffer"]["llada_audio"]
        history.append(session.pending.mel)
        session.accept_queued_prompt()
        assert isinstance(audio["mel"], bytes)
        assert audio["mel"] == torch.stack(history[-9:]).numpy().tobytes()

    class Encoder:
        num_mel_bins = history[0].shape[0]

        def __call__(self, mel):
            assert torch.equal(mel, torch.stack(history[-9:]))
            return torch.ones(5, 2)

    embeds = torch.zeros(5, 2)
    payload = dict(audio, offset=0)
    assert apply_audio(Encoder(), torch.nn.Identity(), embeds, payload, 0).eq(1).all()
    for broken in (b"", audio["mel"][:-1], audio["mel"] * 2):
        with pytest.raises(ValueError, match="mel window|Left8"):
            apply_audio(Encoder(), torch.nn.Identity(), embeds, dict(payload, mel=broken), 0)


@pytest.mark.parametrize(
    "sessions,slots,paged", [(1, False, False), (4, False, False), (4, True, False), (4, True, True)]
)
def test_native_speech_deploy(sessions, slots, paged):
    from tests.helpers.stage_config import get_deploy_config_path
    from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
    from vllm_omni.model_executor.models.llada3_live.pipeline import LLADA3_LIVE_SPEECH_PIPELINE

    name = "llada3_live_speech_batch.yaml" if sessions > 1 else "llada3_live_speech.yaml"
    if slots:
        name = "llada3_live_speech_paged.yaml" if paged else "llada3_live_speech_slots.yaml"
    deploy = load_deploy_config(get_deploy_config_path(name))
    stages = merge_pipeline_deploy(LLADA3_LIVE_SPEECH_PIPELINE, deploy)
    assert deploy.duplex_session.max_sessions == sessions
    thinker, talker = [stage.yaml_engine_args for stage in stages]
    assert thinker["max_num_seqs"] == talker["max_num_seqs"] == sessions
    assert not thinker["enforce_eager"]
    assert thinker["max_model_len"] == 4096
    graphs = thinker["compilation_config"]
    assert graphs["cudagraph_mode"] == "FULL_AND_PIECEWISE"
    assert graphs["decode_cudagraph_capture_request_sizes"] == list(range(1, sessions + 1))
    for n in range(1, sessions + 1):
        assert {17 * n, 18 * n}.issubset(graphs["prefill_cudagraph_capture_token_sizes"])
    assert not thinker["enable_prefix_caching"]
    assert not thinker["async_scheduling"]
    assert thinker["additional_config"]["llada_cuda_graphs"]
    assert talker["additional_config"]["llada_cuda_graphs"]
    assert talker["additional_config"].get("llada_paged_codec", False) is paged
    for option in ("llada_talker_slots", "llada_fused_mtp", "llada_streaming_wave"):
        assert talker["additional_config"].get(option, False) is slots


def test_native_thinker_uses_one_packed_forward_with_audio_graphs(monkeypatch):
    from unittest.mock import Mock

    from vllm_omni import platforms
    from vllm_omni.model_executor.models.llada3_live import audio_graph, kda_graph, thinker

    cls = thinker.LLaDA3LiveForConditionalGeneration
    audio = SimpleNamespace(graphs=None, conv1=SimpleNamespace(weight=SimpleNamespace(is_cuda=True, device="cuda:0")))
    language = Mock()
    monkeypatch.setattr(thinker, "AudioEncoder", lambda _: audio)
    monkeypatch.setattr(thinker, "AudioProjector", lambda _: None)
    monkeypatch.setattr(thinker, "BailingMoeV3ForCausalLM", lambda **_: language)
    monkeypatch.setattr(audio_graph, "AudioGraphs", Mock(return_value=object()))
    monkeypatch.setattr(platforms, "current_omni_platform", SimpleNamespace(is_cuda=lambda: True))
    monkeypatch.setattr(kda_graph, "KDAGraphs", Mock())
    config = Mock(additional_config={"llada_cuda_graphs": True}, scheduler_config=SimpleNamespace(max_num_seqs=4))
    model = cls(vllm_config=config)
    model.capture_auxiliary_graphs()
    model.capture_auxiliary_graphs()
    audio_graph.AudioGraphs.assert_called_once_with(audio)
    kda_graph.KDAGraphs.assert_called_once_with(language, 4, "cuda:0")
    assert audio.graphs is not None
    x = torch.arange(4)[:, None]
    for key, row in (("a", x[:1]), ("b", x[1:])):
        model.preprocess(row, row, req_id=key, llada_audio={}, _omni_is_prefill=False)
    positions = torch.tensor([99, 5, 6, 7])
    assert model(None, positions, inputs_embeds=x) is language.return_value
    language.assert_called_once_with(None, positions, None, x)
    model.release_auxiliary_graphs()
    kda_graph.KDAGraphs.return_value.release.assert_called_once_with()
    assert audio.graphs is None


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["ar", "self_spec"])
@pytest.mark.parametrize("bad_commit", [False, True])
async def test_checkpoint_greedy_stream(config, mode, bad_commit):
    from vllm_omni.model_executor.models.llada3_live.self_spec import CheckpointThinker

    tokenizer = Tokenizer()
    session = ThinkerSession(config, tokenizer, capacity=1024, system_prompt="test")
    closed = []

    class Backend:
        prompt = {"text": "test"}
        protocol = SimpleNamespace(system_ids=session.protocol.system)
        audio = SimpleNamespace(seen=0)

        def step(self, samples, prefix):
            ids, _ = session.protocol.chunk(self.audio.seen == 0, prefix)
            self.audio.seen += 1
            return dict(token_ids=[134, 129], cache_tokens=len(session.tokens) + len(ids) + 2 + int(bad_commit))

        def close(self):
            closed.append(True)

    def open_session(tok, **kwargs):
        assert tok is tokenizer
        assert kwargs == dict(capacity=1024, mode=mode, sampling="greedy", system_prompt="test")
        return Backend()

    async def chunks():
        for feedback in ("", "feedback"):
            yield np.zeros(6400, dtype=np.float32), feedback

    engine = CheckpointThinker(SimpleNamespace(new_duplex_session=open_session), mode)
    output = stream_thinker(engine, "request", session, chunks())
    if bad_commit:
        with pytest.raises(ValueError, match="cache boundary"):
            await anext(output)
    else:
        assert [d.state async for d in output] == ["listen", "listen"]
    assert closed == [True] and session.closed
