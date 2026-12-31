# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import os
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture(scope="module")
def chat_template():
    return (Path(__file__).parents[2] / "assets" / "sherry_omni" / "chat_template.jinja").read_text()


def test_acoustic_batch_of_independently_processed_clips():
    from vllm_omni.model_executor.models.sherry_omni.acoustic import SherryAcousticTower

    def encode(features, mask):
        assert features.shape[:2] == mask.shape
        assert not features[~mask].any()
        return features, mask

    tower = SimpleNamespace(encoder=encode, projector=torch.nn.Identity())
    clips = [torch.full((length, 2), float(i + 1)) for i, length in enumerate((7, 3, 5))]
    masks = [torch.arange(len(x)) < len(x) - 1 for x in clips]
    for clip in clips:
        clip[-1].zero_()
    batched = SherryAcousticTower.forward(tower, clips, masks)
    for clip, mask, result in zip(clips, masks, batched, strict=True):
        (single,) = SherryAcousticTower.forward(tower, clip[None], mask[None])
        torch.testing.assert_close(result, single)


def test_projector_preserves_utterance_boundaries():
    from vllm_omni.model_executor.models.sherry_omni.acoustic import SherryProjector

    model = SherryProjector()
    frames = torch.randn(5, 1280, dtype=torch.bfloat16)
    first, second = model(frames[:3]), model(frames[3:])
    assert first.shape == (2, 2048) and second.shape == (1, 2048)
    torch.testing.assert_close(first[-1:], model(torch.stack([frames[2], torch.zeros_like(frames[2])])))
    with pytest.raises(ValueError):
        model(frames[:0])


def test_delta_preserves_bf16_residual():
    from vllm_omni.model_executor.models.sherry_omni.acoustic import SherryProjection

    base = torch.nn.Linear(1280, 1280, dtype=torch.bfloat16)
    layer = SherryProjection(base)
    x = torch.randn(2, 1280, dtype=torch.bfloat16)
    expected = base(x) + (2 * (x.float() @ layer.a.weight.T @ layer.b.weight.T)).bfloat16()
    torch.testing.assert_close(layer(x), expected)


@pytest.mark.parametrize("rank", [0, 8])
def test_acoustic_projection_layout(rank):
    from vllm_omni.model_executor.models.sherry_omni.acoustic import SherryAcousticTower

    config = dict(
        subsampling_factor=8,
        hidden_size=1280,
        num_hidden_layers=48,
        num_attention_heads=8,
        subsampling_conv_stride=2,
        subsampling_conv_kernel_size=3,
        hidden_act="silu",
        subsampling_conv_channels=256,
        num_mel_bins=128,
        intermediate_size=5120,
        rms_norm_eps=1e-6,
        conv_kernel_size=9,
    )
    with torch.device("meta"):
        tower = SherryAcousticTower(config, adapter_rank=rank)
    keys = set(tower.encoder.layers[0].self_attn.state_dict())
    assert ("o_proj.bias" in keys) == (rank == 0)
    assert ("q_proj.a.weight" in keys) == (rank == 8)


def test_native_prefill_preserves_ple_ids():
    from vllm.models.qwen4_exp import Qwen4ExpForCausalLM

    from vllm_omni.model_executor.models.sherry_omni.thinker import SherryThinker

    model = SherryThinker.__new__(SherryThinker)
    torch.nn.Module.__init__(model)
    model.model = torch.nn.Module()
    model.model.embed_input_ids = torch.nn.Embedding(248320, 4)
    ids = torch.tensor([123, 248076, 248076, 43, 248076])
    mask = ids == 248076
    expected = model.model.embed_input_ids(ids)
    expected[mask] = torch.arange(12.0).reshape(3, 4)
    actual = model.embed_input_ids(ids, [expected[1:3], expected[4:]], is_multimodal=mask)
    torch.testing.assert_close(actual, expected)
    assert ids.tolist() == [123, 248076, 248076, 43, 248076]
    state = model.get_model_state_cls()
    assert issubclass(state, Qwen4ExpForCausalLM.get_model_state_cls())
    assert callable(state.run_preprocess)
    assert callable(state.run_postprocess)


def test_omni_buffers_do_not_reach_language_layers():
    from vllm_omni.model_executor.models.sherry_omni.thinker import SherryThinker

    class Backbone(torch.nn.Module):
        def forward(self, ids, positions, intermediate, embeds, *, ngram_context, query_start_loc):
            return ids, ngram_context, query_start_loc

    model = SherryThinker.__new__(SherryThinker)
    torch.nn.Module.__init__(model)
    model.model = Backbone()
    ids = torch.tensor([248076])
    ctx = torch.tensor([[1, 2]])
    starts = torch.tensor([0, 1])
    assert model(
        ids,
        torch.tensor([0]),
        ngram_context=ctx,
        query_start_loc=starts,
        model_intermediate_buffer=[{}],
        runtime_additional_information=[{}],
        seq_token_counts=[1],
    ) == (ids, ctx, starts)


def test_speech_handoff():
    from vllm_omni.model_executor.models.sherry_omni.speech import SpeechPrefix

    a, b = SpeechPrefix(), SpeechPrefix()

    def encode(text):
        return list(text.encode("utf-8"))

    assert a.commit("<think>private", encode) == []
    assert b.commit("Hola, Cádiz", encode) == encode("Hola,")
    assert a.commit("<think>private</think>¿Cómo es", encode) == encode("¿Cómo")
    assert b.commit("Hola, Cádiz", encode, final=True) == encode(" Cádiz")
    assert a.commit("<think>private</think>¿Cómo estás?", encode, final=True) == encode(" estás?")
    with pytest.raises(ValueError):
        a.commit("other request", encode)
    assert SpeechPrefix().commit("<think>unfinished", encode, final=True) == []


def test_stream_without_spaces():
    from vllm_omni.model_executor.models.sherry_omni.speech import SpeechPrefix

    text = "你好，今天过得怎么样？很高兴见到你。"
    prefix = SpeechPrefix()
    before = prefix.commit(text, list)
    assert before
    assert before + prefix.commit(text, list, final=True) == list(text)


@pytest.mark.parametrize("final", [False, True])
def test_unexpected_speech_control_omits_speech_for_this_turn(final):
    from vllm_omni.model_executor.models.sherry_omni.speech import SpeechPrefix

    prefix = SpeechPrefix()
    assert prefix.commit("<think>private</think>Hello ", list) == list("Hello")
    assert prefix.commit("<think>private</think>Hello <think>", list, final=final) == []
    if not final:
        assert prefix.commit("<think>private</think>Hello <think>more", list, final=True) == []
    assert SpeechPrefix().commit("Another turn", list, final=True) == list("Another turn")


def test_custom_template_keeps_tool_markup_out_of_speech():
    from vllm_omni.model_executor.stage_input_processors.sherry_omni import answer_text

    assert answer_text("<tools>weather schema</tools>", "One moment ", final=False) == ""
    assert answer_text("custom template", "One moment <function=get_weather>") == ""
    assert answer_text("custom template", "The temperature is 17.") == "The temperature is 17."


@pytest.fixture
def tiny_speech_snapshot(tmp_path):
    import json

    from safetensors.torch import save_file
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import Qwen2TokenizerFast

    tokens = {"<unk>": 0, "Hello": 1, "there": 2, "<think>": 3, "</think>": 4}
    language = Tokenizer(models.WordLevel(tokens, unk_token="<unk>"))
    language.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    language.save(str(tmp_path / "tokenizer.json"))
    speech_tokens = ("<|endoftext|>", *dict.fromkeys("HelloĠthr"))
    voice = Qwen2TokenizerFast(vocab={token: index for index, token in enumerate(speech_tokens)})
    voice.save_pretrained(tmp_path / "speech_tokenizer")
    embedding = torch.arange(204 * 4, dtype=torch.float32).reshape(204, 4)
    shard = "speech-weights.safetensors"
    save_file({"speech_embedding.weight": embedding}, tmp_path / shard)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"speech_embedding.weight": shard}})
    )
    return tmp_path, language, embedding


@pytest.mark.parametrize("tools_enabled", [False, True])
def test_local_handoff_loads_indexed_embedding_and_default_speaker(tiny_speech_snapshot, tools_enabled):
    from vllm_omni.engine.serialization import serialize_additional_information
    from vllm_omni.model_executor.stage_input_processors.sherry_omni import (
        thinker2talker_async_chunk,
        thinker2talker_full_payload,
    )

    root, language, embedding = tiny_speech_snapshot
    config = SimpleNamespace(
        im_start_token_id=10,
        im_end_token_id=11,
        user_token_id=12,
        assistant_token_id=13,
        tts_bos_token_id=14,
        tts_eos_token_id=15,
        tts_pad_token_id=16,
        sherry_speaker="alba",
    )
    model = SimpleNamespace(model=str(root), revision=None, hf_config=config)
    manager = SimpleNamespace(_get_model_config=lambda: model, request_payload={})
    request = SimpleNamespace(
        external_req_id="example",
        prompt_token_ids=[],
        output_token_ids=language.encode("Hello").ids,
        additional_information=serialize_additional_information({"sherry_tools_enabled": tools_enabled}),
    )
    assert thinker2talker_async_chunk(manager, None, request) is None
    request.output_token_ids = language.encode("Hello there").ids
    start = thinker2talker_async_chunk(manager, None, request)
    if tools_enabled:
        assert start is None
        request.aborted = True
        assert thinker2talker_async_chunk(manager, None, request, is_finished=True) is None
        assert not manager.request_payload
        return
    assert start.speaker == "alba"
    torch.testing.assert_close(start.embed.prefill[-1], embedding[1])
    end = thinker2talker_async_chunk(manager, None, request, is_finished=True)
    torch.testing.assert_close(end.embed.decode, embedding[[5, 6, 7, 2, 8, 2]])
    assert end.meta.finished and not manager.request_payload
    whole = thinker2talker_full_payload(manager, None, request)
    torch.testing.assert_close(
        torch.cat((start.embed.prefill, start.embed.decode, end.embed.decode)), whole["embed"]["prefill"]
    )


@pytest.mark.parametrize("async_chunk", [False, True])
def test_sherry_cancel_drops_buffered_speech_without_loading_weights(async_chunk):
    from vllm_omni.model_executor.models.sherry_omni.speech import SpeechPrefix
    from vllm_omni.model_executor.stage_input_processors.sherry_omni import (
        thinker2talker_async_chunk,
        thinker2talker_full_payload,
    )

    manager = SimpleNamespace(request_payload={})
    request = SimpleNamespace(external_req_id="cancelled", aborted=True)
    if async_chunk:
        manager.request_payload["cancelled"] = {"sherry_prefix": SpeechPrefix()}
        assert thinker2talker_async_chunk(manager, None, request, is_finished=True) is None
    else:
        assert thinker2talker_full_payload(manager, None, request) is None
    assert not manager.request_payload


def test_processor_expands_ordered_audio_spans_without_model_weights():
    import numpy as np
    from vllm.multimodal.processing.context import InputProcessingContext, TimingContext
    from vllm.multimodal.processing.inputs import ProcessorInputs

    from vllm_omni.model_executor.models.sherry_omni.processor import SherryDummyInputs, SherryInfo, SherryProcessor

    pad = 248076
    tokenizer = SimpleNamespace(convert_tokens_to_ids={"<|audio_pad|>": pad}.__getitem__)
    info = SherryInfo(InputProcessingContext(SimpleNamespace(model="sherry-test"), tokenizer))
    processor = SherryProcessor(info, SherryDummyInputs(info))
    audio = [np.zeros(16000, dtype=np.float32), np.zeros(32000, dtype=np.float32)]
    items = info.get_data_parser().parse_mm_data({"audio": audio})
    inputs = ProcessorInputs([12, pad, 23, pad, 34], items, mm_hashes_override={"audio": ["short", "long"]})
    result = processor.apply(inputs, TimingContext())
    assert result["prompt_token_ids"] == [12, *([pad] * 7), 23, *([pad] * 13), 34]
    assert [span.length for span in result["mm_placeholders"]["audio"]] == [7, 13]


def test_sherry_speech_worker_ignores_weights_for_other_stages(caplog):
    from vllm_omni.model_executor.models.qwen3_omni.qwen3_omni import Qwen3OmniMoeForConditionalGeneration

    wave_decoder = SimpleNamespace(load_weights=lambda weights: {name.removeprefix("code2wav.") for name, _ in weights})
    model = SimpleNamespace(
        config=SimpleNamespace(model_type="sherry_omni"),
        thinker=None,
        talker=None,
        code2wav=wave_decoder,
        model_stage="code2wav",
    )
    names = ("model.embed_tokens.weight", "encoder.conv.weight", "speech_embedding.weight", "code2wav.conv.weight")
    weights = ((name, torch.zeros(1)) for name in names)
    loaded = Qwen3OmniMoeForConditionalGeneration.load_weights(model, weights)
    assert loaded == {"code2wav.conv.weight"}
    assert "Unknown weight prefix" not in caplog.text


def test_encoder_on_runtime_dependencies(monkeypatch):
    from vllm_omni.model_executor.models.sherry_omni.encoder import SherryEncoder

    masks = []
    sdpa = torch.nn.functional.scaled_dot_product_attention

    def capture(*args, **kwargs):
        masks.append(kwargs.get("attn_mask"))
        return sdpa(*args, **kwargs)

    monkeypatch.setattr(torch.nn.functional, "scaled_dot_product_attention", capture)
    model = SherryEncoder(
        hidden_size=32, num_attention_heads=4, intermediate_size=48, num_hidden_layers=1, subsampling_conv_channels=4
    ).eval()
    x = torch.randn(2, 33, 128)
    mask = torch.arange(33)[None] < torch.tensor([[33], [15]])
    out, valid = model(x, mask)
    single, _ = model(x[1:, :15], mask[1:, :15])
    assert valid.sum(1).tolist() == [5, 2]
    torch.testing.assert_close(out[1, :2], single[0])
    assert masks[0] is not None
    assert masks[1] is None


def test_sherry_rotary_phase_matches_bf16_cohere_encoder():
    from vllm_omni.model_executor.models.sherry_omni.encoder import SherryEncoder

    model = (
        SherryEncoder(
            hidden_size=32,
            num_attention_heads=4,
            intermediate_size=48,
            num_hidden_layers=1,
            subsampling_conv_channels=4,
        )
        .eval()
        .bfloat16()
    )
    rotations = []
    model.layers[0].register_forward_pre_hook(lambda module, args: rotations.extend(args[-2:]))
    with torch.inference_mode():
        model(torch.zeros(1, 3000, 128, dtype=torch.bfloat16), torch.ones(1, 3000, dtype=torch.bool))
    rates = torch.tensor([1, 0.1, 0.01, 0.001], dtype=torch.bfloat16)
    phase = rates.float().repeat(2) * 374
    for rotation, expected in zip(rotations, (phase.cos(), phase.sin()), strict=True):
        torch.testing.assert_close(rotation[-1], expected.bfloat16(), rtol=0, atol=0)


def test_native_stage_selection():
    from transformers import AutoConfig

    from vllm_omni.engine.arg_utils import _register_omni_hf_configs
    from vllm_omni.model_executor.models.sherry_omni.pipeline import SHERRY_OMNI_PIPELINE

    _register_omni_hf_configs()
    cfg = AutoConfig.for_model("sherry_omni", thinker_config={"hidden_size": 2048})
    assert cfg.get_text_config().model_type == "qwen4_exp_text"
    assert cfg.get_text_config().hidden_size == 2048
    thinker, talker, decoder = SHERRY_OMNI_PIPELINE.stages
    assert thinker.model_arch == "SherryThinker"
    assert talker.input_sources == (0,) and decoder.input_sources == (1,)
    assert thinker.final_output_type == "text" and decoder.final_output_type == "audio"
    assert "sherry_omni" in thinker.async_chunk_process_next_stage_input_func


def test_audio_placeholder_lengths():
    import numpy as np

    from vllm_omni.model_executor.models.sherry_omni.processor import extract_audio

    out = extract_audio([np.zeros(16000, dtype=np.float32), np.zeros(32000, dtype=np.float32)])
    assert out["audio_lengths"].tolist() == [7, 13]
    with pytest.raises(ValueError):
        extract_audio([np.zeros(480001, dtype=np.float32)])


def test_hidden_reasoning_at_prompt_boundary():
    from vllm_omni.model_executor.stage_input_processors.sherry_omni import answer_text, thinker2talker_async_chunk

    assert getattr(thinker2talker_async_chunk, "_requires_full_token_history", False)
    assert answer_text("assistant\n<think>", "private") == "<think>private"
    assert answer_text("assistant\n<think></think>", "Hola<|im_end|>") == "Hola"
    assert answer_text("assistant\n<think>", "private</think>Hola") == "<think>private</think>Hola"


@pytest.mark.parametrize(
    "answer",
    ['{"name":"Madrid"}', '[{"name":"Madrid"}]', '{"function":"sum"}', '{"arguments":[]}', '{"tool_calls":[]}'],
)
def test_json_answers_remain_speakable(answer):
    from vllm_omni.model_executor.stage_input_processors.sherry_omni import answer_text

    assert answer_text("system\n\n# Tools\n", answer) == answer


@pytest.mark.parametrize(
    "call",
    [
        '{"arguments":{"city":"Madrid"},"name":"weather"}',
        '{"tool_calls":[{"function":{"name":"weather","arguments":"{}"}}]}',
        '[{"type":"function","function":{"name":"weather","parameters":{}}}]',
        '{"name":"weather","arguments":{"city":"Ma',
    ],
)
def test_json_tool_calls_stay_silent(call):
    from vllm_omni.model_executor.stage_input_processors.sherry_omni import answer_text

    assert not answer_text("system\n\n# Tools\n", call)


def test_spoken_tool_round_trip(chat_template):
    from jinja2 import Template

    from vllm_omni.model_executor.stage_input_processors.sherry_omni import answer_text

    template = Template(chat_template)
    tools = [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}]
    messages: list[dict[str, object]] = [{"role": "user", "content": [{"type": "input_audio"}]}]
    kwargs = dict(messages=messages, add_generation_prompt=True, reasoning_effort="low")
    prompt = template.render(**kwargs, tools=tools)
    assert "<tools>" in prompt and "get_weather" in prompt
    plain = template.render(**kwargs)
    assert plain == template.render(**kwargs, tools=[])
    assert answer_text(plain, "private</think>Hola ") == "<think>private</think>Hola "
    call = "<tool_call>\n<function=get_weather>\n<parameter=city>\nMadrid\n</parameter>\n</function>\n</tool_call>"
    generated = "private</think>Un segundo. " + call
    for i in range(len(generated)):
        assert not answer_text(prompt, generated[:i], final=False)
    assert not answer_text(prompt, generated, final=True)
    assert not answer_text(prompt, generated[:-12], final=True)
    assert answer_text(prompt, "private</think>Hola", final=True) == "<think>private</think>Hola"
    assert answer_text(prompt, "private</think>2 < 3<|im_end|>") == "<think>private</think>2 < 3"
    assert not answer_text(prompt, "private</think>Un segundo. <too")
    for reply in ("[Madrid] Hay 17 grados", "Usa <strong> para resaltar", '{"city":"Madrid"}'):
        assert answer_text(prompt, "private</think>" + reply) == "<think>private</think>" + reply
    assert not answer_text(prompt, 'private</think>[{"name":"get_weather","arguments":{}}]')

    def reject(message):
        raise ValueError(message)

    function = {"name": "get_weather", "arguments": {"city": "Madrid"}}
    messages.extend(
        [
            {"role": "assistant", "content": None, "tool_calls": [{"id": "w1", "function": function}]},
            {"role": "tool", "tool_call_id": "w1", "content": "17 C"},
        ]
    )
    history = template.render(**kwargs, raise_exception=reject)
    assert history.count("<|audio_pad|>") == 1
    assert call + "<|im_end|>\n<|im_start|>tool\n17 C\n<|im_end|>" in history
    assert answer_text(history, "private</think>En Madrid ", final=False) == "<think>private</think>En Madrid "
    messages[-1]["tool_call_id"] = "wrong"
    with pytest.raises(ValueError, match="tool"):
        template.render(**kwargs, raise_exception=reject)


def test_chat_template_preserves_audio_order(chat_template):
    from jinja2 import Template
    from vllm.renderers.hf import _detect_content_format

    assert _detect_content_format(chat_template, default="string") == "openai"
    text = {"type": "text", "text": "Question:\n"}
    audio = {"type": "audio"}
    for parts, expected in (([text, audio], "Question:\n<|audio_pad|>"), ([audio, text], "<|audio_pad|>Question:\n")):
        rendered = Template(chat_template).render(messages=[{"role": "user", "content": parts}])
        assert f"<|im_start|>user\n{expected}<|im_end|>" in rendered


def test_qwen4_template_controls(chat_template):
    from jinja2 import Template

    def reject(message):
        raise ValueError(message)

    render = Template(chat_template).render
    kwargs = dict(
        messages=[
            {"role": "developer", "content": "Brief"},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "reasoning": "old", "content": " Hi "},
            {"role": "user", "content": "Time?"},
            {"role": "assistant", "reasoning_content": [{"type": "text", "text": "current"}], "content": ""},
        ],
        add_generation_prompt=True,
        raise_exception=reject,
    )
    default = render(**kwargs)
    assert default == render(**kwargs, enable_thinking=True, reasoning_effort="high")
    assert "<|im_start|>system\nBrief" in default
    assert "<think>old</think>Hi<|im_end|>" in default
    trimmed = render(**kwargs, preserve_thinking=False, reasoning_effort="low", tools=[{"name": "clock"}])
    assert "<think></think>Hi" in trimmed and "<think>current</think>" in trimmed
    assert trimmed.endswith("assistant\n<think>") and "# Tools" in trimmed
    assert render(**kwargs, enable_thinking=False) == render(**kwargs, reasoning_effort="none")
    for options in (
        {"enable_thinking": False, "reasoning_effort": "low"},
        {"enable_thinking": True, "reasoning_effort": "none"},
        {"preserve_thinking": "false"},
        {"enable_thinking": 1},
    ):
        with pytest.raises(ValueError):
            render(**kwargs, **options)


def test_chat_template_reasoning_history(chat_template):
    from jinja2 import Template

    template = Template(chat_template)
    messages: list[dict[str, object]] = [
        {"role": "user", "content": "Hola"},
        {"role": "assistant", "content": "<think>secret</think>Hola"},
        {"role": "user", "content": [{"type": "audio"}, {"type": "text", "text": "¿Qué oyes?"}]},
    ]
    prompt = template.render(messages=messages, add_generation_prompt=True, reasoning_effort="off")
    assert template.render(messages=messages, add_generation_prompt=True, reasoning_effort="none") == prompt
    assert prompt.endswith("<|im_start|>assistant\n<think></think>")
    assert "secret" not in prompt and "<|audio_pad|>¿Qué oyes?" in prompt
    high = template.render(messages=messages, add_generation_prompt=True, reasoning_effort="high")
    assert high == template.render(messages=messages, add_generation_prompt=True)
    assert "Reasoning effort is set to high." in high and high.endswith("<think>")
    messages[1]["content"] = "<think>unfinished"
    assert "unfinished" not in template.render(messages=messages)
    messages[1]["content"] = [
        {"type": "text", "text": "<think>private"},
        {"type": "text", "text": "still private</think>Hola"},
    ]
    assert "private" not in template.render(messages=messages)


def test_chat_audio_voice():
    from vllm_omni.utils.speakers import chat_speaker

    voices = {"alba", "dave"}
    request = SimpleNamespace(audio={"voice": "Alba"})
    assert chat_speaker(request, voices, model_type="qwen3_omni_moe") is None
    assert chat_speaker(request, voices, model_type="sherry_omni") == "alba"
    assert chat_speaker(request, set()) is None
    request.audio = SimpleNamespace(voice="unknown")
    with pytest.raises(ValueError, match="Invalid speaker"):
        chat_speaker(request, voices, model_type="sherry_omni")
    request.voice = "Dave"
    assert chat_speaker(request, voices) == "dave"


def test_native_engram_offload_reaches_only_thinker(tmp_path):
    from vllm_omni.config.config_factory import StageConfigFactory
    from vllm_omni.engine.arg_utils import _register_omni_hf_configs
    from vllm_omni.engine.stage_init_utils import _project_omni_stage_engine_args

    _register_omni_hf_configs()
    (tmp_path / "config.json").write_text('{"model_type":"sherry_omni","thinker_config":{"hidden_size":2048}}')
    cfg = StageConfigFactory.create_from_model(
        str(tmp_path), trust_remote_code=False, cli_overrides={}, deploy_config_path=None
    )
    args = [_project_omni_stage_engine_args(stage) for stage in cfg.stage_configs]
    assert all(stage.get("engram_config") is None for stage in args)
    assert args[0]["max_model_len"] == 32768
    assert args[0]["max_num_seqs"] == 2
    assert args[0]["kv_cache_memory_bytes"] == 1792 * 1024**2
    talker_bytes = args[1]["max_num_seqs"] * args[1]["max_model_len"] * 4 * 20 * 2 * 128
    assert talker_bytes <= args[1]["kv_cache_memory_bytes"] <= 384 * 1024**2
    for downstream in args[1:]:
        assert downstream["limit_mm_per_prompt"] == {"audio": 0, "image": 0, "video": 0}
    assert args[2]["max_model_len"] <= args[2]["max_num_batched_tokens"]


def test_ple_config_is_local_to_backbone():
    from vllm.config import get_current_vllm_config

    from vllm_omni.model_executor.models.sherry_omni.thinker import backbone_config

    outer = SimpleNamespace(
        engram_config=None,
        model_config=SimpleNamespace(hf_text_config=SimpleNamespace(ple_layer_ids=[2])),
        parallel_config=SimpleNamespace(data_parallel_size=1),
    )
    with backbone_config(outer) as inner:
        assert inner.engram_config.cpu_offload
        assert get_current_vllm_config() is inner
        assert outer.engram_config is None
    outer.model_config.hf_text_config.ple_layer_ids = []
    with pytest.raises(ValueError, match="PLE"):
        with backbone_config(outer):
            pytest.fail("Missing PLE layers")


@pytest.mark.skipif(not os.getenv("SHERRY_TEST_SNAPSHOT"), reason="requires local SherryOmni weights")
def test_snapshot_acoustic_load():
    import json

    from safetensors.torch import load_file

    from vllm_omni.model_executor.models.sherry_omni.acoustic import SherryAcousticTower

    root = Path(os.environ["SHERRY_TEST_SNAPSHOT"])
    config = json.loads((root / "config.json").read_text())
    rank = config.get("acoustic_adapter_rank", 8)
    with torch.device("meta"):
        tower = SherryAcousticTower(config["acoustic_config"], adapter_rank=rank)
    tower.load_state_dict(load_file(root / "acoustic.safetensors"), strict=True, assign=True)
    assert all(not parameter.is_meta for parameter in tower.parameters())
    assert tower.projector.project[1].weight.dtype == torch.float32
    if rank == 0:
        assert all(layer.self_attn.q_proj.weight.dtype == torch.bfloat16 for layer in tower.encoder.layers)


@pytest.mark.skipif(not os.getenv("SHERRY_TEST_SNAPSHOT"), reason="requires local SherryOmni weights")
def test_snapshot_processor_and_speech(chat_template):
    import numpy as np
    from vllm.multimodal import MULTIMODAL_REGISTRY
    from vllm.multimodal.cache import MultiModalProcessorOnlyCache
    from vllm.multimodal.processing.context import TimingContext
    from vllm.multimodal.processing.inputs import ProcessorInputs

    from vllm_omni.engine.arg_utils import OmniEngineArgs, register_omni_models_to_vllm
    from vllm_omni.model_executor.stage_input_processors.sherry_omni import (
        thinker2talker_async_chunk,
        thinker2talker_full_payload,
    )

    register_omni_models_to_vllm()
    model = OmniEngineArgs(
        model=os.environ["SHERRY_TEST_SNAPSHOT"],
        model_arch="SherryThinker",
        model_stage="thinker",
        hf_config_name="thinker_config",
        max_model_len=32768,
    ).create_model_config()
    processor = MULTIMODAL_REGISTRY.create_processor(model)
    tokenizer = processor.info.get_tokenizer()
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest

    from vllm_omni.model_executor.models.sherry_omni.speech import reasoning_parser_for_chat

    chat = ChatCompletionRequest(messages=[{"role": "user", "content": "Hola"}], reasoning_effort="high")
    parser = reasoning_parser_for_chat(tokenizer, {"reasoning_effort": "high"})
    chat = parser.adjust_request(chat)
    assert not chat.skip_special_tokens
    assert parser.extract_reasoning("secret</think>Hola", chat) == ("secret", "Hola")
    assert parser.extract_reasoning("unfinished", chat) == ("unfinished", None)
    assert reasoning_parser_for_chat(tokenizer, {"reasoning_effort": "none"}) is None
    assert reasoning_parser_for_chat(tokenizer, {"enable_thinking": False}) is None
    assert reasoning_parser_for_chat(tokenizer, {}) is not None
    pad = tokenizer.convert_tokens_to_ids("<|audio_pad|>")
    assert pad == 248076
    short, long = np.zeros(16000, dtype=np.float32), np.zeros(32000, dtype=np.float32)

    def expand(prompt, clips, cache=None):
        items = processor.info.get_data_parser().parse_mm_data({"audio": clips})
        result = processor.apply(ProcessorInputs(prompt, items, cache=cache), TimingContext())
        return result["prompt_token_ids"]

    prompt = [12, pad, 23, pad, 34]
    expected = [12] + [pad] * 7 + [23] + [pad] * 13 + [34]
    assert expand(prompt, [short, long]) == expected

    cache = MultiModalProcessorOnlyCache(model)
    assert expand([12, pad], [short], cache) == [12] + [pad] * 7
    assert expand(prompt, [short, long], cache) == expected
    assert expand(prompt, [long, short], cache) == [12] + [pad] * 13 + [23] + [pad] * 7 + [34]
    manager = SimpleNamespace(_get_model_config=lambda: model, request_payload={})
    request = SimpleNamespace(
        prompt_token_ids=tokenizer.encode("<|im_start|>user\nHola<|im_end|>\n<|im_start|>assistant\n<think>"),
        external_req_id="example",
    )
    request.output_token_ids = tokenizer.encode("private")
    assert thinker2talker_async_chunk(manager, None, request) is None
    request.output_token_ids = tokenizer.encode("private</think>Hola, ")
    start = thinker2talker_async_chunk(manager, None, request)
    from vllm_omni.data_entry_keys import to_dict
    from vllm_omni.model_executor.stage_input_processors.qwen3_omni import _compute_talker_prompt_ids_length

    assert start.meta.next_stage_prompt_len == _compute_talker_prompt_ids_length(to_dict(start), device="cpu")
    for control in (start.embed.tts_bos, start.embed.tts_eos, start.embed.tts_pad):
        assert control.shape == (1, 1, 2048)
    request.output_token_ids = tokenizer.encode("private</think>Hola, Cádiz<|im_end|>")
    end = thinker2talker_async_chunk(manager, None, request, is_finished=True)
    whole = thinker2talker_full_payload(manager, None, request)
    assert start.embed.prefill.size(0) == len(start.ids.prompt) + 1
    torch.testing.assert_close(
        torch.cat([start.embed.prefill, start.embed.decode, end.embed.decode]), whole["embed"]["prefill"]
    )
    assert not manager.request_payload
    request.prompt_token_ids = tokenizer.encode(
        "<|im_start|>user\n" + " Hola" * 9000 + "<|im_end|>\n<|im_start|>assistant\n<think>"
    )
    start = thinker2talker_async_chunk(manager, None, request, is_finished=True)
    assert start.meta.next_stage_prompt_len <= 8192 - 4096
    request.output_token_ids = tokenizer.encode("private")
    stop = thinker2talker_async_chunk(manager, None, request, is_finished=True)
    assert stop.meta.finished and not manager.request_payload
    assert stop.meta.skip_generation
    assert thinker2talker_full_payload(manager, None, request)["meta"]["skip_generation"]

    request.prompt_token_ids = tokenizer.apply_chat_template(
        [{"role": "user", "content": "¿Cuál es el tiempo en Madrid?"}],
        chat_template=chat_template,
        tools=[{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}}}],
        reasoning_effort="low",
        add_generation_prompt=True,
        return_dict=False,
    )
    preamble = "private</think>Un segundo. "
    request.output_token_ids = tokenizer.encode(preamble)
    assert thinker2talker_async_chunk(manager, None, request) is None
    request.output_token_ids = tokenizer.encode(
        preamble + "<tool_call>\n<function=get_weather>\n<parameter=city>\nMadrid\n</parameter>\n"
        "</function>\n</tool_call><|im_end|>"
    )
    terminal = thinker2talker_async_chunk(manager, None, request, is_finished=True)
    assert terminal.meta.finished and terminal.meta.skip_generation
    assert thinker2talker_full_payload(manager, None, request)["meta"]["skip_generation"]
    assert not manager.request_payload
    for reply in ("[Madrid] Hay 17 grados", "Usa <strong> para resaltar"):
        request.output_token_ids = tokenizer.encode("private</think>" + reply)
        spoken = thinker2talker_async_chunk(manager, None, request, is_finished=True)
        assert not spoken.meta.skip_generation and spoken.embed.prefill.size(0) > 0
