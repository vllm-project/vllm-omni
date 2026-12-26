# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU checks for Qwen-Audio-3.1-Jev-Tiny config, audio tower, pooler and reader."""

from __future__ import annotations

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from vllm_omni.model_executor.models.qwen_audio_jev.audio import (
    SAMPLE_RATE,
    JevAudioAdaptor,
    JevMelFrontend,
    JevTinyAudioEncoder,
    audio_downsample_rate,
    audio_token_count,
)
from vllm_omni.model_executor.models.qwen_audio_jev.configuration_qwen_audio_jev import QwenAudioJevConfig
from vllm_omni.model_executor.models.qwen_audio_jev.decision import (
    DECISION_SPEC_KEY,
    JevDecisionStrategy,
    build_jev_payload,
    build_jev_prompt_ids,
    decision_probabilities,
    jev_question_spec,
    parse_audio_state,
)
from vllm_omni.model_executor.models.qwen_audio_jev.modeling_qwen_audio_jev import (
    JevDecisionPooler,
    JevForAudioDecision,
)
from vllm_omni.model_executor.models.qwen_audio_jev.processing import AUDIO_PAD_TOKEN, DECISION_TOKEN

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

TINY_AUDIO_TOWER_CONFIG = {
    "input_size": 128,
    "encoder_dim": 16,
    "conv_dim": 8,
    "attention_heads": 2,
    "kv_heads": 1,
    "head_dim": 8,
    "num_blocks": 1,
    "intermediate_size": 32,
    "block_causal_size": 2,
    "rms_norm_eps": 1e-6,
    "rope_theta": 1000000.0,
    "adaptor_downsample_rate": 4,
    "adaptor_ffn_dim": 32,
}


def _checkpoint_directory(tmp_path):
    (tmp_path / "config.json").write_text(
        json.dumps(
            {
                "architectures": ["JevForAudioDecision"],
                "audio_config": {**TINY_AUDIO_TOWER_CONFIG, "adaptor_num_layers": 0, "window_size": 6000},
                "max_choice_options": 64,
                "max_score_levels": 10,
                "model_type": "qwen_audio_jev",
                "text_config": {
                    "hidden_size": 1024,
                    "model_type": "qwen3_5_text",
                    "num_hidden_layers": 24,
                },
                "variant": "tiny",
            }
        ),
        encoding="utf-8",
    )
    return tmp_path


def test_checkpoint_config_resolves_through_registered_auto_config(tmp_path):
    from transformers import AutoConfig

    import vllm_omni.transformers_utils.configs  # noqa: F401

    config = AutoConfig.from_pretrained(_checkpoint_directory(tmp_path))
    assert isinstance(config, QwenAudioJevConfig)
    assert config.model_type == "qwen_audio_jev"
    assert config.text_config.model_type == "qwen3_5_text"
    assert config.text_config.use_cache is False
    assert config.hidden_size == 1024
    assert config.audio_config["adaptor_layers"] == 0
    assert "adaptor_num_layers" not in config.audio_config
    assert config.max_choice_options == 64
    assert config.max_score_levels == 10


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"variant": "base"}, "Tiny variant"),
        ({"text_config": {"model_type": "qwen3_5_moe_text"}}, "dense qwen3_5_text"),
        ({"audio_config": {"adaptor_num_layers": 2}}, "projection-only audio adaptor"),
        ({"audio_config": {"input_size": 80}}, "mel bins"),
        ({"max_choice_options": 1}, "max_choice_options"),
        ({"max_choice_options": 65}, "max_choice_options"),
        ({"max_score_levels": 1}, "max_score_levels"),
        ({"max_score_levels": 11}, "max_score_levels"),
    ],
)
def test_config_rejects_unsupported_checkpoints(kwargs, match):
    with pytest.raises(ValueError, match=match):
        QwenAudioJevConfig(**kwargs)


def test_registry_pipeline_and_deploy_config():
    from vllm_omni.config.pipeline_registry import resolve_pipeline_config
    from vllm_omni.config.stage_config import load_deploy_config, merge_pipeline_deploy
    from vllm_omni.model_executor.models.registry import _OMNI_MODELS

    assert _OMNI_MODELS["JevForAudioDecision"] == (
        "qwen_audio_jev",
        "modeling_qwen_audio_jev",
        "JevForAudioDecision",
    )
    pipeline = resolve_pipeline_config("qwen_audio_jev")
    assert pipeline is not None
    assert pipeline.model_arch == "JevForAudioDecision"
    assert pipeline.default_deploy_config_name == "qwen_audio_jev.yaml"
    assert len(pipeline.stages) == 1
    stage = pipeline.stages[0]
    assert stage.stage_id == 0
    assert stage.final_output is True
    assert stage.model_arch == "JevForAudioDecision"
    assert stage.execution_type.value == "llm_ar"

    from tests.helpers.stage_config import get_deploy_config_path

    deploy = load_deploy_config(get_deploy_config_path("qwen_audio_jev.yaml"))
    merged = merge_pipeline_deploy(pipeline, deploy)
    assert len(merged) == 1
    stage_yaml = merged[0].to_omegaconf()
    engine_args = stage_yaml["engine_args"]
    assert engine_args["runner"] == "pooling"
    assert engine_args["max_model_len"] == 2048
    assert engine_args["max_num_batched_tokens"] >= engine_args["max_model_len"]
    assert engine_args["enable_chunked_prefill"] is False
    assert engine_args["async_scheduling"] is False
    assert engine_args["hf_overrides"]["architectures"] == ["JevForAudioDecision"]
    assert stage_yaml["default_pooling_params"]["task"] == "token_classify"
    assert stage_yaml["final_output_type"] == "decisions"


def test_supported_tasks_adds_final_pooling_task():
    from vllm.pooling_params import PoolingParams

    from vllm_omni.engine.omni_engine_base import _derive_supported_tasks

    pooling_stage = SimpleNamespace(
        is_comprehension=False,
        final_output=True,
        final_output_type="decisions",
        pooling_config=SimpleNamespace(runner="pooling", default_pooling_params=PoolingParams(task="token_classify")),
    )
    assert _derive_supported_tasks([pooling_stage]) == ("token_classify",)

    intermediate_judge = SimpleNamespace(
        is_comprehension=False,
        final_output=False,
        final_output_type="text",
        pooling_config=SimpleNamespace(runner="pooling", default_pooling_params=PoolingParams(task="classify")),
    )
    assert _derive_supported_tasks([intermediate_judge]) == ("generate",)


@pytest.mark.parametrize(
    "frames, expected",
    [(1, 1), (16, 1), (17, 2), (6000, 375), (6001, 376), (12000, 750), (12001, 751)],
)
def test_audio_token_count_matches_encoder_ceilings(frames, expected):
    assert audio_token_count(frames) == expected
    assert audio_token_count(frames, window_size=6000, downsample_rate=16) == expected


def test_audio_downsample_rate_combines_convolutions_and_adaptor():
    assert audio_downsample_rate({"adaptor_downsample_rate": 4}) == 16


def test_mel_frontend_shape_and_validation():
    frontend = JevMelFrontend()
    t = np.arange(SAMPLE_RATE, dtype=np.float32) / SAMPLE_RATE
    waveform = np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32)
    features = frontend(waveform)
    assert features.shape == (SAMPLE_RATE // 160, 128)
    assert features.dtype == torch.float32
    assert torch.isfinite(features).all()
    assert float(features.max()) > float(features.min())
    with pytest.raises(ValueError, match="200 samples"):
        frontend(np.zeros(200, dtype=np.float32))
    with pytest.raises(ValueError, match="finite"):
        frontend(np.full(1000, np.nan, dtype=np.float32))


def test_audio_encoder_and_adaptor_shapes_and_padding_mask():
    torch.manual_seed(0)
    encoder = JevTinyAudioEncoder(TINY_AUDIO_TOWER_CONFIG).eval()
    adaptor = JevAudioAdaptor(TINY_AUDIO_TOWER_CONFIG, hidden_size=24).eval()
    with torch.no_grad():
        features = torch.randn(1, 8, 128)
        lengths = torch.tensor([8])
        encoded, encoded_lengths = encoder(features, lengths)
        assert encoded.shape == (1, 2, 16)
        assert encoded_lengths.tolist() == [2]
        adapted, adapted_lengths = adaptor(encoded, encoded_lengths)
        assert adapted.shape == (1, 1, 24)
        assert adapted_lengths.tolist() == [1]

        padded = torch.cat([features, torch.randn(1, 4, 128)], dim=1)
        encoded_padded, encoded_lengths_padded = encoder(padded, lengths)
        assert encoded_padded.shape == (1, 3, 16)
        assert encoded_lengths_padded.tolist() == [2]
        torch.testing.assert_close(encoded_padded[:, 2:], torch.zeros_like(encoded_padded[:, 2:]))


def _pooler():
    pooler = JevDecisionPooler(hidden_size=4, max_choice_options=3, max_score_levels=2, decide_token_id=7)
    with torch.no_grad():
        pooler.heads.choice.weight.copy_(torch.arange(12, dtype=torch.float32).reshape(3, 4) / 10.0)
        pooler.heads.choice.bias.copy_(torch.tensor([0.1, 0.2, 0.3]))
        pooler.heads.noul.weight.copy_(torch.tensor([[1.0, -1.0, 0.5, 0.0]]))
        pooler.heads.noul.bias.copy_(torch.tensor([-0.25]))
        pooler.heads.score.weight.copy_(torch.arange(8, dtype=torch.float32).reshape(2, 4) / 10.0)
        pooler.heads.score.bias.copy_(torch.tensor([0.05, -0.05]))
    return pooler


def _pooling_metadata(lengths, token_ids, specs, *, partial_prefill=False):
    from vllm.pooling_params import PoolingParams

    lens = torch.tensor(lengths)
    cursor = SimpleNamespace(
        num_scheduled_tokens_cpu=lens,
        is_partial_prefill=lambda: partial_prefill,
    )
    params = [
        PoolingParams(
            task="token_classify",
            extra_kwargs={DECISION_SPEC_KEY: spec} if spec is not None else None,
        )
        for spec in specs
    ]
    return SimpleNamespace(
        get_pooling_cursor=lambda: cursor,
        prompt_token_ids=None,
        prompt_token_ids_cpu=token_ids,
        pooling_params=params,
    )


@pytest.mark.parametrize(
    "task, num_options, expected_head",
    [
        ("choice", 2, ("choice", 2)),
        ("score", 2, ("score", 2)),
        ("noul", 1, ("noul", 1)),
    ],
)
def test_pooler_reads_head_logits_at_decision_marker(task, num_options, expected_head):
    import torch.nn.functional as F

    pooler = _pooler()
    hidden = torch.randn(3, 4)
    token_ids = torch.tensor([[1, 7, 3, 4], [0, 0, 0, 0]])
    metadata = _pooling_metadata(
        [3],
        token_ids,
        [{"task": task, "num_options": num_options}],
    )
    outputs = pooler(hidden[:3], metadata)
    assert len(outputs) == 1
    marker = hidden[1]
    head_name, width = expected_head
    head = getattr(pooler.heads, head_name)
    expected = F.linear(marker, head.weight, head.bias)
    if task != "noul":
        expected = expected[:width]
    torch.testing.assert_close(outputs[0], expected.float())


def test_pooler_splits_batched_requests_and_ignores_non_marker_tokens():
    pooler = _pooler()
    hidden = torch.randn(7, 4)
    token_ids = torch.tensor([[1, 7, 3, 4], [4, 3, 7, 0]])
    lengths = [4, 3]
    metadata = _pooling_metadata(
        lengths,
        token_ids,
        [
            {"task": "choice", "num_options": 3},
            {"task": "noul", "num_options": 1},
        ],
    )
    outputs = pooler(hidden, metadata)
    assert [tuple(output.shape) for output in outputs] == [(3,), (1,)]
    torch.testing.assert_close(
        outputs[0],
        torch.nn.functional.linear(hidden[1], pooler.heads.choice.weight, pooler.heads.choice.bias),
    )
    torch.testing.assert_close(
        outputs[1],
        torch.nn.functional.linear(hidden[6], pooler.heads.noul.weight, pooler.heads.noul.bias),
    )


def test_pooler_returns_empty_for_profile_dummies_and_malformed_specs():
    pooler = _pooler()
    hidden = torch.randn(4, 4)
    for token_ids, spec in (
        (torch.zeros(1, 4, dtype=torch.long), None),
        (torch.tensor([[1, 2, 3, 4]]), {"task": "noul", "num_options": 1}),
        (torch.tensor([[1, 7, 3, 4]]), {"task": "noul", "num_options": 2}),
        (torch.tensor([[1, 7, 3, 4]]), {"task": "choice", "num_options": 1}),
        (torch.tensor([[1, 7, 3, 4]]), {"task": "unknown", "num_options": 1}),
        (torch.tensor([[7, 7, 3, 4]]), {"task": "choice", "num_options": 2}),
    ):
        metadata = _pooling_metadata([4], token_ids, [spec])
        outputs = pooler(hidden, metadata)
        assert len(outputs) == 1
        assert outputs[0].numel() == 0

    partial = _pooling_metadata([4], torch.tensor([[1, 7, 3, 4]]), [None], partial_prefill=True)
    with pytest.raises(RuntimeError, match="single-pass pooling"):
        pooler(hidden, partial)


def test_pooler_task_and_token_id_requirement():
    pooler = _pooler()
    assert pooler.get_supported_tasks() == {"token_classify"}
    assert pooler.get_pooling_updates("token_classify").requires_token_ids is True
    with pytest.raises(ValueError, match="token_classify"):
        pooler.get_pooling_updates("classify")


def test_audio_encoder_parameter_names_match_checkpoint_prefixes():
    encoder = JevTinyAudioEncoder(TINY_AUDIO_TOWER_CONFIG)
    adaptor = JevAudioAdaptor(TINY_AUDIO_TOWER_CONFIG, hidden_size=24)
    names = {name for name, _ in encoder.named_parameters()} | {
        f"audio_adaptor.{name}" for name, _ in adaptor.named_parameters()
    }
    for expected in (
        "conv1.conv.weight",
        "conv1.conv.bias",
        "conv2.conv.weight",
        "conv2.conv.bias",
        "norm.weight",
        "layers.0.self_attn.q_proj.weight",
        "layers.0.self_attn.k_proj.weight",
        "layers.0.self_attn.v_proj.weight",
        "layers.0.self_attn.o_proj.weight",
        "layers.0.self_attn.q_norm.weight",
        "layers.0.self_attn.k_norm.weight",
        "layers.0.input_layernorm.weight",
        "layers.0.post_attention_layernorm.weight",
        "layers.0.mlp.gate_proj.weight",
        "layers.0.mlp.up_proj.weight",
        "layers.0.mlp.down_proj.weight",
        "audio_adaptor.linear1.weight",
        "audio_adaptor.linear1.bias",
        "audio_adaptor.linear2.weight",
        "audio_adaptor.linear2.bias",
    ):
        assert expected in names, expected


def test_checkpoint_weight_prefixes_map_to_model_tree():
    weights = [
        ("language_model.embed_tokens.weight", torch.ones(1)),
        ("audio_encoder.conv1.conv.weight", torch.ones(1)),
        ("audio_adaptor.linear1.weight", torch.ones(1)),
        ("jev_decision_head.choice.weight", torch.ones(1)),
        ("jev_decision_head.choice.bias", torch.ones(1)),
        ("jev_decision_head.noul.weight", torch.ones(1)),
        ("jev_decision_head.noul.bias", torch.ones(1)),
        ("jev_decision_head.score.weight", torch.ones(1)),
        ("jev_decision_head.score.bias", torch.ones(1)),
    ]
    mapped = dict(JevForAudioDecision.hf_to_vllm_mapper.apply(weights))
    assert set(mapped) == {
        "language_model.embed_tokens.weight",
        "audio_encoder.conv1.conv.weight",
        "audio_adaptor.linear1.weight",
        "pooler.heads.choice.weight",
        "pooler.heads.choice.bias",
        "pooler.heads.noul.weight",
        "pooler.heads.noul.bias",
        "pooler.heads.score.weight",
        "pooler.heads.score.bias",
    }


def test_parse_audio_state_defaults_and_validation():
    from vllm.entrypoints.openai.decisions.question_types import StructuredDecisionError

    assert parse_audio_state("", 1) == {"audio": [{"id": "audio_0", "role": "input"}]}
    assert parse_audio_state("{}", 2) == {
        "audio": [{"id": "audio_0", "role": "input"}, {"id": "audio_1", "role": "input"}]
    }
    explicit = json.dumps({"audio": [{"id": "audio_0", "role": "reference"}, {"id": "audio_1", "role": "comparison"}]})
    assert parse_audio_state(explicit, 2)["audio"][1]["role"] == "comparison"
    for bad in (
        "not json",
        json.dumps({"audio": []}),
        json.dumps({"audio": [{"id": "audio_1", "role": "input"}]}),
        json.dumps({"audio": [{"id": "audio_0", "role": "other"}]}),
        json.dumps({"audio": [{"id": "audio_0", "role": "input", "extra": 1}]}),
        json.dumps({"audio": [{"id": "audio_0", "role": "input"}], "text": "x"}),
    ):
        with pytest.raises(StructuredDecisionError):
            parse_audio_state(bad, 1)


def test_jev_question_spec_from_vllm_question_types():
    from vllm.entrypoints.openai.decisions.question_types import StructuredDecisionError, build_question

    choice = build_question("sound", "choice", "Which?", {"speech": "speech", "music": None}, 64, labeled=False)
    assert jev_question_spec(choice) == ("choice", {"speech": "speech", "music": None}, 2)

    noul = build_question("voice", "noul", "Is there speech?", None, 64, labeled=False)
    task, criteria, num_options = jev_question_spec(noul)
    assert task == "noul" and num_options == 1
    assert criteria == {
        "true": "The proposition in the question is true.",
        "false": "The proposition in the question is false.",
    }

    custom_noul = build_question(
        "voice",
        "noul",
        "Is there speech?",
        {"true": "speech is present", "false": "no speech"},
        64,
        labeled=False,
    )
    assert jev_question_spec(custom_noul) == (
        "noul",
        {"true": "speech is present", "false": "no speech"},
        1,
    )

    score = build_question("quality", "score", "Rate.", ["poor", "fair", "good"], 64, labeled=False)
    assert jev_question_spec(score) == ("score", ["poor", "fair", "good"], 3)

    single_choice = build_question("bad", "choice", "Which?", {"only": "one"}, 64, labeled=False)
    with pytest.raises(StructuredDecisionError, match="2-64"):
        jev_question_spec(single_choice)
    partial_noul = build_question("voice", "noul", "Is?", {"true": "speech is present"}, 64, labeled=False)
    with pytest.raises(StructuredDecisionError, match="both true and false"):
        jev_question_spec(partial_noul)
    empty_noul = build_question("bad", "noul", "Is?", {"true": "  "}, 64, labeled=False)
    with pytest.raises(StructuredDecisionError, match="both true and false"):
        jev_question_spec(empty_noul)
    empty_instructions = build_question("bad", "noul", "   ", None, 64, labeled=False)
    with pytest.raises(StructuredDecisionError, match="instructions"):
        jev_question_spec(empty_instructions)
    too_many_levels = build_question("bad", "score", "Rate.", [f"level {i}" for i in range(11)], 64, labeled=False)
    with pytest.raises(StructuredDecisionError, match="2-10"):
        jev_question_spec(too_many_levels)
    with pytest.raises(StructuredDecisionError, match="2-2"):
        jev_question_spec(score, max_score_levels=2)
    three_choices = build_question("bad", "choice", "Which?", {"a": None, "b": None, "c": None}, 64, labeled=False)
    with pytest.raises(StructuredDecisionError, match="2-2"):
        jev_question_spec(three_choices, max_choice_options=2)
    unsupported = SimpleNamespace(
        id="bad",
        type=SimpleNamespace(name="predicate"),
        options=(),
        instructions="Is?",
    )
    with pytest.raises(StructuredDecisionError, match="choice, noul and score"):
        jev_question_spec(unsupported)


def test_processor_prompt_updates_expand_and_support_cached_audio():
    from vllm_omni.model_executor.models.qwen_audio_jev.processing import JevMultiModalProcessor

    class _OutKwargs:
        def __init__(self, data):
            self._data = data

        def get_data(self):
            return self._data

    processor = object.__new__(JevMultiModalProcessor)
    processor.info = SimpleNamespace(audio_token_ids=lambda: (248076, 248066))
    mm_items = SimpleNamespace(get_all_counts=lambda: {"audio": 2})
    updates = processor._get_prompt_updates(
        mm_items,
        {},
        _OutKwargs({"audio_token_counts": torch.tensor([3, 2])}),
    )
    assert len(updates) == 1
    assert updates[0].target == [248076]
    assert updates[0].replacement(0) == [248076, 248076, 248076]
    assert updates[0].replacement(1) == [248076, 248076]

    cached = processor._get_prompt_updates(mm_items, {}, _OutKwargs({}))
    assert len(cached) == 1
    with pytest.raises(ValueError, match="no token counts"):
        cached[0].replacement(0)


def test_async_omni_pooling_encode_and_admission():
    from vllm.exceptions import QueueOverflowError
    from vllm.outputs import PoolingOutput, PoolingRequestOutput
    from vllm.pooling_params import PoolingParams

    from vllm_omni.entrypoints.async_omni import AsyncOmni

    class _FakeOmni(AsyncOmni):
        def __init__(self):
            self.request_states = {"existing": object()}

        @property
        def vllm_config(self):
            return SimpleNamespace(scheduler_config=SimpleNamespace(max_num_queued_reqs=2))

        async def generate(self, prompt, sampling_params=None, request_id="", **kwargs):
            del prompt, sampling_params, kwargs
            yield SimpleNamespace(
                request_id=request_id,
                outputs=[PoolingOutput(data=torch.tensor([1.0, 2.0]))],
                prompt_token_ids=[1, 2, 3],
                num_cached_tokens=0,
                finished=True,
                error=None,
            )

    omni = _FakeOmni()
    omni.check_admission(1, "new")
    with pytest.raises(QueueOverflowError):
        omni.check_admission(2, "overflow")
    with pytest.raises(ValueError, match="positive"):
        omni.check_admission(0)

    async def collect():
        return [
            item
            async for item in omni.encode(
                {"prompt_token_ids": [1, 2, 3]},
                PoolingParams(task="token_classify"),
                "req-1",
            )
        ]

    outputs = asyncio.run(collect())
    assert len(outputs) == 1
    assert isinstance(outputs[0], PoolingRequestOutput)
    torch.testing.assert_close(outputs[0].outputs.data, torch.tensor([1.0, 2.0]))
    assert outputs[0].prompt_token_ids == [1, 2, 3]
    assert outputs[0].request_id == "req-1"


class _PromptTokenizer:
    def __init__(self):
        self.vocab = {
            AUDIO_PAD_TOKEN: 248076,
            DECISION_TOKEN: 248066,
            "<|audio_start|>": 248070,
            "<|audio_end|>": 248071,
            "<|im_start|>system\n": 248045,
            "<|im_end|>\n": 248046,
            "<|im_start|>user\n": 248045,
        }
        self.calls: list[str] = []

    def get_vocab(self):
        return dict(self.vocab)

    def encode(self, text: str) -> list[int]:
        self.calls.append(text)
        if text.startswith("<|im_start|>system\n"):
            return [1]
        mapping = {
            "<|im_start|>user\n": [2],
            "<|audio_start|>": [3],
            "<|audio_end|>": [4],
            DECISION_TOKEN: [5],
        }
        return mapping[text]


def test_prompt_builder_matches_checkpoint_protocol():
    tokenizer = _PromptTokenizer()
    audio_state = parse_audio_state("", 2)
    assert audio_state == {"audio": [{"id": "audio_0", "role": "input"}, {"id": "audio_1", "role": "input"}]}
    payload = build_jev_payload("q1", "noul", "Is there speech?", {"true": "yes", "false": "no"}, audio_state)
    ids = build_jev_prompt_ids(tokenizer, payload, 2, tokenizer.vocab[AUDIO_PAD_TOKEN])
    assert ids == [1, 2, 3, 248076, 4, 3, 248076, 4, 5]
    system_text = tokenizer.calls[0]
    prefix = "<|im_start|>system\nYou are an audio decision model. Base each answer on the supplied audio.\n\n"
    suffix = "<|im_end|>\n"
    assert system_text.startswith(prefix) and system_text.endswith(suffix)
    decoded = json.loads(system_text[len(prefix) : -len(suffix)])
    assert decoded == payload
    assert decoded["model"] == "qwen-audio-jev"
    assert decoded["state"] == audio_state
    assert decoded["questions"]["q1"]["type"] == "noul"

    reserved = build_jev_payload("q1", "noul", "contains <decide>", {"true": "yes", "false": "no"}, audio_state)
    with pytest.raises(Exception):
        build_jev_prompt_ids(tokenizer, reserved, 1, tokenizer.vocab[AUDIO_PAD_TOKEN])


def test_decision_probabilities_use_head_semantics():
    choice_probs = decision_probabilities("choice", torch.tensor([1.0, 2.0, 100.0]), 2)
    assert choice_probs == pytest.approx(torch.softmax(torch.tensor([1.0, 2.0]), dim=-1).tolist())
    score_probs = decision_probabilities("score", torch.tensor([0.0, 0.0]), 2)
    assert score_probs == pytest.approx([0.5, 0.5])
    noul_probs = decision_probabilities("noul", torch.tensor([0.0]), 1)
    assert noul_probs == pytest.approx([0.5, 0.5])
    true_prob = decision_probabilities("noul", torch.tensor([2.0]), 1)[0]
    assert true_prob == pytest.approx(float(torch.sigmoid(torch.tensor(2.0))))
    with pytest.raises(ValueError, match="logits"):
        decision_probabilities("choice", torch.tensor([0.0]), 2)
    with pytest.raises(ValueError, match="noul"):
        decision_probabilities("noul", torch.tensor([0.0, 0.0]), 1)


def test_decision_strategy_reads_all_three_question_types():
    from vllm.entrypoints.openai.decisions.question_types import build_question

    tokenizer = _PromptTokenizer()
    encoded_requests: list[tuple[dict, Any, str]] = []
    processed_prompts: list[dict] = []

    class _FakeEngine:
        def __init__(self):
            self.model_config = SimpleNamespace(
                hf_config=SimpleNamespace(max_choice_options=64, max_score_levels=10),
                max_model_len=2048,
            )

        async def encode(self, engine_input, pooling_params, request_id, **kwargs):
            encoded_requests.append((engine_input, pooling_params, request_id))
            spec = pooling_params.extra_kwargs[DECISION_SPEC_KEY]
            if spec["task"] == "choice":
                logits = torch.tensor([0.0, 1.0, 100.0])
            elif spec["task"] == "noul":
                logits = torch.tensor([1.2])
            else:
                logits = torch.tensor([1.0, 0.0])
            yield SimpleNamespace(outputs=SimpleNamespace(data=logits), error=None)

    async def process(prompt, timestamp):
        del timestamp
        processed_prompts.append(dict(prompt))
        return {
            "type": "multimodal",
            "prompt_token_ids": list(prompt["prompt_token_ids"]) + [9],
            "multi_modal_data": prompt["multi_modal_data"],
        }

    class _FakeConnector:
        async def fetch_audio_async(self, url):
            assert url == "https://example.test/clip.wav"
            return "waveform", SAMPLE_RATE

    engine = _FakeEngine()
    context = SimpleNamespace(
        engine_client=engine,
        online_renderer=SimpleNamespace(
            renderer=SimpleNamespace(get_tokenizer=lambda: tokenizer, process_for_engine_async=process)
        ),
    )
    strategy = JevDecisionStrategy(context)
    strategy.__dict__["_connector"] = _FakeConnector()

    questions = [
        build_question("sound", "choice", "Which?", {"speech": "speech", "music": "music"}, 64, labeled=False),
        build_question("voice", "noul", "Is there speech?", None, 64, labeled=False),
        build_question("quality", "score", "Rate.", ["poor", "good"], 64, labeled=False),
    ]
    assert strategy.num_requests(questions) == 1
    assert strategy.limits().max_options == 64
    reads = asyncio.run(
        strategy.read(
            questions,
            None,
            "",
            request_id="decision-test",
            chat_template_kwargs=None,
            lora_request=None,
            priority=0,
            media={"audio": ["https://example.test/clip.wav"]},
        )
    )
    assert len(reads) == 3
    assert reads[0].probs == pytest.approx(torch.softmax(torch.tensor([0.0, 1.0]), dim=-1).tolist())
    noul_true = float(torch.sigmoid(torch.tensor(1.2)))
    assert reads[1].probs == pytest.approx([noul_true, 1.0 - noul_true])
    assert reads[2].probs == pytest.approx(torch.softmax(torch.tensor([1.0, 0.0]), dim=-1).tolist())
    assert all(read.label_mass == 1.0 and read.argmax_is_label for read in reads)
    assert len(encoded_requests) == 3
    for index, (engine_input, pooling_params, request_id) in enumerate(encoded_requests):
        assert request_id == f"decision-test-{index}"
        assert pooling_params.task == "token_classify"
        prompt_token_ids = processed_prompts[index]["prompt_token_ids"]
        assert reads[index].input_tokens == len(prompt_token_ids) + 1
        assert prompt_token_ids[-2:] == [4, 5]
        assert prompt_token_ids.count(248076) == 1
        assert engine_input["multi_modal_data"] is processed_prompts[index]["multi_modal_data"]
        assert engine_input["multi_modal_data"]["audio"] == [("waveform", SAMPLE_RATE)]
    assert encoded_requests[0][1].extra_kwargs == {DECISION_SPEC_KEY: {"task": "choice", "num_options": 2}}
    assert encoded_requests[1][1].extra_kwargs == {DECISION_SPEC_KEY: {"task": "noul", "num_options": 1}}
    assert encoded_requests[2][1].extra_kwargs == {DECISION_SPEC_KEY: {"task": "score", "num_options": 2}}


def test_decision_strategy_uses_configured_head_widths():
    from vllm.entrypoints.openai.decisions.question_types import StructuredDecisionError, build_question

    tokenizer = _PromptTokenizer()
    context = SimpleNamespace(
        engine_client=SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(max_choice_options=4, max_score_levels=2),
                max_model_len=2048,
            )
        ),
        online_renderer=SimpleNamespace(renderer=SimpleNamespace(get_tokenizer=lambda: tokenizer)),
    )

    class _Connector:
        async def fetch_audio_async(self, url):
            assert url == "https://example.test/clip.wav"
            return "waveform", SAMPLE_RATE

    strategy = JevDecisionStrategy(context)
    strategy.__dict__["_connector"] = _Connector()
    assert strategy.limits().max_options == 4
    score = build_question("quality", "score", "Rate.", ["poor", "fair", "good"], 64, labeled=False)
    with pytest.raises(StructuredDecisionError, match="2-2"):
        asyncio.run(
            strategy.read(
                [score],
                None,
                "",
                request_id="decision-test",
                chat_template_kwargs=None,
                lora_request=None,
                priority=0,
                media={"audio": ["https://example.test/clip.wav"]},
            )
        )


def test_decision_strategy_rejects_prompt_over_length_after_audio_expansion():
    from vllm.entrypoints.openai.decisions.question_types import StructuredDecisionError, build_question

    tokenizer = _PromptTokenizer()
    question = build_question("voice", "noul", "Is there speech?", None, 64, labeled=False)
    payload = build_jev_payload(
        question.id,
        "noul",
        question.instructions,
        {"true": "The proposition in the question is true.", "false": "The proposition in the question is false."},
        parse_audio_state("", 1),
    )
    prompt_ids = build_jev_prompt_ids(tokenizer, payload, 1, tokenizer.vocab[AUDIO_PAD_TOKEN])
    max_len = len(prompt_ids)
    context = SimpleNamespace(
        engine_client=SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(max_choice_options=64, max_score_levels=10),
                max_model_len=max_len,
            )
        ),
        online_renderer=SimpleNamespace(renderer=SimpleNamespace(get_tokenizer=lambda: tokenizer)),
    )

    class _Connector:
        async def fetch_audio_async(self, url):
            del url
            return "waveform", SAMPLE_RATE

    async def process(prompt, timestamp):
        del timestamp
        return {
            "type": "multimodal",
            "prompt_token_ids": [*prompt["prompt_token_ids"], 9],
            "multi_modal_data": prompt["multi_modal_data"],
        }

    context.online_renderer.renderer.process_for_engine_async = process
    strategy = JevDecisionStrategy(context)
    strategy.__dict__["_connector"] = _Connector()
    with pytest.raises(StructuredDecisionError, match="expanded prompt"):
        asyncio.run(
            strategy.read(
                [question],
                None,
                "",
                request_id="decision-test",
                chat_template_kwargs=None,
                lora_request=None,
                priority=0,
                media={"audio": ["https://example.test/clip.wav"]},
            )
        )


def test_decision_strategy_rejects_missing_or_extra_media():
    tokenizer = _PromptTokenizer()
    context = SimpleNamespace(
        engine_client=SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(max_choice_options=64, max_score_levels=10),
                max_model_len=2048,
            )
        ),
        online_renderer=SimpleNamespace(renderer=SimpleNamespace(get_tokenizer=lambda: tokenizer)),
    )
    strategy = JevDecisionStrategy(context)
    strategy.__dict__["_connector"] = SimpleNamespace(fetch_audio_async=None)
    common = {
        "request_id": "decision-test",
        "chat_template_kwargs": None,
        "lora_request": None,
        "priority": 0,
    }
    with pytest.raises(Exception, match="one or two audio clips"):
        asyncio.run(strategy.read([], None, "", media={}, **common))
    with pytest.raises(Exception, match="only takes audio"):
        asyncio.run(strategy.read([], None, "", media={"audio": ["a"], "image": ["b"]}, **common))
