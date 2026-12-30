# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU regression tests for MiniCPM-o 5.5 Stage 0."""

import weakref
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.duplex_sampling import DuplexSamplingRow
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import (
    MiniCPMO45OmniForConditionalGeneration as Base,
)
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.canvas import Canvas
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.config import DuplexOptions
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.sampling import SpokenHistory, UnitSampler, _penalize
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.tool_sampling import SlotDecoder

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

SAMPLER = UnitSampler(0, 1, 2, 3, (10,), frozenset(range(4)))
DECODER = SlotDecoder(4, 5, 6, 7, frozenset({8}), abort=9)


@pytest.fixture
def model():
    pytest.importorskip("vllm.model_executor.models.minicpmo5_5", exc_type=ModuleNotFoundError)
    from vllm_omni.model_executor.models.minicpmo_5_5.thinker import MiniCPMO55OmniForConditionalGeneration as Thinker

    model = Thinker.__new__(Thinker)
    torch.nn.Module.__init__(model)
    model.vllm_config = SimpleNamespace(model_config=SimpleNamespace(session_mode="duplex"))
    model._sampling_graphs = None
    model._prefill_graphs = None
    model.unit_sampler = SAMPLER
    model.slot_decoder = DECODER
    model._minicpmo45_native_duplex_token_ids_cache = dict(
        unit_token_id=13, listen_token_id=0, speak_token_id=1, chunk_eos_token_id=2, turn_eos_token_id=3
    )
    sessions = {
        name: SimpleNamespace(
            options=DuplexOptions(slot_protocol=tools),
            tools_enabled=tools,
            current_turn_ended=True,
            pending_speech_context=False,
            generated_tokens=[],
            pending_terminator_token=6,
        )
        for name, tools in (("plain", False), ("tool", True))
    }
    model._minicpmo45_duplex_data_plane_helper = SimpleNamespace(
        sessions=sessions, image_start_token_id=20, image_end_token_id=21
    )
    model._minicpmo45_duplex_row_sessions = {0: "plain", 1: "tool"}
    return model


def test_turn_image_positions_match_native_canvas(model):
    from vllm.multimodal.inputs import (
        MultiModalBatchedField,
        MultiModalFeatureSpec,
        MultiModalFieldElem,
        MultiModalKwargsItem,
        PlaceholderRange,
    )

    from vllm_omni.model_executor.models.minicpmo_5_5.thinker import DuplexThinker

    thinker = DuplexThinker.__new__(DuplexThinker)
    torch.nn.Module.__init__(thinker)
    thinker._uses_canvas_mrope = True
    thinker._canvas_special_ids = dict(im_start_id=20, im_end_id=21, slice_start_id=22, slice_end_id=23, newline_id=24)
    model.thinker = thinker
    tokens = [1, 20, *([0] * 6), 21, 2]
    sizes = MultiModalFieldElem(data=torch.tensor([[8, 12]]), field=MultiModalBatchedField())
    image = MultiModalFeatureSpec(
        data=MultiModalKwargsItem({"tgt_sizes": sizes}),
        modality="image",
        identifier="image",
        mm_position=PlaceholderRange(offset=2, length=6),
    )
    expected, delta = thinker.get_mrope_input_positions(tokens, [image])
    assert delta != 0
    positions, duplex_delta = model.get_mrope_input_positions(tokens, [image])
    assert duplex_delta == 0
    torch.testing.assert_close(positions, torch.arange(len(tokens)).expand(3, -1))
    model.vllm_config.model_config.session_mode = "turn"
    positions, actual_delta = model.get_mrope_input_positions(tokens, [image])
    assert actual_delta == delta
    torch.testing.assert_close(positions, expected)


@pytest.mark.parametrize("budget", [3, 24])
def test_spoken_budget(budget):
    ids = [1]
    opts = DuplexOptions(temperature=0, max_new_speak_tokens_per_chunk=budget)
    while ids[-1] != 2 and len(ids) <= budget:
        ids.append(DECODER.sample(torch.arange(12).float(), ids, SAMPLER, opts, None))
    assert ids == [1] + [11] * (budget - 2) + [2]


@pytest.mark.parametrize("row", [0, 1])
def test_same_spoken_limit_with_and_without_tools(model, row):
    state = model._minicpmo45_duplex_state_for_row(row)
    state.options = DuplexOptions(temperature=0, max_new_speak_tokens_per_chunk=3, slot_protocol=bool(row))
    meta = SimpleNamespace(output_token_ids=[[1], [1]], generators={})
    scores = torch.zeros(12)
    scores[[0, 1]] = 100
    scores[11] = 20
    assert model._sample_unit(scores, meta, row) == 11
    meta.output_token_ids[row].append(11)
    assert model._sample_unit(scores, meta, row) == SAMPLER.chunk_eos
    meta.output_token_ids[row] = [SAMPLER.speak]
    scores[SAMPLER.turn_eos] = 200
    assert model._sample_unit(scores, meta, row) == SAMPLER.turn_eos
    meta.output_token_ids[row].append(SAMPLER.turn_eos)
    assert model._sample_unit(scores, meta, row) == SAMPLER.chunk_eos


@pytest.mark.parametrize("prefix", [[1], [1, 2, 4, 5]])
def test_slot_masks(prefix):
    scores = torch.zeros(12)
    scores[[0, 1, 4, 5, 6, 7, 10]] = 100
    if len(prefix) == 1:
        scores[[8, 9]] = 100
    else:
        scores[[2, 3]] = 100
    scores[11] = 20
    assert DECODER.sample(scores, prefix, SAMPLER, DuplexOptions(top_k=1), None) == 11


@pytest.mark.parametrize("missing", [None, 99])
def test_missing_marker(missing):
    tokenizer = SimpleNamespace(
        unk_token_id=99, convert_tokens_to_ids=lambda s: missing if s == "</ai_non_spoken_slot>" else 1
    )
    with pytest.raises(ValueError, match="ai_non_spoken_slot"):
        SlotDecoder.from_tokenizer(tokenizer)


def test_idle_camera_waits_for_speech(model):
    state = model._minicpmo45_duplex_state_for_row(0)
    row = DuplexSamplingRow(0, "r", "plain", 1, {"is_speech": False, "video_frames": ["frame"]}, None)
    scores = torch.zeros(1, 12)
    scores[0, SAMPLER.speak] = 100
    meta = SimpleNamespace(output_token_ids=[[]], generators={})
    model.prepare_duplex_sampling(scores, meta, (row,))
    output = model._sample_minicpmo45_native_duplex_stage0(scores, meta, duplex_rows=[0])
    assert output.sampled_token_ids.item() == SAMPLER.listen
    assert state.pending_terminator_token == SAMPLER.listen
    assert state.current_turn_ended


@pytest.mark.parametrize(
    "payload,ended,pending,expected",
    [
        ({"is_speech": True}, True, False, SAMPLER.speak),
        ({"is_speech": False}, True, True, SAMPLER.speak),
        ({"is_speech": False}, False, False, SAMPLER.speak),
        ({"is_speech": False, "open_assistant_turn": True}, True, False, SAMPLER.speak),
        ({"is_speech": False, "force_listen": True}, False, True, SAMPLER.listen),
        ({}, True, False, SAMPLER.speak),
    ],
)
def test_silence_gate_respects_turn_state(model, payload, ended, pending, expected):
    state = model._minicpmo45_duplex_state_for_row(0)
    state.current_turn_ended = ended
    state.pending_speech_context = pending
    row = DuplexSamplingRow(0, "r", "plain", 1, payload, None)
    scores = torch.zeros(1, 12)
    meta = SimpleNamespace(output_token_ids=[[]], generators={})
    model.prepare_duplex_sampling(scores, meta, (row,))
    assert model._sample_unit(scores[0], meta, 0) == expected


def test_mixed_silent_rows_keep_tool_decision(model):
    rows = [DuplexSamplingRow(i, name, name, 1, {"is_speech": False}, None) for i, name in enumerate(("plain", "tool"))]
    scores = torch.zeros(2, 12)
    meta = SimpleNamespace(output_token_ids=[[], []], generators={})
    model.prepare_duplex_sampling(scores, meta, rows)
    output = model._sample_minicpmo45_native_duplex_stage0(scores, meta, duplex_rows=[0, 1])
    assert output.sampled_token_ids.tolist() == [[SAMPLER.listen], [SAMPLER.speak]]


def test_proactive_silent_turn(model):
    state = model._minicpmo45_duplex_state_for_row(0)
    state.options = DuplexOptions(slot_protocol=False, allow_proactive_speech=True)
    row = DuplexSamplingRow(0, "r", "plain", 1, {"is_speech": False}, None)
    scores = torch.zeros(1, 12)
    meta = SimpleNamespace(output_token_ids=[[]], generators={})

    def step():
        model.prepare_duplex_sampling(scores, meta, (row,))
        output = model._sample_minicpmo45_native_duplex_stage0(scores, meta, duplex_rows=[0])
        meta.output_token_ids[0].append(output.sampled_token_ids.item())

    step()
    scores[0, 3] = 100
    step()
    assert model._minicpmo45_duplex_state_for_row(0).current_turn_ended
    scores[0, 11] = 200
    step()
    assert meta.output_token_ids == [[1, 3, 2]]


def test_mixed_lookahead(model):
    meta = SimpleNamespace(output_token_ids=[[2, -1], [1, 2, 4, 5, 8, 6, -1]], generators={})
    scores = torch.arange(12).float().repeat(2, 1)

    def step():
        return (
            model._sample_minicpmo45_native_duplex_stage0(scores, meta, duplex_rows=[0, 1])
            .sampled_token_ids.flatten()
            .tolist()
        )

    assert step() == [2, 6]
    state = model._minicpmo45_duplex_state_for_row(1)
    meta.output_token_ids[1] = [1, 2, 4, 5]
    assert step() == [2, 11]
    assert state.pending_terminator_token is None
    assert state.generated_tokens == []
    meta.output_token_ids[1].append(8)
    assert step() == [2, 6]
    assert state.pending_terminator_token == 6


@pytest.mark.parametrize("window", [1, 3, 5])
def test_spoken_history_matches_unique_window(window):
    options = DuplexOptions(repetition_window_size=window, repetition_penalty=2)
    logits = torch.tensor([0.0, -4.0, 8.0, 2.0, -6.0])
    history = SpokenHistory([], window, logits)
    tokens = []
    for token in [1, 2, 1, 3, 2, 2, 4, 3, 3, 1, 4, 4]:
        history.append(token)
        tokens.append(token)
        assert history.tokens == tokens[-window:]
        assert sorted(history.ids.tolist()) == sorted(set(tokens[-window:]))
        actual, expected = logits.clone(), logits.clone()
        _penalize(actual, history, options)
        _penalize(expected, tokens, options)
        assert torch.equal(actual, expected)


def test_spoken_history_does_not_upload_per_token(monkeypatch):
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex import sampling

    def unexpected_upload(*args, **kwargs):
        pytest.fail("Unexpected repetition history upload")

    monkeypatch.setattr(sampling, "index_to_device", unexpected_upload)
    options = DuplexOptions(repetition_window_size=3)
    logits = torch.ones(10)
    history = SpokenHistory([], 3, logits)
    for token in [1, 2, 1, 3, 4, 3, 5]:
        history.append(token)
        _penalize(logits, history, options)


def test_spoken_history_restore_and_session_lifetime(model):
    options = DuplexOptions(repetition_window_size=2)
    logits = torch.zeros(20)
    state = model._minicpmo45_duplex_state_for_row(0)
    state.options = options
    state.generated_tokens = [1, 2, 3]
    first = SpokenHistory.for_session(state, logits)
    assert first.ids.tolist() == [2, 3]
    assert SpokenHistory.for_session(state, logits) is first
    first.append(4)
    assert state.generated_tokens == [3, 4]
    assert sorted(first.ids.tolist()) == [3, 4]
    state.options = DuplexOptions(repetition_window_size=1)
    resized = SpokenHistory.for_session(state, logits)
    resized.append(5)
    assert state.generated_tokens == [5]
    assert resized.ids.tolist() == [5]
    state.generated_tokens = [4, 4]
    assert SpokenHistory.for_session(state, logits).ids.tolist() == [4]
    other = model._minicpmo45_duplex_state_for_row(1)
    assert SpokenHistory.for_session(other, logits).ids.numel() == 0
    buffer = weakref.ref(state.spoken_history.buffer)
    del state
    model.thinker = SimpleNamespace()
    model._minicpmo45_duplex_request_sessions = {"request": "plain"}
    model.on_requests_finished(["request"])
    assert buffer() is None
    assert model._minicpmo45_duplex_state_for_row(1) is other


@pytest.mark.parametrize("kwargs", [{"repetition_window_size": 0}, {"repetition_penalty": 1}])
def test_disabled_spoken_penalty_skips_buffer(kwargs):
    state = SimpleNamespace(options=DuplexOptions(**kwargs), generated_tokens=[])
    assert SpokenHistory.for_session(state, torch.zeros(10)) is state.generated_tokens
    assert state.spoken_history is None


@pytest.mark.parametrize("row", [0, 1])
def test_spoken_sampling_reuses_buffer(model, row):
    state = model._minicpmo45_duplex_state_for_row(row)
    state.options = DuplexOptions(temperature=0, slot_protocol=False, repetition_penalty=2)
    scores = torch.zeros(13)
    scores[11], scores[12] = 9, 8
    meta = SimpleNamespace(output_token_ids=[[1], [1]], generators={})
    assert model._sample_unit(scores, meta, row) == 11
    buffer = state.spoken_history.buffer
    meta.output_token_ids[row].append(11)
    assert model._sample_unit(scores, meta, row) == 12
    assert state.spoken_history.buffer is buffer
    assert state.spoken_history.ids.tolist() == [11, 12]


def test_spoken_history_direct_caller():
    logits = torch.ones(5)
    with pytest.raises(ValueError, match="positive"):
        SpokenHistory([1], 0, logits)
    history = SpokenHistory([1, 2], 2, logits)
    _penalize(logits, history, DuplexOptions(repetition_window_size=1, repetition_penalty=2))
    assert logits.tolist() == [1, 1, 0.5, 1, 1]


def test_spoken_history_penalty_toggle(model):
    state = model._minicpmo45_duplex_state_for_row(0)
    meta = SimpleNamespace(output_token_ids=[[SAMPLER.speak]], generators={})
    scores = torch.zeros(13)
    for penalty, preferred, expected in [(2, 11, 11), (1, 12, 12), (2, 12, 11)]:
        state.options = DuplexOptions(
            temperature=0, slot_protocol=False, repetition_window_size=1, repetition_penalty=penalty
        )
        scores[11:13] = 8
        scores[preferred] = 9
        assert model._sample_unit(scores, meta, 0) == expected
        assert state.generated_tokens == [expected]
        assert (state.spoken_history is None) == (penalty == 1)


@pytest.mark.parametrize("row,generated", [(0, [1, 3]), (1, [0]), (1, [1, 2]), (1, [0, 4, 5, 8])])
def test_non_spoken_steps_skip_history(model, row, generated):
    meta = SimpleNamespace(output_token_ids=[generated, generated], generators={})
    model._sample_unit_token(torch.zeros(13), meta, row)
    state = model._minicpmo45_duplex_state_for_row(row)
    assert not hasattr(state, "spoken_history")
    assert state.generated_tokens == []


def test_tool_spoken_penalties(model):
    state = model._minicpmo45_duplex_state_for_row(1)
    state.options = DuplexOptions(temperature=0, repetition_penalty=2, length_penalty=2, repetition_window_size=1)
    state.generated_tokens = [11]
    scores = torch.zeros(13)
    scores[[3, 11, 12]] = torch.tensor([10.0, 9.0, 8.0])
    assert model._sample_unit(scores, SimpleNamespace(output_token_ids=[[], [1]], generators={}), 1) == 12
    assert state.generated_tokens == [12]


@pytest.mark.parametrize("dtype,expected", [("model", torch.bfloat16), ("float32", torch.float32)])
def test_tool_sampling_dtype(monkeypatch, dtype, expected):
    draws = []

    def draw(probs, num_samples, *, generator):
        draws.append(probs.dtype)
        return probs.argmax().reshape(1)

    monkeypatch.setattr(torch, "multinomial", draw)
    scores = torch.arange(12, dtype=torch.bfloat16)
    for prefix in ([1], [1, 2, 4, 5]):
        DECODER.sample(scores, prefix, SAMPLER, DuplexOptions(sampling_dtype=dtype), None)
    assert draws == [expected, expected]
    assert torch.isfinite(scores).all()


def test_forward_without_counts(model):
    model.thinker = lambda **kwargs: kwargs["positions"]
    positions = torch.arange(3)
    assert model.forward(None, positions, model_intermediate_buffer=[{}]) is positions


@pytest.mark.parametrize("case", ["slice", "build", "restart"])
def test_canvas_request(model, monkeypatch, case):
    state = model._minicpmo45_duplex_state_for_row(1)
    state.canvas = Canvas.build(5, -2, [11], [], 20, 21)
    state.canvas_identity = 0
    state.prepared_append_identity = int(case != "slice")
    state.prepared_input_token_ids = [20 if case == "build" else 11]
    info = {"success": True, "special_token_ids": {"unit_token_id": 13}}
    monkeypatch.setattr(Base, "preprocess", lambda self, ids, embeds, **kw: (ids, embeds, {"duplex": info}))
    _, _, updates = model.preprocess(
        torch.tensor([11]), duplex={"session_id": "tool", "payload": {}, "data_plane": True}
    )
    if case == "restart":
        assert updates["canvas_positions"].tolist() == [[0]] * 3
        assert info["special_token_ids"] == {
            "unit_token_id": 13,
            "duplex_tools_enabled": 1,
            "spoken_end_token_id": 4,
            "non_spoken_end_token_id": 6,
        }
    else:
        assert "request_error" in updates


@pytest.mark.parametrize("temperature", [0.0, 0.7])
@pytest.mark.parametrize("invalid", [float("nan"), torch.inf, -torch.inf])
def test_invalid_text_logits(temperature, invalid, monkeypatch):
    def unexpected_draw(*args, **kwargs):
        pytest.fail("Invalid probabilities reached multinomial")

    monkeypatch.setattr(torch, "multinomial", unexpected_draw)
    scores = torch.full((12,), -torch.inf)
    scores[0] = 1
    scores[11] = invalid
    opts = DuplexOptions(temperature=temperature)
    with pytest.raises(FloatingPointError):
        SAMPLER.text(scores, opts, [], (), None)
    with pytest.raises(FloatingPointError):
        DECODER.sample(scores, [1], SAMPLER, opts, None)


@pytest.mark.parametrize("temperature", [0.0, 0.7])
def test_no_text_after_boundary_mask(temperature):
    scores = torch.full((12,), -torch.inf)
    scores[10] = 1
    with pytest.raises(FloatingPointError):
        SAMPLER.text(scores, DuplexOptions(temperature=temperature), [], (), None)


@pytest.mark.parametrize("prefix,expected", [([], 0), ([1], 2), ([1, 2, 4, 5], 9)])
def test_invalid_tool_row_isolated(model, prefix, expected):
    scores = torch.zeros(2, 12)
    scores[0, 1] = 10
    scores[1] = torch.nan
    meta = SimpleNamespace(output_token_ids=[[], prefix], generators={})
    out = model._sample_minicpmo45_native_duplex_stage0(scores, meta, duplex_rows=[0, 1])
    assert out.sampled_token_ids.flatten().tolist() == [1, expected]


@pytest.mark.parametrize("marker", ["<tool_call>", "</tool_call>", "<|non_spoken_hold|>"])
def test_private_marker_only_in_non_spoken(marker):
    ids = {"<|listen|>": 0, "<|speak|>": 1, "<|chunk_eos|>": 2, "<|turn_eos|>": 3, "<|tts_pad|>": 10, marker: 12}
    sampler = UnitSampler.from_tokenizer(SimpleNamespace(unk_token_id=None, convert_tokens_to_ids=ids.get))
    scores = torch.arange(13).float()
    opts = DuplexOptions(temperature=0)
    assert sampler.text(scores, opts, [], (), None) == 11
    assert DECODER.sample(scores, [1], sampler, opts, None) == 11
    assert DECODER.sample(scores, [1, 2, 4, 5], sampler, opts, None) == 12


@pytest.mark.parametrize("size,max_slices,expected", [((448, 224), 1, 66), ((896, 448), 9, 194)])
@pytest.mark.parametrize("marker", ["<|image_pad|>", "(<image>./</image>)"])
def test_turn_image_placeholders_follow_processed_grids(model, mocker, size, max_slices, expected, marker):
    from PIL import Image
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from transformers import PretrainedConfig, PreTrainedTokenizerFast
    from vllm.config import ModelConfig
    from vllm.config.multimodal import MultiModalConfig
    from vllm.multimodal.processing import InputProcessingContext
    from vllm.multimodal.processing.context import TimingContext
    from vllm.multimodal.processing.inputs import ProcessorInputs

    config = PretrainedConfig(
        vision_config=PretrainedConfig(patch_size=14),
        slice_config=PretrainedConfig(scale_resolution=448, max_slice_nums=9),
        downsample_mode="16x",
        insert_layer_id=1,
        hidden_size=8,
    )
    mm = MultiModalConfig(limit_per_prompt={"image": 1})
    mc = mocker.Mock(spec=ModelConfig, model="test", hf_config=config, multimodal_config=mm, dtype=torch.float32)
    mc.get_multimodal_config.return_value = mm
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(WordLevel({"<unk>": 0}, unk_token="<unk>")))
    assert model.get_placeholder_str("image", 0) == "<|image_pad|>"
    assert model.get_placeholder_str("video", 0) == "<|video_pad|>"
    tokenizer.add_tokens(
        ["(<image>./</image>)", "(<video>./</video>)", "<|image_pad|>", "<|video_pad|>"], special_tokens=True
    )
    proc = model._processor_factory.build_processor(InputProcessingContext(mc, tokenizer))
    items = proc.info.parse_mm_data({"image": [Image.new("RGB", size)]}, validate=False)
    inputs = ProcessorInputs(tokenizer.encode(marker), items, hf_processor_mm_kwargs={"max_slice_nums": max_slices})
    result = proc.apply(inputs, TimingContext(enabled=False))
    grids = result["mm_kwargs"]["image"][0]["tgt_sizes"].data
    assert result["mm_placeholders"]["image"][0].get_num_embeds() == grids.prod(-1).sum().item() // 16 == expected


def test_turn_checkpoint_prompt_ranges(model, mocker):
    """Run the 5.5 vendored processor with a local checkpoint, without loading model weights."""
    import os

    import numpy as np
    from PIL import Image
    from transformers import AutoConfig, AutoTokenizer
    from vllm.config import ModelConfig
    from vllm.config.multimodal import MultiModalConfig
    from vllm.model_executor.models.minicpmo5_5 import MiniCPMO5_5, MiniCPMO5_5ImageProcessor
    from vllm.multimodal.processing import InputProcessingContext
    from vllm.multimodal.processing.context import TimingContext
    from vllm.multimodal.processing.inputs import ProcessorInputs
    from vllm.transformers_utils.processors.minicpmo import MiniCPMOProcessor

    path = os.environ.get("MINICPMO_5_5_MODEL_PATH")
    if not path:
        pytest.skip("Set MINICPMO_5_5_MODEL_PATH to a local MiniCPM-o 5.5 checkpoint")
    config = AutoConfig.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(path, trust_remote_code=True, local_files_only=True)
    mm = MultiModalConfig(limit_per_prompt={"image": 1, "video": 1, "audio": 1})
    mc = mocker.Mock(
        spec=ModelConfig,
        model=path,
        revision=None,
        trust_remote_code=True,
        hf_config=config,
        multimodal_config=mm,
        dtype=torch.bfloat16,
        session_mode="turn",
    )
    mc.get_multimodal_config.return_value = mm
    mc.get_inputs_embeds_size.return_value = config.text_config.hidden_size
    proc = model._processor_factory.build_processor(InputProcessingContext(mc, tokenizer))
    hf = proc.info.get_hf_processor()
    assert isinstance(hf, MiniCPMOProcessor)
    assert isinstance(hf.image_processor, MiniCPMO5_5ImageProcessor)
    data = {
        "image": [Image.new("RGB", (448, 224))],
        "video": [np.zeros((2, 224, 448, 3), dtype=np.uint8)],
        "audio": [np.zeros(32_000, dtype=np.float32)],
    }
    markers = [MiniCPMO5_5.get_placeholder_str(modality, 0) for modality in data]
    assert markers == [model.get_placeholder_str(modality, 0) for modality in data]
    template = tokenizer.apply_chat_template(
        [{"role": "user", "content": [{"type": "image"}, {"type": "audio"}]}],
        tokenize=False,
        add_generation_prompt=True,
    )
    for prompt, modalities in [
        ("\n".join(markers), ["image", "video", "audio"]),
        ("(<image>./</image>)\n(<video>./</video>)\n<audio>./</audio>", ["image", "video", "audio"]),
        (template, ["image", "audio"]),
    ]:
        items = proc.info.parse_mm_data({m: data[m] for m in modalities}, validate=False)
        inputs = ProcessorInputs(
            tokenizer.encode(prompt, add_special_tokens=False),
            items,
            hf_processor_mm_kwargs={"max_slice_nums": 1, "chunk_input": True, "use_tts": True},
        )
        result = proc.apply(inputs, TimingContext(enabled=False))
        ids = result["prompt_token_ids"]
        end = 0
        for modality in modalities:
            (span,) = result["mm_placeholders"][modality]
            assert end <= span.offset
            end = span.offset + span.length
            if modality == "audio":
                expected = 2 * (50 // config.audio_pool_step)
                token = "<unk>"
                assert ids[span.offset : end].count(tokenizer.audio_start_id) == 2
                assert ids[span.offset : end].count(tokenizer.audio_end_id) == 2
            else:
                key = "tgt_sizes" if modality == "image" else "video_tgt_sizes"
                grids = result["mm_kwargs"][modality][0][key].data
                expected = grids.prod(-1).sum().item() // 16
                token = f"<|{modality}_pad|>"
            assert (
                span.get_num_embeds()
                == ids[span.offset : end].count(tokenizer.convert_tokens_to_ids(token))
                == expected
            )
        assert ids[-4:] == tokenizer.convert_tokens_to_ids(["<|spk_bos|>", "<|spk|>", "<|spk_eos|>", "<|tts_bos|>"])


def test_unit_sampler_binary_probabilities_parity_and_single_transfer(monkeypatch):
    import math

    import numpy as np

    tie_logit = math.log(float(np.float32(0.3)) / (1.0 - float(np.float32(0.3))))
    logits = torch.tensor(
        [
            [2.0, 0.0, 0.0, 0.0],
            [0.0, tie_logit, 0.0, 0.0],
            [0.0, tie_logit + 1e-4, 0.0, 0.0],
            [-1.0, 3.0, 0.0, 0.0],
            [0.0, float("nan"), 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    opts_f32 = DuplexOptions(sampling_dtype="float32", ls_speak_threshold=0.3)
    opts_model = DuplexOptions(sampling_dtype="model", ls_speak_threshold=0.3)
    opts_hi = DuplexOptions(sampling_dtype="float32", ls_speak_threshold=0.9)

    assert SAMPLER.binary_probabilities(logits, []) == []

    sync_calls = {"tolist": 0, "item": 0}
    orig_tolist = torch.Tensor.tolist
    orig_item = torch.Tensor.item

    def count_tolist(self):
        sync_calls["tolist"] += 1
        return orig_tolist(self)

    def count_item(self):
        sync_calls["item"] += 1
        return orig_item(self)

    monkeypatch.setattr(torch.Tensor, "tolist", count_tolist)
    monkeypatch.setattr(torch.Tensor, "item", count_item)
    probs = SAMPLER.binary_probabilities(logits, [0, 1, 2, 3, 4])
    assert sync_calls == {"tolist": 1, "item": 0}
    sync_calls["tolist"] = sync_calls["item"] = 0
    sparse_probs = SAMPLER.binary_probabilities(logits, [0, 2, 4])
    assert sync_calls == {"tolist": 1, "item": 0}
    sync_calls["tolist"] = sync_calls["item"] = 0
    neg_probs = SAMPLER.binary_probabilities(logits, [-2, -1])
    assert sync_calls == {"tolist": 1, "item": 0}
    sync_calls["tolist"] = sync_calls["item"] = 0
    wrap_probs = SAMPLER.binary_probabilities(logits, [-1, 0])
    assert sync_calls == {"tolist": 1, "item": 0}
    sync_calls["tolist"] = sync_calls["item"] = 0
    single_prob = SAMPLER.binary_probabilities(logits, [2])
    assert sync_calls == {"tolist": 0, "item": 1}
    monkeypatch.undo()

    assert sparse_probs[0] == probs[0] and sparse_probs[1] == probs[2] and math.isnan(sparse_probs[2])
    assert neg_probs[0] == probs[3] and math.isnan(neg_probs[1])
    assert math.isnan(wrap_probs[0]) and wrap_probs[1] == probs[0]
    assert single_prob == [probs[2]]

    for idx, opts in ((0, opts_f32), (1, opts_f32), (1, opts_model), (2, opts_f32), (3, opts_model), (3, opts_hi)):
        assert SAMPLER.resolve_binary(probs[idx], opts) == SAMPLER.decision(logits[idx], opts, [], None)
    assert SAMPLER.resolve_binary(probs[1], opts_f32) == SAMPLER.listen
    assert SAMPLER.resolve_binary(probs[1], opts_model) == SAMPLER.speak
    assert SAMPLER.resolve_binary(probs[2], opts_f32) == SAMPLER.speak
    with pytest.raises(FloatingPointError, match="Invalid listen/speak logits"):
        SAMPLER.resolve_binary(probs[4], opts_f32)

    bf16_logits = logits[:4].to(torch.bfloat16)
    bf16_probs = SAMPLER.binary_probabilities(bf16_logits, [0, 1, 2, 3])
    for idx in range(4):
        assert SAMPLER.resolve_binary(bf16_probs[idx], opts_f32) == SAMPLER.decision(
            bf16_logits[idx], opts_f32, [], None
        )


def _make_session_state(*, tools: bool = False, ended: bool = True, pending: bool = False, options=None):
    return SimpleNamespace(
        options=options or DuplexOptions(slot_protocol=tools),
        tools_enabled=tools,
        current_turn_ended=ended,
        pending_speech_context=pending,
        generated_tokens=[],
        pending_terminator_token=None,
    )


@pytest.mark.parametrize("with_tools", [False, True])
def test_batch_binary_decisions_mixed_sessions_and_single_host_sync(model, monkeypatch, with_tools):
    """Batch compatible binary rows in one D2H sync while preserving mixed-session semantics and RNG order."""
    sessions = {
        "forced_listen": _make_session_state(tools=False, ended=False),
        "continuing": _make_session_state(tools=with_tools, ended=False),
        "silent_gate": _make_session_state(tools=False, ended=True),
        "binary_speak": _make_session_state(tools=with_tools, ended=True),
        "non_binary": _make_session_state(
            tools=False,
            ended=True,
            options=DuplexOptions(slot_protocol=False, ls_decision_mode="binary_sample", top_k=1),
        ),
        "binary_listen": _make_session_state(
            tools=False, ended=True, options=DuplexOptions(slot_protocol=False, ls_speak_threshold=0.8)
        ),
        "binary_nan": _make_session_state(tools=with_tools, ended=True),
        "stochastic_text": _make_session_state(
            tools=False, ended=False, options=DuplexOptions(slot_protocol=False, temperature=0.7)
        ),
        "closed_lookahead": _make_session_state(tools=with_tools, ended=True),
    }
    session_names = list(sessions)
    payloads = [
        {"force_listen": True},
        {"is_speech": False},
        {"is_speech": False},
        {"is_speech": True},
        {"is_speech": True},
        {"is_speech": True},
        {"is_speech": True},
        {},
        {},
    ]
    rows = [DuplexSamplingRow(i, f"r{i}", name, 1, payloads[i], None) for i, name in enumerate(session_names)]
    model._minicpmo45_duplex_data_plane_helper = SimpleNamespace(
        sessions=sessions, image_start_token_id=20, image_end_token_id=21
    )
    model._minicpmo45_duplex_row_sessions = dict(enumerate(session_names))

    scores = torch.zeros(9, 12, dtype=torch.bfloat16)
    scores[0, SAMPLER.speak] = 50.0
    scores[1, SAMPLER.listen] = 50.0
    scores[2, SAMPLER.speak] = 50.0
    scores[3, SAMPLER.speak] = 3.0
    scores[4, SAMPLER.speak] = 4.0
    scores[5, SAMPLER.speak] = 0.5
    scores[6, SAMPLER.speak] = float("nan")
    scores[7, 11] = 2.0
    scores[7, 9] = 1.5
    closed_history = [1, 2, 4, 5, 8, 6, -1] if with_tools else [2, -1]
    output_token_ids = [[], [], [], [], [], [], [], [SAMPLER.speak], closed_history]

    serial_meta = SimpleNamespace(
        output_token_ids=output_token_ids,
        generators={7: torch.Generator().manual_seed(1234)},
    )
    model.prepare_duplex_sampling(scores, serial_meta, rows)
    expected_stochastic = model._sample_unit(scores[7], serial_meta, 7)
    sessions["stochastic_text"].generated_tokens = []

    meta = SimpleNamespace(
        output_token_ids=output_token_ids,
        generators={7: torch.Generator().manual_seed(1234)},
    )
    model.prepare_duplex_sampling(scores, meta, rows)

    batched_calls: list[list[int]] = []
    orig_binary_probs = UnitSampler.binary_probabilities
    orig_decision = UnitSampler.decision

    def spy_binary_probs(self, logits, row_idxs):
        batched_calls.append(list(row_idxs))
        return orig_binary_probs(self, logits, row_idxs)

    def guard_decision(self, logits, options, history, generator):
        if options.ls_decision_mode == "binary":
            pytest.fail("Binary rows must use batched path, not per-row decision()")
        return orig_decision(self, logits, options, history, generator)

    monkeypatch.setattr(UnitSampler, "binary_probabilities", spy_binary_probs)
    monkeypatch.setattr(UnitSampler, "decision", guard_decision)

    out = model._sample_minicpmo45_native_duplex_stage0(scores, meta, duplex_rows=list(range(9)))
    expected_closed = 6 if with_tools else 2
    assert out.sampled_token_ids.flatten().tolist() == [
        SAMPLER.listen,
        SAMPLER.speak,
        SAMPLER.listen,
        SAMPLER.speak,
        SAMPLER.speak,
        SAMPLER.listen,
        SAMPLER.listen,
        expected_stochastic,
        expected_closed,
    ]
    assert batched_calls == [[3, 5, 6]]
    assert hasattr(sessions["binary_speak"], "decision_history")
    assert hasattr(sessions["binary_listen"], "decision_history")
    assert hasattr(sessions["binary_nan"], "decision_history")
    assert not hasattr(sessions["forced_listen"], "decision_history")
    assert not hasattr(sessions["continuing"], "decision_history")
    assert not hasattr(sessions["silent_gate"], "decision_history")
    assert sessions["non_binary"].decision_history == [1]
    assert sessions["binary_speak"].current_turn_ended is False
    assert sessions["binary_listen"].pending_terminator_token == SAMPLER.listen
    assert sessions["binary_nan"].pending_terminator_token == (None if with_tools else SAMPLER.listen)


def test_batch_binary_decisions_zero_sync_when_all_rows_fixed(model, monkeypatch):
    sessions = {
        "s0": _make_session_state(tools=False, ended=True),
        "s1": _make_session_state(tools=False, ended=False),
    }
    rows = [
        DuplexSamplingRow(0, "r0", "s0", 1, {"force_listen": True}, None),
        DuplexSamplingRow(1, "r1", "s1", 1, {"is_speech": False}, None),
    ]
    model._minicpmo45_duplex_data_plane_helper = SimpleNamespace(
        sessions=sessions, image_start_token_id=20, image_end_token_id=21
    )
    model._minicpmo45_duplex_row_sessions = {0: "s0", 1: "s1"}
    scores = torch.zeros(2, 12)
    meta = SimpleNamespace(output_token_ids=[[], []], generators={})
    model.prepare_duplex_sampling(scores, meta, rows)

    monkeypatch.setattr(
        UnitSampler,
        "binary_probabilities",
        lambda self, *args, **kwargs: pytest.fail("Fixed-decision batch must not transfer probabilities"),
    )
    out = model._sample_minicpmo45_native_duplex_stage0(scores, meta, duplex_rows=[0, 1])
    assert out.sampled_token_ids.flatten().tolist() == [SAMPLER.listen, SAMPLER.speak]
