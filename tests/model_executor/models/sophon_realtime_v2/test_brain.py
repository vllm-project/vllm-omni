# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The prompts a Sophon-Realtime v2 session sends its model, the turn question's answer and the thinker checkpoint."""

import io
import json

import numpy as np
import pytest
from PIL import Image
from vllm.sampling_params import RequestOutputKind, SamplingParams

from vllm_omni.model_executor.models.sophon_realtime_v2.brain import (
    AUDIO_PLACEHOLDER,
    IMAGE_PLACEHOLDER,
    Conversation,
    EngineBrain,
    Exchange,
    delta_params,
    with_reasoning,
)
from vllm_omni.model_executor.models.sophon_realtime_v2.checkpoint import overlay
from vllm_omni.model_executor.models.sophon_realtime_v2.options import engine_options
from vllm_omni.model_executor.models.sophon_realtime_v2.pipeline import (
    SOPHON_REALTIME_V2_PIPELINE,
    resolve_sophon_realtime_pipeline,
)
from vllm_omni.model_executor.models.sophon_realtime_v2.turn_question import (
    FINISHED,
    SIDE_TALK,
    answer_probabilities,
    turn_question,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


class Template:
    """Renders messages as role: content lines, enough to see what goes where."""

    def apply_chat_template(self, messages, **options):
        self.options = options
        lines = [f"{message['role']}: {message['content']}" for message in messages]
        return "\n".join(lines) + ("\nassistant: <think>\n" if options["enable_thinking"] else "\nassistant: ")


def png() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (4, 4), "red").save(buffer, format="PNG")
    return buffer.getvalue()


def test_a_reply_hears_the_last_exchanges_and_the_picture_with_the_user_turn() -> None:
    brain = EngineBrain(engine=None, tokenizer=Template(), talker=None)
    clip = np.zeros(1600, np.float32)
    history = [Exchange(user=f"q{index}", assistant=f"a{index}") for index in range(6)]
    conversation = Conversation(
        instructions="Be brief.", thinker_instructions="", history=history, user=clip, image=png()
    )
    prompt = brain.render("Be brief.", conversation, enable_thinking=True)
    assert prompt.text.startswith("system: Be brief.\nuser: q2\n")
    assert prompt.text.count(AUDIO_PLACEHOLDER) == 1 and IMAGE_PLACEHOLDER + AUDIO_PLACEHOLDER in prompt.text
    engine_prompt = prompt.engine_prompt()
    assert engine_prompt["multi_modal_data"]["audio"][0][1] == 16000
    assert len(engine_prompt["multi_modal_data"]["image"]) == 1


def test_the_speaker_goes_on_after_a_closed_thought_and_the_thinker_inside_an_open_one() -> None:
    empty = "user: hi\nassistant: <think>\n\n</think>\n\n"
    assert with_reasoning(empty, "It is 4.", is_closed=True) == "user: hi\nassistant: <think>\nIt is 4.\n</think>\n\n"
    assert with_reasoning("user: hi\nassistant: <think>\n", "So far", is_closed=False).endswith("<think>\nSo far")


def test_the_turn_answer_is_read_in_option_order() -> None:
    question, order = turn_question("en", "Sure.", version=3)
    assert question.count(AUDIO_PLACEHOLDER) == 1 and len(order) == 6
    letters = "ABCDEF"
    finished_letter = letters[order.index(FINISHED)]
    probabilities = answer_probabilities({finished_letter: -0.1, " Z": -0.2}, order)
    assert probabilities[FINISHED] == pytest.approx(1.0) and probabilities[SIDE_TALK] == 0.0
    with pytest.raises(ValueError):
        answer_probabilities({"Z": -0.1}, order)


def test_engine_options_are_clamped_and_bad_values_ignored() -> None:
    options = engine_options({"twait": 1000, "vad_k": True, "fill_once": True, "silent_tools": ["stop_task", 3]})
    assert options == {"twait": 90.0, "fill_once": True, "silent_tools": frozenset({"stop_task"})}
    assert engine_options("nonsense", options) == options


def test_the_pipeline_serves_only_a_v2_package() -> None:
    class Config:
        architectures = ["SophonRealtimeV2"]

    class Other:
        architectures = ["SophonRealtimeForConditionalGeneration"]

    assert resolve_sophon_realtime_pipeline(Config()) is SOPHON_REALTIME_V2_PIPELINE
    assert resolve_sophon_realtime_pipeline(Other()) is None


def test_the_thinker_folder_is_thinker_with_vision_laid_over_it(tmp_path) -> None:
    root = tmp_path / "package"
    (root / "thinker").mkdir(parents=True)
    (root / "vision" / "audio").mkdir(parents=True)
    (root / "thinker" / "config.json").write_text(json.dumps({"model_type": "ultravox"}))
    (root / "thinker" / "model-00001-of-00001.safetensors").write_bytes(b"")
    (root / "vision" / "config.json").write_text(json.dumps({"model_type": "qwen3_5"}))
    (root / "vision" / "visual.safetensors").write_bytes(b"")
    folder = overlay(root, tmp_path / "cache")
    assert json.loads((folder / "config.json").read_text())["model_type"] == "qwen3_5"
    assert {path.name for path in folder.iterdir()} == {
        "config.json",
        "model-00001-of-00001.safetensors",
        "visual.safetensors",
        "audio",
    }
    # Laying it over again changes nothing.
    assert overlay(root, tmp_path / "cache") == folder


def test_speech_asks_the_talker_stages_for_new_audio_only() -> None:
    # A cumulative output carries all the audio so far: said as it comes, each clause would be heard again and again.
    stage = SamplingParams(temperature=0.9, output_kind=RequestOutputKind.CUMULATIVE)
    params = delta_params(stage)
    assert params.output_kind == RequestOutputKind.DELTA
    assert stage.output_kind == RequestOutputKind.CUMULATIVE
    assert params.temperature == 0.9
    other = object()
    assert delta_params(other) is other
