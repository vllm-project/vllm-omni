# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm_omni.engine.serialization import deserialize_additional_information, serialize_additional_information
from vllm_omni.model_executor.stage_input_processors.diarizer import DIARIZATION_CONTEXT_KEY, aligner2diarizer

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

CONFIG = SimpleNamespace(sample_rate=16000)


def _aligner_output(finished=True):
    return SimpleNamespace(finished=finished)


def _prompt(audio, rate=16000, context=None):
    prompt = {"prompt_token_ids": [1], "multi_modal_data": {"audio": (audio, rate)}}
    if context is not None:
        prompt[DIARIZATION_CONTEXT_KEY] = context
    return prompt


def test_chunk_audio_is_followed_by_its_context():
    chunk, context = np.ones(32000, np.float32), np.full(16000, 2.0, np.float32)

    (item,) = aligner2diarizer([_aligner_output()], _prompt(chunk, context=context), next_stage_hf_config=CONFIG)

    assert item["prompt_token_ids"] == [0]
    info = item["additional_information"]
    assert info["context_samples"] == 16000
    assert torch.equal(info["audio"], torch.from_numpy(np.concatenate([chunk, context])))


def test_last_chunk_has_no_context():
    (item,) = aligner2diarizer([_aligner_output()], _prompt(np.ones(8000, np.float32)), next_stage_hf_config=CONFIG)

    assert item["additional_information"]["context_samples"] == 0
    assert item["additional_information"]["audio"].shape == (8000,)


def test_audio_is_resampled_to_the_diarizer_rate():
    chunk, context = np.zeros(48000, np.float32), np.zeros(24000, np.float32)

    (item,) = aligner2diarizer(
        [_aligner_output()], _prompt(chunk, rate=24000, context=context), next_stage_hf_config=CONFIG
    )

    assert item["additional_information"]["audio"].shape == (48000,)
    assert item["additional_information"]["context_samples"] == 16000


def test_unfinished_aligner_outputs_are_skipped():
    assert aligner2diarizer([_aligner_output(False)], _prompt(np.ones(10)), next_stage_hf_config=CONFIG) == []


def test_payload_survives_stage_serialization():
    (item,) = aligner2diarizer(
        [_aligner_output()],
        _prompt(np.ones(100, np.float32), context=np.zeros(20, np.float32)),
        next_stage_hf_config=CONFIG,
    )

    info = deserialize_additional_information(serialize_additional_information(item["additional_information"]))

    assert info["context_samples"] == 20
    assert torch.equal(info["audio"], item["additional_information"]["audio"])
