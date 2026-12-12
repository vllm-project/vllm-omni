# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.models.zonos3.prompt import SILENCE_FRAME, delayed_rows
from vllm_omni.model_executor.models.zonos3.sampling import EOA, NUM_CODEBOOKS, PAD, SILENCE_FRAMES
from vllm_omni.model_executor.stage_input_processors.zonos3 import collect_frames, shear_up, talker2code2wav

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_delay_roundtrip_and_eos():
    audio = torch.arange(140).reshape(14, 10)
    delayed = delayed_rows(audio, PAD, flush=True)
    torch.testing.assert_close(shear_up(delayed)[: len(audio)], audio)
    delayed[8 + 6, 6] = EOA
    delayed[5 + 4, 4] = PAD
    torch.testing.assert_close(collect_frames(delayed, 0), audio[[0, 1, 2, 3, 4, 6, 7]])


def test_sync_handoff_completes_primer_and_cuts_eoa():
    primer = torch.tensor(SILENCE_FRAME).repeat(3, 1)
    audio = torch.arange(150).reshape(15, 10)
    frames = torch.cat((primer, audio))
    delayed = delayed_rows(frames, PAD, flush=True)
    delayed[3 + 10 + 3, 3] = EOA
    source = SimpleNamespace(
        finished=True,
        outputs=[SimpleNamespace(multimodal_output={"codes": {"audio": delayed[3:]}})],
    )
    (prompt,) = talker2code2wav([source])
    assert prompt["additional_information"] == {"primer_frames": 3}
    assert prompt["prompt_token_ids"] == frames[:13].flatten().tolist()


def test_empty_handoff_keeps_logical_slot():
    source = SimpleNamespace(finished=True, outputs=[SimpleNamespace(multimodal_output={})])
    (prompt,) = talker2code2wav([source])
    assert prompt == {"prompt_token_ids": [0], "additional_information": {"primer_frames": 0}}


@pytest.mark.parametrize(("budget", "expected_frames"), [(NUM_CODEBOOKS - 1, 0), (NUM_CODEBOOKS, 1)])
def test_minimum_generated_rows_after_primer(budget, expected_frames):
    primer = torch.tensor(SILENCE_FRAME).repeat(SILENCE_FRAMES, 1)
    audio = torch.arange(NUM_CODEBOOKS).reshape(1, -1)
    delayed = delayed_rows(torch.cat((primer, audio)), PAD, flush=True)
    rows = delayed[SILENCE_FRAMES : SILENCE_FRAMES + budget]
    source = SimpleNamespace(
        finished=True,
        outputs=[SimpleNamespace(multimodal_output={"codes": {"audio": rows}})],
    )
    (prompt,) = talker2code2wav([source])
    frames = len(prompt["prompt_token_ids"]) // NUM_CODEBOOKS - prompt["additional_information"]["primer_frames"]
    assert frames == expected_frames
