# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Eager Talker-MTP post_sample bridge for models without a V2 sampler.

Fish s2-pro produces audio codes through the V1-era ``talker_mtp`` hook
(Fast AR on the hidden state), so the sampler path hands post_sample a
multimodal-output dict without ``codes.audio``/``codec_frame_valid``.
The bridge must ask the model for placeholders, publish the codes and
validity under the keys the fish stage-input processor reads, and write
the frame to the intermediate buffer even when prefix caching is off.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.models.fish_speech.fish_speech_slow_ar import (
    FishSpeechSlowARForConditionalGeneration,
)
from vllm_omni.worker_v2.model_states.intermediate_buffer import OmniIntermediateBuffer
from vllm_omni.worker_v2.model_states.mtp_model_state import MTPState

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

IM_END = 151645
HIDDEN = 8
NUM_CODEBOOKS = 4
SLOTS = 4


class _FishLikeTalker:
    """The slice of the fish contract post_sample touches (non-fused path)."""

    mtp_output_key = ("codes", "audio")
    _im_end_id = IM_END

    def mtp_frame_valid(self, layer0: torch.Tensor) -> torch.Tensor:
        return layer0 != self._im_end_id

    def create_mtp_output_placeholders(self, input_batch, device):
        num_tokens = int(input_batch.query_start_loc[-1])
        return (
            torch.zeros((num_tokens, NUM_CODEBOOKS), dtype=torch.long, device=device),
            torch.zeros(num_tokens, dtype=torch.bool, device=device),
        )

    def embed_input_ids(self, input_ids):
        return torch.nn.functional.one_hot(input_ids.long() % 8, HIDDEN).float()


def _state(sampled: list[int]) -> tuple[MTPState, dict, SimpleNamespace]:
    model = _FishLikeTalker()
    owner = SimpleNamespace(
        model=model,
        intermediate_buffer=OmniIntermediateBuffer(SLOTS),
        vllm_config=SimpleNamespace(cache_config=SimpleNamespace(enable_prefix_caching=False)),
    )
    # make_omni_output already published its buffer-row view under this key;
    # post_sample's placeholder path replaces it with the current-step rows.
    multimodal_outputs: dict = {"audio_codes": torch.zeros(1, NUM_CODEBOOKS, dtype=torch.long)}

    entries = [(0, 0, "req-a", True), (1, 1, "req-b", False)]
    input_batch = SimpleNamespace(
        num_reqs=len(entries),
        query_start_loc=torch.tensor([0, 1, 2]),
    )
    state = object.__new__(MTPState)
    state.owner = owner
    state._fast_ok = False
    state.ready = {}
    state.first_audio_requests = set()
    state._first_audio_valid = None
    state.first_audio_sender = None
    state.first_audio_stream = None
    state._mtp_input_ids = torch.zeros(SLOTS, dtype=torch.long)
    state._mtp_offsets = torch.zeros(SLOTS, dtype=torch.long)
    state._mtp_input_embeds = torch.zeros(SLOTS, HIDDEN)
    state._mtp_hidden = torch.zeros(SLOTS, HIDDEN)
    state._mtp_text_step = torch.zeros(SLOTS, HIDDEN)
    state.embeds = torch.zeros(SLOTS, HIDDEN)
    state.recorded = (
        input_batch,
        SimpleNamespace(entries=entries),
        torch.tensor([7, 7], dtype=torch.int32),
    )

    codes = torch.arange(2 * NUM_CODEBOOKS, dtype=torch.long).reshape(2, NUM_CODEBOOKS) + 1
    state._mtp_forward = lambda *args, **kwargs: (torch.ones(2, HIDDEN), codes)  # noqa: PT029

    text_hidden = torch.arange(2 * HIDDEN, dtype=torch.float32).reshape(2, HIDDEN)
    state.post_sample(
        input_batch,
        text_hidden,
        torch.tensor(sampled, dtype=torch.long).reshape(-1, 1),
        multimodal_outputs,
    )
    return state, multimodal_outputs, input_batch


def test_placeholder_bridge_publishes_contract_keys_without_prefix_caching():
    state, mm, _batch = _state(sampled=[152788, 153540])

    # The sampler path produced no codes.audio/codec_frame_valid: the bridge
    # must have created tensors instead of raising, and published them under
    # the keys the fish stage-input processor reads.
    codes = mm["audio_codes"]
    valid = mm["audio_code_valid"]
    assert isinstance(codes, torch.Tensor) and codes.shape == (2, NUM_CODEBOOKS)
    assert isinstance(valid, torch.Tensor) and valid.shape == (2,)
    assert mm["meta"]["codec_frame_valid"] is valid

    # codes.audio stays internal to post_sample: shipping it would feed the
    # DAC decoder's runtime-info code route, which expects a different layout.
    assert "codes" not in mm

    # Both decode rows carried real (semantic) tokens: the current-step frame
    # landed in the last token row of each request span.
    expected = torch.arange(2 * NUM_CODEBOOKS, dtype=torch.long).reshape(2, NUM_CODEBOOKS) + 1
    assert torch.equal(codes, expected)
    assert torch.equal(valid, torch.tensor([True, True]))

    # The frame reached the intermediate buffer although prefix caching is
    # off — the native data plane delivers codes to the codec stage from here.
    for slot in (0, 1):
        row = state.owner.intermediate_buffer.buffers[slot]["codes"]["audio"]
        assert torch.equal(row.reshape(-1), expected[slot])


def test_end_of_turn_sample_is_marked_invalid():
    state, mm, _batch = _state(sampled=[152788, IM_END])
    expected = torch.arange(2 * NUM_CODEBOOKS, dtype=torch.long).reshape(2, NUM_CODEBOOKS) + 1

    # Fast AR still ran on the end-of-turn step (codes are written), but the
    # validity the stage processor reads must reject that row as audio.
    assert torch.equal(mm["audio_codes"], expected)
    assert torch.equal(mm["audio_code_valid"], torch.tensor([True, False]))
    assert torch.equal(mm["meta"]["codec_frame_valid"], torch.tensor([True, False]))


def test_fish_mtp_frame_valid_rejects_only_end_of_turn():
    model = FishSpeechSlowARForConditionalGeneration.__new__(FishSpeechSlowARForConditionalGeneration)
    model._im_end_id = IM_END
    layer0 = torch.tensor([IM_END, 152788, 151677])
    assert torch.equal(model.mtp_frame_valid(layer0), torch.tensor([False, True, True]))
