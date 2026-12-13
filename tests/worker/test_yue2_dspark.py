# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""YuE2 DSpark sampling and handoff to the existing acoustic lifecycle."""

from types import SimpleNamespace

import pytest
import torch
from vllm import SamplingParams
from vllm.utils.import_utils import resolve_obj_by_qualname
from vllm.v1.worker.gpu.spec_decode.speculator_config import get_method_config_class

from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler
from vllm_omni.core.sched.output import OmniSchedulerOutput
from vllm_omni.engine.arg_utils import register_omni_models_to_vllm
from vllm_omni.model_executor.models.yue2.dspark import Yue2DSparkSpeculator, semantic_logits
from vllm_omni.model_executor.models.yue2.model_state import Yue2VerificationSampler
from vllm_omni.model_executor.models.yue2.runtime import AcousticPhase, Yue2Scheduler, Yue2SchedulerBase
from vllm_omni.model_executor.models.yue2.yue2 import CODEC_OFFSET, CODEC_SIZE, MUSIC_END
from vllm_omni.request import OmniRequest

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_yue2_drafter_registration():
    register_omni_models_to_vllm()
    config = get_method_config_class(SimpleNamespace(custom_method="yue2_dspark"))
    assert config.base_method == "dspark"
    assert resolve_obj_by_qualname(config.speculator_class) is Yue2DSparkSpeculator


def test_reduced_head_and_target_use_same_distribution():
    reduced = torch.randn(2, CODEC_SIZE + 1)
    reduced[:, 0] = 20
    full = torch.zeros(2, 184704)
    full[:, MUSIC_END : CODEC_OFFSET + CODEC_SIZE] = reduced
    history = torch.tensor([[CODEC_OFFSET], [-1]])
    count = torch.tensor([199, 200])

    def shape(x):
        return semantic_logits(x, history, count, full.shape[1], torch.float32)

    scores = shape(reduced)
    torch.testing.assert_close(scores, shape(full))
    assert torch.isneginf(scores[0, MUSIC_END]) and torch.isfinite(scores[1, MUSIC_END])
    assert torch.isneginf(scores[:, :MUSIC_END]).all()
    assert torch.isneginf(scores[:, CODEC_OFFSET + CODEC_SIZE :]).all()


def test_verification_uses_draft_prefix_and_per_slot_budget(mocker):
    table = torch.full((2, 10), -1, dtype=torch.int32)
    states = SimpleNamespace(
        prompt_len=SimpleNamespace(gpu=torch.tensor([2, 2])), all_token_ids=SimpleNamespace(gpu=table)
    )
    sampler = Yue2VerificationSampler(
        SimpleNamespace(req_states=states), SimpleNamespace(model=SimpleNamespace(_states={"a": 1}))
    )
    sampler.limits[:] = torch.tensor([1, 3])
    tokens = torch.tensor([CODEC_OFFSET, CODEC_OFFSET + 1, CODEC_OFFSET + 2, CODEC_OFFSET + 3])
    logits = torch.full((4, 184704), -torch.inf)
    logits[:, CODEC_OFFSET : CODEC_OFFSET + 4] = 1.0
    scores = sampler.apply_sampling_params(
        logits,
        torch.tensor([1, 1, 1, 0]),
        None,
        None,
        torch.tensor([2, 3, 4, 2]),
        tokens,
        torch.tensor([0, 1, 2, 0]),
        None,
    )
    assert scores[1, CODEC_OFFSET + 1] < scores[1, CODEC_OFFSET + 2]
    assert scores[1, CODEC_OFFSET] == scores[1, CODEC_OFFSET + 1]
    assert torch.isneginf(scores[:2, MUSIC_END]).all()
    assert torch.isfinite(scores[2:]).sum() == 2 and (scores[2:, MUSIC_END] == 0).all()


def test_async_draft_slots(mocker):
    scheduler = object.__new__(Yue2Scheduler)
    scheduler._dspark = True
    scheduler.scheduler_config = SimpleNamespace(async_scheduling=True)
    r = SimpleNamespace(num_output_placeholders=0, num_output_placeholder_steps=0, is_prefill_chunk=False)
    scheduler.requests = {"s": r}
    mocker.patch.object(OmniARScheduler, "_update_after_schedule")
    output = SimpleNamespace(
        num_scheduled_tokens={"s": 3}, scheduled_spec_decode_tokens={"s": [-1, -1]}, num_spec_tokens_to_schedule=2
    )
    scheduler._update_after_schedule(output)
    assert (r.num_output_placeholders, r.num_output_placeholder_steps, r.spec_token_ids) == (3, 1, [-1, -1])


@pytest.mark.parametrize("after,inflight", [(0, 0), (1, 0), (0, 3), (1, 3)])
def test_verified_eos_delivers_only_codec_and_hands_off_once(mocker, after, inflight):
    scheduler = object.__new__(Yue2SchedulerBase)
    scheduler._dspark = True
    r = OmniRequest(
        "s",
        [1, 2],
        SamplingParams(max_tokens=4, extra_args={"yue2_max_audio_frames": 2, "yue2_prefix_ids": [1, 2]}),
        None,
    )
    scheduler.requests = {"s": r}
    scheduler.running = [r]
    scheduler._retiring_acoustic = {}
    scheduler.finished_req_ids_dict = {}
    scheduler.max_model_len = 24
    scheduler.block_size = 8
    scheduler.kv_cache_manager = mocker.Mock()
    scheduler.kv_cache_manager.get_block_ids.return_value = ([1, 2],)
    r.append_output_token_ids([CODEC_OFFSET])
    r.num_in_flight_tokens = inflight
    r.num_computed_tokens = 4 + after + inflight
    r.num_output_placeholders = 2 + after + inflight
    tokens = [CODEC_OFFSET + 1, MUSIC_END] + [CODEC_OFFSET + 2] * after
    assert scheduler._update_request_with_output(r, tokens) == ([CODEC_OFFSET + 1], False)
    assert list(r.output_token_ids) == [CODEC_OFFSET, CODEC_OFFSET + 1, MUSIC_END]
    assert r.num_output_placeholders == inflight
    if inflight:
        assert r.yue2_acoustic_phase is AcousticPhase.TAIL_IN_FLIGHT
        assert scheduler._update_request_with_output(r, [CODEC_OFFSET] * 3) == ([], False)
        r.num_in_flight_tokens = 0
        mocker.patch.object(OmniARScheduler, "update_from_output", return_value={})
        scheduler.update_from_output(
            SimpleNamespace(scheduled_end_positions={"s": 9}, num_scheduled_tokens={"s": 3}),
            SimpleNamespace(req_ids=["s"]),
        )
    if not after and not inflight:
        assert r.yue2_acoustic_phase is AcousticPhase.TAIL_PENDING
        assert not r.spec_token_ids
    else:
        assert r.yue2_acoustic_phase is AcousticPhase.TAIL_READY

    def schedule(*args):
        output = OmniSchedulerOutput.make_empty()
        if r in scheduler.running:
            r.num_computed_tokens += 1
            output.num_scheduled_tokens["s"] = 1
        return output

    mocker.patch.object(OmniARScheduler, "schedule", schedule)
    assert scheduler.schedule().acoustic_tails == {"s": ([CODEC_OFFSET, CODEC_OFFSET + 1], True)}
    assert not scheduler.schedule().acoustic_tails


def test_second_draft_uses_h1_and_excludes_prompt_after_slot_reuse(mocker):
    from vllm_omni.model_executor.models.yue2 import dspark

    spec = object.__new__(Yue2DSparkSpeculator)
    spec._token_table = torch.tensor([[CODEC_OFFSET + 1, CODEC_OFFSET + 2, 0]], dtype=torch.int32)
    spec._prompt_lengths = torch.zeros(1, dtype=torch.int32)
    spec._delta = torch.arange(3)
    spec.draft_tokens = torch.tensor([[CODEC_OFFSET + 3, 0]])
    spec.draft_logits = SimpleNamespace(values=torch.empty(1, 2, 184704), row_mapping=None)
    spec._step_cols = torch.arange(2)
    spec.temperature = spec.seeds = None
    spec.use_fp64_gumbel = False
    draw = mocker.patch.object(dspark, "gumbel_sample")
    shape = mocker.patch.object(dspark, "semantic_logits")
    spec.add_request(0, SimpleNamespace(prompt_len=1))
    spec._sample_logits(torch.ones(1, CODEC_SIZE + 1), torch.tensor([0]), torch.tensor([3]), 1)
    history = shape.call_args.args[1]
    assert history.tolist() == [[CODEC_OFFSET + 3, CODEC_OFFSET + 2, -1]]
    assert draw.call_args.kwargs["logits_cache"] is spec.draft_logits.values
    assert draw.call_args.kwargs["logits_cache_col"].item() == 1
    spec.add_request(0, SimpleNamespace(prompt_len=2))
    spec._sample_logits(torch.ones(1, CODEC_SIZE + 1), torch.tensor([0]), torch.tensor([3]), 1)
    assert shape.call_args.args[1].tolist() == [[CODEC_OFFSET + 3, -1, -1]]


def test_rejected_draft_does_not_publish_uncomputed_eos(mocker):
    scheduler = object.__new__(Yue2SchedulerBase)
    scheduler._dspark = True
    r = OmniRequest(
        "s",
        [1, 2],
        SamplingParams(max_tokens=6, extra_args={"yue2_max_audio_frames": 4, "yue2_prefix_ids": [1, 2]}),
        None,
    )
    scheduler.requests = {"s": r}
    scheduler.running = [r]
    scheduler._retiring_acoustic = {}
    scheduler.finished_req_ids_dict = {}
    r.append_output_token_ids([CODEC_OFFSET])
    r.num_computed_tokens = 3
    r.num_output_placeholders = 1
    assert scheduler._update_request_with_output(r, [MUSIC_END]) == ([], False)
    mocker.patch.object(OmniARScheduler, "update_from_output", return_value={})
    scheduler.update_from_output(
        SimpleNamespace(scheduled_end_positions={"s": 4}, num_scheduled_tokens={"s": 3}), SimpleNamespace(req_ids=["s"])
    )
    assert r.yue2_acoustic_phase is AcousticPhase.TAIL_PENDING
    assert r in scheduler.running
