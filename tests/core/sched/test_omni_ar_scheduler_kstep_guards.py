# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from types import SimpleNamespace

import pytest
from vllm import SamplingParams
from vllm.v1.core.sched.scheduler import Scheduler

from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler, _reject_kstep_async_scheduling
from vllm_omni.engine.serialization import serialize_additional_information

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_async_scheduler_rejects_armed_kstep_stage():
    """An async scheduler driving the K-step decode fails at construction.

    Review follow-up (PR #9733): the combination was known-broken but only
    died inside the first request, taking every in-flight request with it.
    The guard raises at startup instead.
    """

    class _Scheduler:
        def _talker_kstep_armed(self) -> bool:
            return True

    with pytest.raises(ValueError, match="async_scheduling: false"):
        _reject_kstep_async_scheduling(_Scheduler())


def test_async_scheduler_allows_unarmed_stage():
    """A scheduler without the K-step spec block keeps async scheduling."""

    class _Scheduler:
        def _talker_kstep_armed(self) -> bool:
            return False

    _reject_kstep_async_scheduling(_Scheduler())


@pytest.mark.parametrize(
    ("scheduler_ngram", "native_duplex", "sampling_params", "drafts", "expected"),
    [
        (True, False, SamplingParams(temperature=0.0), [1, 2, 3], [1, 2]),
        (True, False, SamplingParams(temperature=0.0), [-1, -1, -1], []),
        (True, False, SamplingParams(temperature=0.0), [1, -1, -1], [1]),
        (True, True, SamplingParams(temperature=0.0), [1, 2, 3], []),
        (True, False, SamplingParams(temperature=0.7), [1, 2, 3], []),
        (False, False, SamplingParams(temperature=0.0), [1, 2, 3], [1, 2, 3]),
        (False, True, SamplingParams(temperature=0.0), [1, 2, 3], []),
        (False, False, SamplingParams(temperature=0.7), [1, 2, 3], [1, 2, 3]),
    ],
)
def test_thinker_ngram_limits_drafts_before_accounting(
    monkeypatch, scheduler_ngram, native_duplex, sampling_params, drafts, expected
):
    scheduler = object.__new__(OmniARScheduler)
    scheduler._thinker_ngram = True
    scheduler._scheduler_ngram = object() if scheduler_ngram else None
    scheduler.requests = {
        "chat": SimpleNamespace(resumable=False, sampling_params=SamplingParams(temperature=0.0)),
        "duplex": SimpleNamespace(
            resumable=False,
            sampling_params=sampling_params,
            additional_information=serialize_additional_information({"duplex": {"data_plane": native_duplex}}),
        ),
    }
    output = SimpleNamespace(
        num_scheduled_tokens={"chat": 1 + len(drafts), "duplex": 1},
        total_num_scheduled_tokens=2 + len(drafts),
        scheduled_spec_decode_tokens={"chat": drafts},
        num_spec_tokens_to_schedule=2,
    )

    # Exercise the scheduling hook, including CUDA's worker-owned drafts,
    # rather than bypassing its platform guard by calling the helper directly.
    booked_tokens = {}
    monkeypatch.setattr(
        Scheduler, "_update_after_schedule", lambda self, out: booked_tokens.update(out.num_scheduled_tokens)
    )
    monkeypatch.setattr(OmniARScheduler, "_enforce_kstep_span_uniformity", lambda self, out: None)
    scheduler._update_after_schedule(output)

    assert output.scheduled_spec_decode_tokens == ({"chat": expected} if expected else {})
    assert output.num_scheduled_tokens == {"chat": 1 + len(expected), "duplex": 1}
    assert output.total_num_scheduled_tokens == 2 + len(expected)
    assert booked_tokens == output.num_scheduled_tokens


@pytest.mark.parametrize("native_first", [True, False])
@pytest.mark.parametrize("draft_owner", ["native", "chat"])
@pytest.mark.parametrize("mixed", [True, False])
def test_dspark_mixed_step_drops_drafts_before_booking(monkeypatch, native_first, draft_owner, mixed):
    scheduler = object.__new__(OmniARScheduler)
    scheduler.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            session_mode="duplex", model_stage="llm", architectures=["MiniCPMO45OmniForConditionalGeneration"]
        ),
        scheduler_config=SimpleNamespace(async_scheduling=False),
        speculative_config=SimpleNamespace(method="dspark"),
    )
    order = ["native", "chat"] if native_first else ["chat", "native"]
    scheduler.requests = {
        rid: SimpleNamespace(
            resumable=False,
            additional_information=serialize_additional_information(
                {"duplex": {"data_plane": (rid if mixed else draft_owner) == "native"}}
            ),
        )
        for rid in order
    }
    output = SimpleNamespace(
        num_scheduled_tokens={rid: 4 if rid == draft_owner else 12 for rid in order},
        total_num_scheduled_tokens=16,
        scheduled_spec_decode_tokens={draft_owner: [1, 2, 3]},
    )
    booked = {}
    monkeypatch.setattr(Scheduler, "_update_after_schedule", lambda self, out: booked.update(out.num_scheduled_tokens))
    monkeypatch.setattr(OmniARScheduler, "_enforce_kstep_span_uniformity", lambda self, out: None)
    monkeypatch.setattr(OmniARScheduler, "_trim_minicpmo45_terminal_drafts", lambda self, out: None)
    scheduler._update_after_schedule(output)
    assert booked == {rid: (1 if mixed else 4) if rid == draft_owner else 12 for rid in order}
    assert output.total_num_scheduled_tokens == sum(booked.values())
    assert output.scheduled_spec_decode_tokens == ({} if mixed else {draft_owner: [1, 2, 3]})
