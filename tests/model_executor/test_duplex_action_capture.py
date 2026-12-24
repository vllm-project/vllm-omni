# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The shared duplex action-capture producer: seed derivation, seq counter, generators, stash and publish."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.duplex_action_capture import (
    LISTENING_RESPONSE_INDEX,
    DuplexActionCaptureProducer,
    capture_log,
    capture_log1m,
    capture_seed,
    masked_log_softmax,
    publish_action_capture,
)
from vllm_omni.model_executor.duplex_sampling import DuplexSamplingRow
from vllm_omni.worker_v2.omni_sampler import OmniSamplingOutput

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]

CPU = torch.device("cpu")


def _row(
    row_idx: int,
    *,
    session_id: str | None = "sess",
    epoch: int | None = 0,
    seq: int | None = -1,  # -1: the default envelope seq
    seed: int | None = 11,
    response_index: int | None = 0,
    capture: bool = True,
) -> DuplexSamplingRow:
    """A duplex row as ``DuplexSamplingHelper.rows`` builds it, capture on or off."""
    envelope = {"enabled": True, "seed": seed, "response_index": response_index} if capture else None
    return DuplexSamplingRow(
        row_idx=row_idx,
        request_id=f"req-{row_idx}",
        session_id=session_id,
        seq=100 + row_idx if seq == -1 else seq,
        payload=None,
        max_tokens=None,
        epoch=epoch,
        action_capture=envelope,
    )


def _metadata(generators: dict | None) -> SimpleNamespace:
    return SimpleNamespace(generators=generators, all_greedy=False)


def test_capture_seed_is_deterministic_distinct_and_63_bit() -> None:
    seeds = {(epoch, response): capture_seed(11, epoch, response) for epoch in range(4) for response in range(4)}
    assert len(set(seeds.values())) == len(seeds), "a (epoch, response_index) pair shares a derived seed"
    for (epoch, response), value in seeds.items():
        assert value == capture_seed(11, epoch, response)
        assert 0 <= value < 2**63
    assert capture_seed(11, 0, 0) != capture_seed(12, 0, 0)


def test_capture_log_clamps_saturated_probabilities() -> None:
    tiny = torch.finfo(torch.float32).tiny
    assert capture_log(0.0) == math.log(tiny)
    assert capture_log(1e-30) == math.log(1e-30)
    assert capture_log1m(1.0) == math.log(1e-7)
    assert capture_log1m(1.0 - 1e-9) == math.log(1e-7)
    assert math.isclose(capture_log1m(0.25), math.log(0.75))


def test_next_seq_is_monotone_per_session_epoch_and_lifted_by_the_envelope_seq() -> None:
    producer = DuplexActionCaptureProducer()
    assert [producer.next_seq("a", 0, 7) for _ in range(3)] == [7, 8, 9]
    assert producer.next_seq("a", 0, 20) == 20  # a later request's envelope seq outran the counter
    assert producer.next_seq("a", 0, 7) == 21  # ... and the counter stays above it
    assert producer.next_seq("a", 1, 3) == 3  # a new epoch is a new scope
    assert producer.next_seq("b", 0, 1) == 1  # ... as is a new session
    assert producer.next_seq("a", 0, 7) == 22


def test_begin_step_derives_one_generator_per_response_on_the_requested_device() -> None:
    producer = DuplexActionCaptureProducer()
    rows = (
        _row(0),
        _row(1),  # same (session, epoch, response_index) as row 0
        _row(2, response_index=1),
        _row(3, seed=None),
        _row(4, capture=False),
    )
    step = producer.begin_step(rows, CPU)
    assert step is producer.step
    assert step.targets([1, 3, 4]) == [1, 3]
    assert set(step.generators) == {0, 1, 2}
    assert step.generators[0] is step.generators[1]
    assert step.generators[0] is not step.generators[2]
    assert all(generator.device == CPU for generator in step.generators.values())
    assert [step.rows[i].effective_seed for i in range(5) if i in step.rows] == [
        capture_seed(11, 0, 0),
        capture_seed(11, 0, 0),
        capture_seed(11, 0, 1),
        None,
    ]
    assert step.rows[2].envelope_seq == 102 and step.rows[2].epoch == 0
    # A later step of the same response reuses the cached generator; a new response re-derives.
    again = producer.begin_step((_row(0), _row(2, response_index=2)), CPU)
    assert again.generators[0] is step.generators[0]
    assert again.generators[2] is not step.generators[2]
    assert again.rows[2].effective_seed == capture_seed(11, 0, 2)


def test_listening_scope_and_response_0_derive_separate_seeds_and_generators() -> None:
    """The listening scope sampled before a session's first response shares nothing with response 0."""
    producer = DuplexActionCaptureProducer()
    step = producer.begin_step((_row(0, response_index=None), _row(1, response_index=0)), CPU)
    assert step.rows[0].response_index is None
    assert step.rows[0].effective_seed == capture_seed(11, 0, LISTENING_RESPONSE_INDEX)
    assert step.rows[1].effective_seed == capture_seed(11, 0, 0)
    assert step.rows[0].effective_seed != step.rows[1].effective_seed
    assert step.generators[0] is not step.generators[1]
    seeds = {capture_seed(11, epoch, response) for epoch in range(4) for response in (-1, 0, 1, 2)}
    assert len(seeds) == 16


def test_every_listening_scope_and_response_of_a_session_derives_its_own_generator() -> None:
    """The engine's envelope convention: a response's bind count (positive), a listening scope's -(serial + 1)."""
    producer = DuplexActionCaptureProducer()
    indexes = (-2, -1, 1, 2)
    step = producer.begin_step(tuple(_row(i, response_index=index) for i, index in enumerate(indexes)), CPU)
    assert [step.rows[i].response_index for i in range(4)] == list(indexes)
    assert [step.rows[i].effective_seed for i in range(4)] == [capture_seed(11, 0, index) for index in indexes]
    assert len({id(generator) for generator in step.generators.values()}) == 4
    again = producer.begin_step((_row(0, response_index=-1), _row(1, response_index=-2)), CPU)
    assert again.generators[0] is step.generators[1] and again.generators[1] is step.generators[0]
    assert again.rows[0].effective_seed == capture_seed(11, 0, -1)


def test_effective_generators_leaves_the_metadata_map_alone_when_off_and_overrides_when_on() -> None:
    producer = DuplexActionCaptureProducer()
    own = {0: torch.Generator().manual_seed(1), 1: torch.Generator().manual_seed(2)}
    metadata = _metadata(own)
    step = producer.begin_step((_row(0, capture=False), _row(1, capture=False)), CPU)
    assert not step.rows
    assert producer.effective_generators(metadata) is own
    assert producer.effective_generators(_metadata(None)) == {}

    step = producer.begin_step((_row(0), _row(1, seed=None), _row(2)), CPU)
    merged = producer.effective_generators(metadata)
    assert merged is not own and own.keys() == {0, 1}
    assert merged[0] is step.generators[0] and merged[2] is step.generators[2]
    assert merged[1] is own[1]  # a capture row without a session seed keeps the metadata's generator


def test_stash_keys_payloads_by_request_and_take_step_clears_them() -> None:
    producer = DuplexActionCaptureProducer()
    step = producer.begin_step((_row(0), _row(1, capture=False)), CPU)
    assert producer.take_step() == {}
    producer.stash(0, {"token_ids": [3]})
    assert producer.effective_seed(0) == step.rows[0].effective_seed
    assert producer.response_index(0) == 0 and producer.response_index(1) is None
    assert producer.take_step() == {"req-0": {"token_ids": [3]}}
    assert producer.take_step() == {}
    with pytest.raises(KeyError, match="not a capture row"):
        producer.stash(1, {})
    # A new step starts with an empty stash.
    producer.stash(0, {"token_ids": [4]})
    producer.begin_step((_row(0),), CPU)
    assert producer.take_step() == {}


def test_forget_sessions_drops_generators_and_seq_counters() -> None:
    producer = DuplexActionCaptureProducer()
    first = producer.begin_step((_row(0, session_id="a"), _row(1, session_id="b")), CPU)
    producer.next_seq("a", 0, 1)
    producer.next_seq("b", 0, 5)
    producer.forget_sessions(["a"])
    assert producer.next_seq("b", 0, 5) == 6
    assert producer.next_seq("a", 0, 1) == 1
    again = producer.begin_step((_row(0, session_id="a"), _row(1, session_id="b")), CPU)
    assert again.generators[0] is not first.generators[0]
    assert again.generators[1] is first.generators[1]


def test_begin_step_rejects_a_capture_row_without_identity() -> None:
    producer = DuplexActionCaptureProducer()
    with pytest.raises(ValueError, match="req-0"):
        producer.begin_step((_row(0, session_id=None),), CPU)
    with pytest.raises(ValueError, match="req-1"):
        producer.begin_step((_row(1, epoch=None),), CPU)
    with pytest.raises(ValueError, match="req-2"):
        producer.begin_step((_row(2, seq=None),), CPU)


def test_publish_action_capture_sets_only_its_field() -> None:
    def finalize(payload, counts):
        return payload

    output = OmniSamplingOutput(
        sampler_output=SimpleNamespace(sampled_token_ids=torch.tensor([[7]])),  # type: ignore[arg-type]
        num_sampled=torch.ones(1),
        num_rejected=torch.zeros(1),
        multimodal_outputs={"a": 1},
        include_hidden_states=False,
        finalize_multimodal=finalize,
    )
    entries = {"req-1": {"token_ids": [7]}}
    published = publish_action_capture(output, entries)
    assert published is not output and output.action_capture is None
    assert published.action_capture == entries and published.action_capture is not entries
    fields = (
        "sampler_output",
        "num_sampled",
        "num_rejected",
        "multimodal_outputs",
        "include_hidden_states",
        "owns_multimodal_outputs",
        "finalize_multimodal",
    )
    assert all(getattr(published, name) is getattr(output, name) for name in fields)


def test_masked_log_softmax_matches_the_reference_log_softmax() -> None:
    torch.manual_seed(0)
    logits = torch.randn(4, 12, dtype=torch.bfloat16) * 3
    before = logits.clone()
    forbidden = torch.tensor([3, 7])
    temperatures = torch.tensor([0.8, 0.0, 1.0, 1.5])
    # The greedy row (T=0) records at T=1.
    effective = torch.tensor([0.8, 1.0, 1.0, 1.5]).unsqueeze(-1)

    def reference(mask: torch.Tensor | None) -> torch.Tensor:
        masked = logits.clone().float()
        if mask is not None:
            masked[:, mask] = float("-inf")
        return torch.log_softmax(masked / effective, dim=-1)

    actual = masked_log_softmax(logits, forbidden, temperatures)
    assert actual.dtype == torch.float32
    torch.testing.assert_close(actual, reference(forbidden))
    assert torch.isneginf(actual[:, forbidden]).all()
    unmasked = masked_log_softmax(logits, None, temperatures)
    torch.testing.assert_close(unmasked, reference(None))
    assert torch.isfinite(unmasked).all()
    assert torch.equal(logits, before), "the caller's logits are not masked in place"
    # A 1-D row with a scalar temperature.
    torch.testing.assert_close(masked_log_softmax(logits[0], forbidden, torch.tensor(0.8)), actual[0])
