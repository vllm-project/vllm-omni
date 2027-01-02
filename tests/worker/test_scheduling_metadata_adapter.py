# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Tests for runner-side payload-to-scheduler metadata translation."""

from __future__ import annotations

import pytest
import torch

from vllm_omni.outputs import SchedulingMetadataUpdate
from vllm_omni.worker.scheduling_metadata_adapter import (
    DefaultSchedulingMetadataAdapter,
    resolve_scheduling_metadata_adapter,
)

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_default_adapter_extracts_generic_generation_effects() -> None:
    update = DefaultSchedulingMetadataAdapter().extract(
        {"codes": {"audio": [[10, 20], [30]]}, "meta": {"next_stage_prompt_len": 3}},
        model_mode="generation",
    )

    assert update == SchedulingMetadataUpdate(
        prompt_token_ids=(10, 20, 30),
        resize_prompt_to=3,
    )


@pytest.mark.parametrize("prompt", [[0], []])
def test_explicit_generation_prompt_overrides_audio_without_modifying_it(prompt):
    codes = torch.arange(30).reshape(-1, 1)
    payload = {"codes": {"audio": codes}, "meta": {"next_stage_prompt_ids": prompt}}
    update = DefaultSchedulingMetadataAdapter().extract(payload, model_mode="generation")
    assert update == SchedulingMetadataUpdate(prompt_token_ids=tuple(prompt))
    assert payload["codes"]["audio"] is codes
    assert DefaultSchedulingMetadataAdapter().extract(payload, model_mode="ar") is None


def test_explicit_generation_prompt_normalizes_tensor_to_python_ints() -> None:
    prompt_tensor = torch.tensor([4, 5, 6], dtype=torch.long)
    payload = {"meta": {"next_stage_prompt_ids": prompt_tensor}}
    update = DefaultSchedulingMetadataAdapter().extract(payload, model_mode="generation")
    assert update == SchedulingMetadataUpdate(prompt_token_ids=(4, 5, 6))
    assert all(type(token_id) is int for token_id in update.prompt_token_ids)
    empty_update = DefaultSchedulingMetadataAdapter().extract(
        {"meta": {"next_stage_prompt_ids": torch.empty(0, dtype=torch.long)}},
        model_mode="generation",
    )
    assert empty_update == SchedulingMetadataUpdate(prompt_token_ids=())


def test_default_adapter_flattens_tensor_codes() -> None:
    update = DefaultSchedulingMetadataAdapter().extract(
        {"codes": {"audio": torch.tensor([[1, 2, 3]], dtype=torch.long)}},
        model_mode="generation",
    )

    assert update == SchedulingMetadataUpdate(prompt_token_ids=(1, 2, 3))


def test_default_adapter_does_not_leak_codec_metadata_to_scheduler() -> None:
    update = DefaultSchedulingMetadataAdapter().extract(
        {"meta": {"left_context_size": 7}},
        model_mode="generation",
    )

    assert update is None


def test_default_adapter_extracts_duplex_perf_chunk_with_codes() -> None:
    update = DefaultSchedulingMetadataAdapter().extract(
        {"codes": {"audio": [1, 2]}, "meta": {"duplex_perf_chunk": [0, 2]}},
        model_mode="generation",
    )

    assert update == SchedulingMetadataUpdate(
        prompt_token_ids=(1, 2),
        duplex_perf_chunk=(0, 2),
    )


def test_default_adapter_extracts_duplex_perf_chunk_without_codes() -> None:
    update = DefaultSchedulingMetadataAdapter().extract(
        {"meta": {"duplex_perf_chunk": [1, 3]}},
        model_mode="generation",
    )

    assert update == SchedulingMetadataUpdate(duplex_perf_chunk=(1, 3))


def test_default_adapter_ignores_invalid_duplex_perf_chunk() -> None:
    update = DefaultSchedulingMetadataAdapter().extract(
        {"meta": {"duplex_perf_chunk": [0]}},
        model_mode="generation",
    )

    assert update is None


def test_default_adapter_keeps_ar_prompt_tokens_unchanged() -> None:
    update = DefaultSchedulingMetadataAdapter().extract(
        {"codes": {"audio": [1, 2]}, "meta": {"next_stage_prompt_len": 2}},
        model_mode="ar",
    )

    assert update == SchedulingMetadataUpdate(resize_prompt_to=2)


def test_default_adapter_extracts_ar_decode_span_chunk_credits() -> None:
    update = DefaultSchedulingMetadataAdapter().extract(
        {"meta": {"decode_span": True, "committed_token_count": 4}},
        model_mode="ar",
    )
    assert update == SchedulingMetadataUpdate(chunk_step_credits=4)

    tensor_update = DefaultSchedulingMetadataAdapter().extract(
        {
            "meta": {
                "decode_span": torch.tensor(True),
                "committed_token_count": torch.tensor(3),
            }
        },
        model_mode="ar",
    )
    assert tensor_update == SchedulingMetadataUpdate(chunk_step_credits=3)

    # Non-AR stages, non-decode-span chunks, and invalid counts remain default.
    assert (
        DefaultSchedulingMetadataAdapter().extract(
            {"meta": {"decode_span": True, "committed_token_count": 4}},
            model_mode="generation",
        )
        is None
    )
    assert (
        DefaultSchedulingMetadataAdapter().extract(
            {"meta": {"committed_token_count": 4}},
            model_mode="ar",
        )
        is None
    )
    assert (
        DefaultSchedulingMetadataAdapter().extract(
            {"meta": {"decode_span": True, "committed_token_count": True}},
            model_mode="ar",
        )
        is None
    )
    assert (
        DefaultSchedulingMetadataAdapter().extract(
            {"meta": {"decode_span": torch.tensor([True, True]), "committed_token_count": torch.tensor([2, 3])}},
            model_mode="ar",
        )
        is None
    )


def test_resolve_accepts_an_adapter_instance() -> None:
    class CustomAdapter:
        def extract(self, payload, *, model_mode):
            del payload, model_mode
            return SchedulingMetadataUpdate(resize_prompt_to=7)

    adapter = resolve_scheduling_metadata_adapter(CustomAdapter())

    assert adapter.extract({}, model_mode="generation") == SchedulingMetadataUpdate(resize_prompt_to=7)


def test_resolve_rejects_an_incompatible_extract_signature() -> None:
    class WrongSignatureAdapter:
        def extract(self):
            return None

    with pytest.raises(TypeError, match=r"extract\(payload, \*, model_mode=\.\.\.\)"):
        resolve_scheduling_metadata_adapter(WrongSignatureAdapter())


def test_resolve_rejects_a_non_callable_extract() -> None:
    class NonCallableExtractAdapter:
        extract = None

    with pytest.raises(TypeError, match="scheduling_metadata_adapter.extract must be callable"):
        resolve_scheduling_metadata_adapter(NonCallableExtractAdapter())
