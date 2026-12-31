# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""CPU unit tests for MiniCPM-o 5.5 Ascend 910B2 optimization helpers."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm_omni.core.sched.pd_rotation import LocalPDRotator
from vllm_omni.worker.ngram_adapter import is_thinker_ngram

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def test_pd_rotator_sets_decode_budget_for_minicpmo55_npu():
    cfg = SimpleNamespace(
        model_config=SimpleNamespace(
            session_mode="duplex",
            model_stage="llm",
            model_arch="MiniCPMO55OmniForConditionalGeneration",
        ),
        device_config=SimpleNamespace(device_type="npu"),
        additional_config={"minicpmo_duplex_split_prefill_decode": True},
    )
    rotator = LocalPDRotator.from_vllm_config(cfg)
    assert rotator is not None
    assert rotator._decode_budget == 12

    cuda_cfg = SimpleNamespace(
        model_config=cfg.model_config,
        device_config=SimpleNamespace(device_type="cuda"),
        additional_config=cfg.additional_config,
    )
    cuda_rotator = LocalPDRotator.from_vllm_config(cuda_cfg)
    assert cuda_rotator is not None
    assert cuda_rotator._decode_budget == 1


def test_is_thinker_ngram_enables_minicpmo55_turn_on_npu():
    npu_turn = SimpleNamespace(
        speculative_config=SimpleNamespace(method="ngram"),
        model_config=SimpleNamespace(
            model_stage="llm",
            architecture="MiniCPMO55OmniForConditionalGeneration",
            session_mode="turn",
        ),
        device_config=SimpleNamespace(device_type="npu"),
    )
    assert is_thinker_ngram(npu_turn) is True

    npu_duplex = SimpleNamespace(
        speculative_config=npu_turn.speculative_config,
        model_config=SimpleNamespace(
            model_stage="llm",
            architecture="MiniCPMO55OmniForConditionalGeneration",
            session_mode="duplex",
        ),
        device_config=SimpleNamespace(device_type="npu"),
    )
    assert is_thinker_ngram(npu_duplex) is False

    cuda_turn = SimpleNamespace(
        speculative_config=npu_turn.speculative_config,
        model_config=npu_turn.model_config,
        device_config=SimpleNamespace(device_type="cuda"),
    )
    assert is_thinker_ngram(cuda_turn) is False


def test_supported_fused_params_accepts_full_vocab_minicpmo55():
    pytest.importorskip("vllm_ascend")
    from vllm_omni.platforms.npu.models.minicpmo_talker_fused_decode import _supported_fused_params

    eos = 6561
    # MiniCPM-o 4.5 top-k/top-p profile.
    assert _supported_fused_params(((eos,), eos, (), 0.8, 100, 0.8, 0.0, 1.05, 0.0, 0.0, False), eos)
    # MiniCPM-o 5.5 full-vocabulary profile.
    assert _supported_fused_params(((eos,), eos, (), 0.65, -1, 1.0, 0.0, 1.05, 0.0, 0.0, False), eos)
    assert _supported_fused_params(((eos,), eos, (eos,), 0.65, 0, 1.0, 0.0, 1.0, 0.0, 0.0, False), eos)
    # Unsupported settings remain gated out.
    assert not _supported_fused_params(((eos,), eos, (), 0.0, -1, 1.0, 0.0, 1.05, 0.0, 0.0, False), eos)
    assert not _supported_fused_params(((eos,), eos, (), 0.65, 50, 0.9, 0.0, 1.05, 0.0, 0.0, False), eos)
    assert not _supported_fused_params(((eos,), eos, (), 0.65, -1, 0.9, 0.0, 1.05, 0.0, 0.0, False), eos)


def test_resolve_bucket_rows_maps_active_rows_to_smallest_bucket():
    pytest.importorskip("vllm_ascend")
    from vllm_omni.platforms.npu.models.minicpmo_talker_fused_batch import _resolve_bucket_rows

    default_runner = SimpleNamespace(vllm_config=SimpleNamespace(additional_config={}))
    assert _resolve_bucket_rows(default_runner, 5) == 5

    bucketed_runner = SimpleNamespace(
        vllm_config=SimpleNamespace(additional_config={"fused_batch_buckets": [2, 4, 8, 16]})
    )
    assert _resolve_bucket_rows(bucketed_runner, 2) == 2
    assert _resolve_bucket_rows(bucketed_runner, 3) == 4
    assert _resolve_bucket_rows(bucketed_runner, 5) == 8
    assert _resolve_bucket_rows(bucketed_runner, 13) == 16
    assert _resolve_bucket_rows(bucketed_runner, 17) is None


def test_install_sliced_prompt_logprobs_scores_only_suffix_rows(monkeypatch):
    pytest.importorskip("vllm_ascend")
    from vllm.v1.worker.gpu.sample import prompt_logprob as plp_mod

    from vllm_omni.platforms.npu.worker.npu_omni_model_runner import _install_sliced_prompt_logprobs

    captured: dict[str, Any] = {}

    def fake_get_ids(num_tokens, query_start_loc, idx_mapping, num_computed_tokens, all_token_ids):
        return torch.arange(100, 100 + num_tokens, dtype=torch.int64)

    def fake_chunked(token_ids, hidden, logits_fn, max_num, mode):
        captured["token_ids"] = token_ids.tolist()
        captured["hidden_rows"] = hidden.shape[0]
        n = token_ids.shape[0]
        return (
            token_ids.to(torch.int32).unsqueeze(1).repeat(1, max_num + 1),
            torch.zeros((n, max_num + 1), dtype=torch.float32),
            torch.ones((n,), dtype=torch.int32),
        )

    monkeypatch.setattr(plp_mod, "get_prompt_logprobs_token_ids", fake_get_ids)
    monkeypatch.setattr(plp_mod, "compute_prompt_logprobs_with_chunking", fake_chunked)

    original = MagicMock(return_value={"fallback": True})
    worker = SimpleNamespace(
        uses_prompt_logprobs=np.array([True, True]),
        num_prompt_logprobs=np.array([1, 1], dtype=np.int32),
        prompt_logprob_start=np.array([4, 3], dtype=np.int32),
        in_progress_prompt_logprobs={"r0": [], "r1": []},
        logprobs_mode="raw_logprobs",
        compute_prompt_logprobs=original,
    )
    _install_sliced_prompt_logprobs(worker)

    # Req 0: len 7 (indices 0..6), start=4 -> score rows [4, 5] (2 rows).
    # Req 1: len 6 (indices 7..12), start=3 -> score rows [10, 11] (2 rows).
    input_batch = SimpleNamespace(
        idx_mapping_np=np.array([0, 1]),
        idx_mapping=torch.tensor([0, 1]),
        num_computed_prefill_tokens_np=np.array([0, 0]),
        prefill_len_np=np.array([7, 6]),
        num_scheduled_tokens=np.array([7, 6]),
        query_start_loc_np=np.array([0, 7, 13]),
        query_start_loc=torch.tensor([0, 7, 13]),
        num_tokens=13,
        req_ids=["r0", "r1"],
    )
    hidden = torch.randn(13, 8)
    out = worker.compute_prompt_logprobs(
        lambda x: x,
        hidden,
        input_batch,
        torch.zeros((2, 16), dtype=torch.int64),
        torch.zeros((2,), dtype=torch.int32),
        np.array([7, 6]),
    )

    original.assert_not_called()
    assert captured["hidden_rows"] == 4
    assert captured["token_ids"] == [104, 105, 110, 111]
    assert set(out.keys()) == {"r0", "r1"}
    assert out["r0"].logprob_token_ids[:, 0].tolist() == [104, 105]
    assert out["r1"].logprob_token_ids[:, 0].tolist() == [110, 111]
