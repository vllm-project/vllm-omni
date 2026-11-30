# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""The raw-logit dump is off unless its directory is set, and a failure stays inside the dump."""

from __future__ import annotations

import json

import pytest
import torch

from vllm_omni.engine.duplex import raw_logits

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


def _payload() -> dict:
    return {
        "session_id": "sess",
        "unit_index": 3,
        "seq": 8,
        "epoch": 0,
        "token_ids": [11],
        "sampling_params": {"temperature": 0.7, "top_k": 20, "top_p": 0.8},
        "response_index": 1,
        "effective_seed": 4,
    }


def test_dump_does_no_work_when_the_directory_is_unset(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(raw_logits, "RAW_LOGITS_DIR", None)
    raw_logits.dump_capture_logits(_payload(), torch.tensor([1.0, 2.0]))
    assert list(tmp_path.iterdir()) == []


def test_dump_writes_one_row_and_an_index_line(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(raw_logits, "RAW_LOGITS_DIR", str(tmp_path))
    raw_logits.dump_capture_logits(_payload(), torch.tensor([1.0, 2.0, 3.0]))
    saved = torch.load(tmp_path / "sess__u000003__s00000008.pt")
    assert saved.tolist() == [1.0, 2.0, 3.0]
    record = json.loads((tmp_path / "index.jsonl").read_text(encoding="utf-8"))
    assert record["path"] == "sess__u000003__s00000008.pt"
    assert record["temperature"] == 0.7
    assert record["vocab_size"] == 3


def test_a_dump_failure_is_swallowed(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(raw_logits, "RAW_LOGITS_DIR", str(tmp_path))
    monkeypatch.setattr(raw_logits, "_warned", False)
    raw_logits.dump_capture_logits(_payload(), object())
    assert list(tmp_path.iterdir()) == []
