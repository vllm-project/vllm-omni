# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Opt-in dump of a captured row's pre-measure logits.

``VLLM_OMNI_DUPLEX_RAW_LOGITS_DIR`` is read once at import. Unset, every call
returns on the ``None`` check and does no tensor work. Set, each captured row
is written beside an ``index.jsonl`` line. A dump failure is logged once per
process and never raised into sampling.
"""

from __future__ import annotations

import json
import os
import threading
from typing import Any

from vllm.logger import init_logger

logger = init_logger(__name__)

RAW_LOGITS_DIR: str | None = os.environ.get("VLLM_OMNI_DUPLEX_RAW_LOGITS_DIR") or None

_lock = threading.Lock()
_warned = False


def dump_capture_logits(payload: dict[str, Any], logits_row: Any) -> None:
    """Write one row when the diagnostic directory is set."""
    if RAW_LOGITS_DIR is None:
        return
    try:
        _write(payload, logits_row)
    except Exception:
        global _warned
        if not _warned:
            _warned = True
            logger.warning("duplex raw-logit dump failed; further failures are silent", exc_info=True)


def _write(payload: dict[str, Any], logits_row: Any) -> None:
    import torch

    session_id = str(payload["session_id"])
    unit_index = int(payload["unit_index"])
    seq = int(payload["seq"])
    name = f"{session_id}__u{unit_index:06d}__s{seq:08d}.pt"
    path = os.path.join(RAW_LOGITS_DIR or "", name)
    row = logits_row.detach()
    torch.save(row, path)
    sampling = payload.get("sampling_params") or {}
    record = {
        "session_id": session_id,
        "unit_index": unit_index,
        "seq": seq,
        "epoch": int(payload.get("epoch") or 0),
        "token_id": int(payload["token_ids"][0]),
        "action_kind": str((payload.get("action_kinds") or [""])[0]),
        "temperature": sampling.get("temperature"),
        "top_k": sampling.get("top_k"),
        "top_p": sampling.get("top_p"),
        "response_index": payload.get("response_index"),
        "effective_seed": payload.get("effective_seed"),
        "path": name,
        "vocab_size": int(row.shape[-1]),
    }
    with _lock:
        with open(os.path.join(RAW_LOGITS_DIR or "", "index.jsonl"), "a", encoding="utf-8") as handle:
            handle.write(json.dumps(record) + "\n")
