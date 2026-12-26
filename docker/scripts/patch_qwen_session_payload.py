# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Drop consumed encoder inputs before Qwen3-Omni Session sends data to thinker."""

import hashlib
from pathlib import Path

SOURCE = "models/qwen3_omni/native_stages.py"
IMPORT = "from sglang_omni.models.qwen3_omni.merge import build_thinker_inputs"
BUILD = "            state.thinker_inputs = build_thinker_inputs(state, state.encoder_outs)"


def apply_qwen_session_payload_pruning(package: Path) -> dict:
    path = package / SOURCE
    original = path.read_bytes()
    source = original.decode("utf-8")
    if source.count(IMPORT) != 1 or source.count(BUILD) != 1:
        raise ValueError(f"Qwen Session payload patch does not match upstream source in {SOURCE}")
    source = source.replace(IMPORT, IMPORT + ", prune_preprocessing_for_thinker", 1)
    source = source.replace(
        BUILD,
        BUILD + "\n"
        "            prune_preprocessing_for_thinker(state, state.encoder_outs)\n"
        "            state.encoder_inputs = {}\n"
        "            for encoder_stage in state.encoder_outs:\n"
        "                state.engine_outputs.pop(encoder_stage, None)\n"
        "            state.encoder_outs = {}",
        1,
    )
    compile(source, str(path), "exec")
    updated = source.encode("utf-8")
    path.write_bytes(updated)
    return {
        "name": "qwen_session_payload_pruning",
        "files": [
            {
                "path": SOURCE,
                "upstream_sha256": hashlib.sha256(original).hexdigest(),
                "patched_sha256": hashlib.sha256(updated).hexdigest(),
            }
        ],
    }
