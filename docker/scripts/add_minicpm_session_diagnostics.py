# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Install failure-only logs in the comparison image's MiniCPM Session runtime."""

import hashlib
import json
from importlib.util import find_spec
from pathlib import Path

ADAPTER_LOGS = (
    (
        "            elif self.tail_cap_reached:\n",
        '''                logger.warning(
                    "MiniCPM response incomplete: cause=tail_budget response_id=%s input_unit=%s input_end=%s",
                    reply.response_id, input_unit_index, is_input_end,
                )
''',
    ),
    (
        "            elif is_speech_cut:\n",
        '''                logger.warning(
                    "MiniCPM response incomplete: cause=talker_cut response_id=%s input_unit=%s input_end=%s",
                    reply.response_id, input_unit_index, is_input_end,
                )
''',
    ),
    (
        "        try:\n            await super().process(\n"
        "                Unit(\n                    index=next_unit_index,",
        '''        if self.output_converter.tail_cap_reached:
            logger.warning(
                "MiniCPM tail exhausted: response_id=%s max_tail_units=%s "
                "last_input_unit=%s completed_input_unit=%s",
                reply.response_id if reply is not None else None,
                max_tail_units,
                last_input_unit_index,
                reply.completed_input_unit_index if reply is not None else None,
            )
''',
    ),
)

TALKER_TRIGGER = '        payload.data["is_speech_cut"] = is_turn_end and owes_speech\n'
TALKER_LOG = '''        if payload.data["is_speech_cut"]:
            import logging

            logging.getLogger(__name__).warning(
                "MiniCPM talker cut: session=%s request_id=%s unit_kind=%s input_tokens=%s "
                "codec_tokens=%s max_new_tokens=%s drain_units_left=%s ended_with_codec_eos=%s",
                session_identity.id, payload.request_id, state.unit_kind,
                len(request_data.req.origin_input_ids), len(codec_tokens),
                request_data.max_new_tokens, state.drain_units_left,
                bool(codec_tokens) and codec_tokens[-1] == self.model.codec_eos_id,
            )
'''


def install(directory: Path) -> dict[str, dict[str, str]]:
    adapter = directory / "session_adapters.py"
    talker = directory / "talker_session.py"
    if not adapter.is_file() or not talker.is_file():
        print("MiniCPM Session diagnostics unavailable: expected source files are missing", flush=True)
        return {}
    adapter_text = adapter.read_text(encoding="utf-8")
    talker_text = talker.read_text(encoding="utf-8")
    if "MiniCPM response incomplete: cause=tail_budget" in adapter_text and TALKER_LOG in talker_text:
        return {}
    if any(adapter_text.count(anchor) != 1 for anchor, _ in ADAPTER_LOGS) or talker_text.count(TALKER_TRIGGER) != 1:
        print("MiniCPM Session diagnostics unavailable: upstream source has changed", flush=True)
        return {}

    original_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (adapter, talker)}

    for anchor, log in ADAPTER_LOGS[:2]:
        adapter_text = adapter_text.replace(anchor, anchor + log, 1)
    anchor, log = ADAPTER_LOGS[2]
    adapter_text = adapter_text.replace(anchor, log + anchor, 1)
    talker_text = talker_text.replace(TALKER_TRIGGER, TALKER_TRIGGER + TALKER_LOG, 1)
    compile(adapter_text, str(adapter), "exec")
    compile(talker_text, str(talker), "exec")
    adapter.write_text(adapter_text, encoding="utf-8")
    talker.write_text(talker_text, encoding="utf-8")
    print("Installed MiniCPM Session failure diagnostics", flush=True)
    return {
        p.name: {
            "upstream_sha256": original_hashes[p.name],
            "patched_sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        }
        for p in (adapter, talker)
    }


if __name__ == "__main__":
    package = find_spec("sglang_omni")
    if package is None or not package.submodule_search_locations:
        print("MiniCPM Session diagnostics unavailable: sglang_omni is missing", flush=True)
    else:
        evidence = Path("/opt/comparison-npu-installation.json")
        data = json.loads(evidence.read_text(encoding="utf-8"))
        patched = install(Path(package.submodule_search_locations[0]) / "models" / "minicpm_o")
        if patched:
            data["minicpm_session_diagnostic_patch"] = patched
            evidence.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n", encoding="utf-8")
