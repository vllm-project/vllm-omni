# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Assert selected MM encoder backends from a server's own startup log."""

import regex as re


def assert_mm_encoder_backend(stage_log: str, backend: str, module_prefixes: tuple[str, ...]) -> None:
    """Check vLLM's selected-layer inventory, or its older MM encoder selection log.

    Inventory rows must cover each encoder prefix and never assign a different
    backend within those scopes. Legacy messages are used only without an
    inventory, so an older positive line cannot hide a current fallback.
    """
    if not module_prefixes:
        raise ValueError("At least one MM encoder module prefix is required")
    log = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", stage_log)
    if "Backends selected for " in log:
        selected: dict[str, set[str]] = {prefix: set() for prefix in module_prefixes}
        for line in log.splitlines():
            row = re.search(r"(?:^|\]\s+)\s*attention\s*\|\s*([1-9][0-9]*)\s*\|\s*(\S+)\s*\|\s*(.+)$", line)
            if row is None:
                continue
            row_backend, modules = row.group(2, 3)
            for prefix in module_prefixes:
                if re.search(r"(?:^|,\s*)" + re.escape(prefix), modules):
                    selected[prefix].add(row_backend)
        assert all(backends == {backend} for backends in selected.values()), (
            f"Expected {backend} for every MM encoder scope; selected={selected}"
        )
        return

    selected_legacy = set(
        re.findall(r"(?:^|\]\s+)Using AttentionBackendEnum\.(\w+) for MMEncoderAttention\.$", log, re.MULTILINE)
    )
    assert selected_legacy == {backend}, f"Expected {backend} for MMEncoderAttention; selected={selected_legacy}"
