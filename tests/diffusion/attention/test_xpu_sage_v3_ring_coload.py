# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Optional CPU smoke test for loading DeepKLOX and DeepSymm in the same process."""

from __future__ import annotations

import importlib
from types import ModuleType

import pytest

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, pytest.mark.cpu]

_DEEPKLOX_V3_SYMBOLS = ("sageattn_v3_hybrid", "sageattn_v3")
_DEEPKLOX_PHYBRID_SYMBOLS = ("sageattn_phhybrid",)
_DEEPSYMM_NATIVE_RING_SYMBOLS = ("ring_attn_ipc_get_handle", "ring_attn_ipc_p2p_copy_wait")
_DEEPSYMM_PHYBRID_RING_SYMBOL = "attn_phhybrid_ring_round"


def _import_optional(module_name: str) -> ModuleType:
    try:
        return importlib.import_module(module_name)
    except (ImportError, OSError) as exc:
        pytest.skip(f"Optional dependency {module_name!r} is unavailable: {exc}")
        raise AssertionError("unreachable") from exc


def test_deepklox_deepsymm_coload_preserves_v3_and_ring_entry_points():
    deepklox = _import_optional("deepklox")
    deepklox_native = getattr(deepklox, "_C", None)
    if deepklox_native is None:
        pytest.skip("The installed deepklox package does not expose its native _C extension.")

    v3_symbols = [
        symbol
        for symbol in _DEEPKLOX_V3_SYMBOLS
        if callable(getattr(deepklox, symbol, None)) and callable(getattr(deepklox_native, symbol, None))
    ]
    if not v3_symbols:
        pytest.skip("The installed deepklox build does not expose a SageAttention V3 entry point.")

    # Importing deep_symm.ring_attn loads deep_symm._C alongside deepklox._C.
    deep_symm = _import_optional("deep_symm")
    ring_module = getattr(deep_symm, "ring_attn", None)
    if ring_module is None:
        ring_module = _import_optional("deep_symm.ring_attn")
    deepsymm_native = _import_optional("deep_symm._C")
    if not callable(getattr(ring_module, "ring_attn_ipc_forward", None)):
        pytest.skip("The installed deep_symm.ring_attn module does not expose ring_attn_ipc_forward.")
    missing_native_symbols = [
        symbol for symbol in _DEEPSYMM_NATIVE_RING_SYMBOLS if not hasattr(deepsymm_native, symbol)
    ]
    if missing_native_symbols:
        pytest.skip(
            "The installed DeepSymm build does not expose ring-attention native symbols: "
            + ", ".join(missing_native_symbols)
        )

    # Re-importing both packages after the co-load must leave their public entry points intact.
    deepklox_after = _import_optional("deepklox")
    ring_module_after = getattr(_import_optional("deep_symm"), "ring_attn", None)
    if ring_module_after is None:
        ring_module_after = _import_optional("deep_symm.ring_attn")

    assert deepklox_after is deepklox
    deepklox_native_after = getattr(deepklox_after, "_C", None)
    assert deepklox_native_after is not None
    for symbol in v3_symbols:
        assert callable(getattr(deepklox_after, symbol, None))
        assert callable(getattr(deepklox_native_after, symbol, None))
    assert callable(getattr(ring_module_after, "ring_attn_ipc_forward", None))
    assert all(hasattr(deepsymm_native, symbol) for symbol in _DEEPSYMM_NATIVE_RING_SYMBOLS)


def test_deepklox_deepsymm_coload_preserves_phhybrid_ring_entry_points():
    deepklox = _import_optional("deepklox")
    deepklox_native = getattr(deepklox, "_C", None)
    if deepklox_native is None:
        pytest.skip("The installed deepklox package does not expose its native _C extension.")
    missing_phhybrid = [
        symbol
        for symbol in _DEEPKLOX_PHYBRID_SYMBOLS
        if not callable(getattr(deepklox, symbol, None)) or not callable(getattr(deepklox_native, symbol, None))
    ]
    if missing_phhybrid:
        pytest.skip(
            "The installed DeepKLOX build does not expose the SageAttention phhybrid entry point: "
            + ", ".join(missing_phhybrid)
        )

    deep_symm = _import_optional("deep_symm")
    ring_module = getattr(deep_symm, "ring_attn", None)
    if ring_module is None:
        ring_module = _import_optional("deep_symm.ring_attn")
    deepsymm_native = _import_optional("deep_symm._C")
    if not callable(getattr(ring_module, "ring_attn_ipc_forward", None)):
        pytest.skip("The installed deep_symm.ring_attn module does not expose ring_attn_ipc_forward.")
    if not hasattr(deepsymm_native, _DEEPSYMM_PHYBRID_RING_SYMBOL):
        pytest.skip(
            "The installed DeepSymm build does not expose the phhybrid ring native symbol "
            f"{_DEEPSYMM_PHYBRID_RING_SYMBOL!r}."
        )

    deepklox_after = _import_optional("deepklox")
    ring_module_after = getattr(_import_optional("deep_symm"), "ring_attn", None)
    if ring_module_after is None:
        ring_module_after = _import_optional("deep_symm.ring_attn")

    assert deepklox_after is deepklox
    deepklox_native_after = getattr(deepklox_after, "_C", None)
    assert deepklox_native_after is not None
    for symbol in _DEEPKLOX_PHYBRID_SYMBOLS:
        assert callable(getattr(deepklox_after, symbol, None))
        assert callable(getattr(deepklox_native_after, symbol, None))
    assert callable(getattr(ring_module_after, "ring_attn_ipc_forward", None))
    assert hasattr(deepsymm_native, _DEEPSYMM_PHYBRID_RING_SYMBOL)
