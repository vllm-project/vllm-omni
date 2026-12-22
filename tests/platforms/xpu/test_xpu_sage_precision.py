# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""SAGE_ATTN_PRECISION: one value selects every XPU Sage / ring kernel and precision."""

import importlib
import sys

import pytest

from vllm_omni.platforms.xpu.attention.precision import parse_sage_attn_precision

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize(
    ("value", "sage_attn", "kernel", "ring_precision", "klox_ring", "forced"),
    [
        (None, "auto", "hybrid", None, None, "bf16"),
        ("", "auto", "hybrid", None, None, "bf16"),
        ("auto", "auto", "hybrid", None, None, "bf16"),
        ("mxfp_hybrid", "auto", "hybrid", "fp8_mixed", "hybrid", "mxfp8"),
        (" MXFP4 ", "auto", "pure", "mxfp4", "pure", "mxfp8"),
        ("mxfp8", "mxfp8", "hybrid", "mxfp8", None, "mxfp8"),
    ],
)
def test_derivation(value, sage_attn, kernel, ring_precision, klox_ring, forced):
    p = parse_sage_attn_precision(value)
    assert (p.sage_attn, p.sage_attn3_kernel, p.deepsymm_ring_precision, p.klox_ring, p.forced_blocks) == (
        sage_attn,
        kernel,
        ring_precision,
        klox_ring,
        forced,
    )
    assert p.explicit == (p.value != "auto")


@pytest.mark.parametrize("value", ["hybrid", "pure", "bf16", "fp8", "fp8_mixed", "sage_v3_pure", "mxfp4:bf16"])
def test_unknown_values_raise(value):
    with pytest.raises(ValueError, match="SAGE_ATTN_PRECISION"):
        parse_sage_attn_precision(value)


class _NoDeepSymm:
    """Meta-path finder that fails the test if anything imports deep_symm."""

    def find_spec(self, name, path=None, target=None):
        if name.split(".")[0] == "deep_symm":
            raise AssertionError(f"non-ring code imported {name}")
        return None


@pytest.mark.parametrize("precision", ["mxfp4", "mxfp_hybrid", "mxfp8"])
def test_non_ring_backends_never_import_deep_symm(monkeypatch, precision):
    import vllm_omni.platforms as platforms

    monkeypatch.setenv("SAGE_ATTN_PRECISION", precision)
    monkeypatch.setattr(platforms.current_omni_platform, "is_xpu", lambda: True)
    monkeypatch.setattr("vllm_omni.platforms.xpu.utils.is_xe3p", lambda: True)
    for name in [m for m in sys.modules if m.split(".")[0] == "deep_symm"]:
        monkeypatch.delitem(sys.modules, name)
    monkeypatch.setattr(sys, "meta_path", [_NoDeepSymm(), *sys.meta_path])
    for module in ("vllm_omni.platforms.xpu.attention.sage_attn", "vllm_omni.platforms.xpu.attention.sage_attn3"):
        monkeypatch.delitem(sys.modules, module, raising=False)
        importlib.import_module(module)
    assert not [m for m in sys.modules if m.split(".")[0] == "deep_symm"]
