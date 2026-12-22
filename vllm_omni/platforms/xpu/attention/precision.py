# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""``SAGE_ATTN_PRECISION`` on Intel XPU: one attention-precision knob for every XPU Sage / ring kernel.

Values and what they select::

    value          SAGE_ATTN   SAGE_ATTN_3  DeepSymm ring    deepklox ring     forced
                   (deepklox)  kernel       precision        (no deep_symm)    blocks
    unset / auto   auto        hybrid       bf16             -                 bf16
    mxfp_hybrid    auto        hybrid       fp8_mixed        Sage V3 hybrid    mxfp8
    mxfp4          auto        pure         mxfp4            Sage V3 pure      mxfp8
    mxfp8          mxfp8       hybrid       mxfp8            -                 mxfp8

- ``mxfp_hybrid`` is MXFP4 Q/K + MXFP8 P/V (Sage V3 hybrid, DeepSymm ``fp8_mixed``); ``mxfp4`` is MXFP4 for
  both (Sage V3 pure); ``mxfp8`` is SageAttention V2 MXFP8.
- Ring attention runs on DeepSymm whenever deep_symm has its ring kernel, and on the matching deepklox Sage V3
  ring only when deep_symm is not installed; otherwise on the generic SDPA ring. Every non-ring path
  (``SAGE_ATTN``, ``SAGE_ATTN_3``, forced blocks on one card) runs on deepklox.
- ``SAGE_ATTN_FORCE_SDPA_BLOCKS`` blocks run at bf16 (FLASH_ATTN on one card, the BF16 DeepSymm / generic SDPA
  ring under ring) for the default, and at SageAttention V2 MXFP8 (deepklox on one card, the DeepSymm ring at
  ``mxfp8`` under ring) for the MX values.
"""

import os
from dataclasses import dataclass

SAGE_ATTN_PRECISION_ENV = "SAGE_ATTN_PRECISION"
FORCED_BLOCKS_ENV = "SAGE_ATTN_FORCE_SDPA_BLOCKS"

# value -> (SAGE_ATTN deepklox precision, SAGE_ATTN_3 kernel, DeepSymm ring precision,
#           deepklox fallback ring ("hybrid" / "pure" / None), forced-block precision)
_VALUES = {
    "auto": ("auto", "hybrid", None, None, "bf16"),
    "mxfp_hybrid": ("auto", "hybrid", "fp8_mixed", "hybrid", "mxfp8"),
    "mxfp4": ("auto", "pure", "mxfp4", "pure", "mxfp8"),
    "mxfp8": ("mxfp8", "hybrid", "mxfp8", None, "mxfp8"),
}
VALUES = tuple(_VALUES)


@dataclass(frozen=True)
class XPUSagePrecision:
    """What one ``SAGE_ATTN_PRECISION`` value selects for each XPU attention kernel."""

    value: str
    # deepklox.sageattn precision of the SAGE_ATTN backend.
    sage_attn: str
    # SAGE_ATTN_3 kernel: "hybrid" (MXFP4 QK^T + MXFP8 PV) or "pure" (MXFP4 both).
    sage_attn3_kernel: str
    # DeepSymm ring precision; None runs the ring's default (BF16).
    deepsymm_ring_precision: str | None
    # deepklox Sage V3 ring used without deep_symm: "hybrid", "pure", or None (generic SDPA ring).
    klox_ring: str | None
    # Precision of the SAGE_ATTN_FORCE_SDPA_BLOCKS blocks: "bf16" or "mxfp8".
    forced_blocks: str

    @property
    def explicit(self) -> bool:
        return self.value != "auto"


def parse_sage_attn_precision(value: str | None) -> XPUSagePrecision:
    """Parse a ``SAGE_ATTN_PRECISION`` value; an unknown name raises instead of silently picking another kernel."""
    name = (value or "").strip().lower() or "auto"
    if name not in _VALUES:
        raise ValueError(f"{SAGE_ATTN_PRECISION_ENV}={value!r}: expected one of {', '.join(VALUES)} (or unset)")
    sage_attn, kernel, ring_precision, klox_ring, forced = _VALUES[name]
    return XPUSagePrecision(name, sage_attn, kernel, ring_precision, klox_ring, forced)


def sage_attn_precision() -> XPUSagePrecision:
    """``SAGE_ATTN_PRECISION`` of this process."""
    return parse_sage_attn_precision(os.environ.get(SAGE_ATTN_PRECISION_ENV))


def forced_blocks() -> frozenset[int]:
    """Transformer layer IDs listed in ``SAGE_ATTN_FORCE_SDPA_BLOCKS``."""
    return frozenset(int(block) for block in os.environ.get(FORCED_BLOCKS_ENV, "").split(",") if block.strip())
