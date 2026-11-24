# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
# SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
"""Programmatic dependent launch (PDL) device helpers of the Blackwell GEMM."""

from __future__ import annotations

from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import dsl_user_op

# A memory clobber, as in CUTLASS C++: no memory access moves across the asm.
_PDL_ASM_CONSTRAINTS = "~{memory}"


def is_power_of_2(x: int) -> bool:
    return x > 0 and (x & (x - 1)) == 0


@dsl_user_op
def griddepcontrol_wait(*, loc=None, ip=None) -> None:
    """Wait until the previous grid has finished and flushed its memory."""
    llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string="griddepcontrol.wait;",
        constraints=_PDL_ASM_CONSTRAINTS,
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def griddepcontrol_launch_dependents(*, loc=None, ip=None) -> None:
    """Let the dependent grid launch (a scheduling hint; it does not change results)."""
    llvm.inline_asm(
        res=None,
        operands_=[],
        asm_string="griddepcontrol.launch_dependents;",
        constraints=_PDL_ASM_CONSTRAINTS,
        has_side_effects=True,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )
