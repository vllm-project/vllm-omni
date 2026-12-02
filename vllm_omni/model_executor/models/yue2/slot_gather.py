# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Gather request-owned YuE2 latent frames into the NAR query layout."""

from vllm.triton_utils import tl, triton


@triton.jit
def gather_slot_queries(addresses, bounds, output, num_rows: tl.constexpr, row_tile: tl.constexpr, width: tl.constexpr):
    query = tl.program_id(0)
    rows = tl.arange(0, row_tile)
    ends = tl.load(bounds + rows + 1, mask=rows < num_rows, other=2147483647)
    row = tl.sum((ends <= query).to(tl.int32), axis=0)
    safe_row = tl.minimum(row, num_rows - 1)
    start = tl.load(bounds + safe_row)
    end = tl.load(bounds + safe_row + 1)
    address = tl.load(addresses + safe_row)
    source = address.to(tl.pointer_type(output.dtype.element_ty))
    cols = tl.arange(0, width)
    valid = (row < num_rows) & (query > start) & (query < end - 1)
    values = tl.load(source + (query - start - 1) * width + cols, mask=valid, other=0)
    tl.store(output + query * width + cols, values)
