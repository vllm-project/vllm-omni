# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Stage all head groups and replicated Q/K/V rows with one BF16 launch."""

import torch
from vllm.triton_utils import tl, triton


@triton.jit(
    do_not_specialize=["sources", "destinations", "query_rows", "prefix_query_rows", "prefix_kv_rows"],
    do_not_specialize_on_alignment=["query_rows", "prefix_query_rows", "prefix_kv_rows"],
)
def _stage(
    sources,
    destinations,
    widths: tl.constexpr,
    pitches: tl.constexpr,
    columns: tl.constexpr,
    fields: tl.constexpr,
    wide_offsets: tl.constexpr,
    query_rows,
    prefix_query_rows,
    prefix_kv_rows,
    block: tl.constexpr,
):
    tile = tl.program_id(0)
    first = 0
    for i in tl.static_range(len(widths)):
        if fields[i] < 3:
            rows = query_rows
        elif fields[i] == 3:
            rows = prefix_query_rows
        else:
            rows = prefix_kv_rows
        if wide_offsets[i]:
            rows = rows.to(tl.int64)
        count = tl.cdiv(rows * widths[i], block)
        if (tile >= first) & (tile < first + count):
            local = tile - first
            if wide_offsets[i]:
                local = local.to(tl.int64)
            offset = local * block + tl.arange(0, block)
            row, col = offset // widths[i], offset % widths[i]
            src = sources[fields[i]].to(tl.pointer_type(tl.uint16))
            dst = destinations[i].to(tl.pointer_type(tl.uint16))
            value = tl.load(src + row * pitches[fields[i]] + columns[i] + col, row < rows, other=0)
            tl.store(dst + offset, value, row < rows)
        first += count


def prepare_staging(plan, pitches):
    """Compile without a probe launch; row counts stay runtime scalar arguments."""
    targets: list[torch.Tensor] = []
    columns: list[int] = []
    fields: list[int] = []
    independent_prefix = plan.query_prefix and getattr(plan, "prepared_attention", None) is not None
    prefix_fields = ((3,) if plan.query_prefix and not independent_prefix else ()) + ((4, 5) if plan.prefix else ())
    for local, prefix, offset in zip(plan.local_inputs, plan.prefix_inputs, plan.offsets, strict=True):
        if independent_prefix:
            prefix = prefix[1:]
        group = (*local, *prefix)
        targets.extend(group)
        fields.extend((0, 1, 2, *prefix_fields))
        columns.extend([(plan.rank * sum(plan.widths) + offset) * plan.d] * len(group))
    widths = tuple(t.shape[2] * t.shape[3] for t in targets)
    rows = tuple(t.shape[1] for t in targets)
    block = 1024
    wide = tuple(
        r * w + block >= 2**31 or r * pitches[f] + c + w >= 2**31
        for r, w, f, c in zip(rows, widths, fields, columns, strict=True)
    )
    grid = (sum(triton.cdiv(r * w, block) for r, w in zip(rows, widths, strict=True)), 1, 1)
    destinations = tuple(t.data_ptr() for t in targets)
    args = (
        destinations,
        widths,
        pitches,
        tuple(columns),
        tuple(fields),
        wide,
        plan.s,
        plan.query_prefix,
        plan.prefix,
        block,
    )
    kernel = _stage.warmup((destinations[0],) * 6, *args, grid=grid, num_warps=4)
    launch = kernel[grid]

    def stage(sources):
        launch(sources, *args)

    return stage
