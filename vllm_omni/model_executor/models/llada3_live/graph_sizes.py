# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Request widths for auxiliary CUDA graphs, independent of session capacity."""


def graph_sizes(capacity: int, sizes: list[int] | None) -> tuple[int, ...]:
    if sizes is None:
        # Preserve dense small batches, then grow geometrically.
        sizes = [*range(1, 9), *(1 << i for i in range(4, capacity.bit_length()))]
    if not isinstance(sizes, (list, tuple)) or any(type(n) is not int or n < 1 for n in sizes):
        raise ValueError("CUDA graph request sizes must be a list of positive integers")
    return tuple(sorted({n for n in sizes if n <= capacity}))
