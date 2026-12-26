# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from functools import lru_cache

import numpy as np


def cubic_weight(distance):
    x = abs(distance)
    if x < 1:
        return ((1.5 * x - 2.5) * x) * x + 1.0
    if x < 2:
        return ((-0.5 * x + 2.5) * x - 4.0) * x + 2.0
    return 0.0


@lru_cache(maxsize=32)
def filter_table(source, target):
    scale = source / target
    inverse = 1.0 / scale
    support = 2.0 * scale
    starts = np.empty(target, dtype=np.int32)
    counts = np.empty(target, dtype=np.int32)
    values = []
    for position in range(target):
        center = (position + 0.5) * scale
        first = max(0, int(center - support + 0.5))
        last = min(source, int(center + support + 0.5))
        weights = [cubic_weight((tap - center + 0.5) * inverse) for tap in range(first, last)]
        norm = sum(weights)
        quantized = [int(value / norm * (1 << 22) + (0.5 if value >= 0 else -0.5)) for value in weights]
        assert 255 * sum(map(abs, quantized)) + (1 << 21) < (1 << 31)
        starts[position], counts[position] = first, last - first
        values.append(quantized)
    table = np.zeros((target, int(counts.max())), dtype=np.int32)
    for row, weights in enumerate(values):
        table[row, : len(weights)] = weights
    return starts, counts, table
