# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from vllm.benchmarks.lib.endpoint_request_func import RequestFuncOutput


def prefix_cache_totals(outputs: Iterable[RequestFuncOutput]) -> tuple[int, int]:
    """Sum cached and prompt tokens over the same successful requests or turns."""
    total_cached = total_prompt = 0
    for output in outputs:
        if not output.success:
            continue
        totals = getattr(output, "prefix_cache_totals", None)
        if totals is None:
            cached = getattr(output, "cached_tokens", None)
            prompt_len = output.prompt_len
        else:
            cached, prompt_len = totals
        if cached is not None and prompt_len > 0:
            total_cached += cached
            total_prompt += prompt_len
    return total_cached, total_prompt
