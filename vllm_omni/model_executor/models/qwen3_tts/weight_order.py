# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Weight-stream ordering helpers for the Qwen3-TTS talker loader."""

from __future__ import annotations

from collections.abc import Iterable, Iterator
from typing import TypeVar

_Tensor = TypeVar("_Tensor")

CODE_PREDICTOR_PREFIX = "talker.code_predictor."


def group_code_predictor_weights(weights: Iterable[tuple[str, _Tensor]]) -> Iterator[tuple[str, _Tensor]]:
    """Yield talker weights with every code-predictor shard at the end.

    ``AutoWeightsLoader`` walks a weight stream with ``itertools.groupby`` on
    the first name component, so a child module's ``load_weights`` only
    receives the tensors that are adjacent in the stream. ``eager``
    safetensors loading preserves checkpoint order, which interleaves the
    code-predictor shards with the rest of the talker; one layer's q/k/v or
    gate/up shards then arrive in separate calls and the fused-shard buffer
    inside ``CodePredictorBaseModel.load_weights`` cannot complete.

    Holding back only this small submodule (not the whole talker) keeps the
    stream in an order where each code-predictor layer reaches a single
    ``load_weights`` call. Sorting also makes the order deterministic across
    processes.
    """
    code_predictor: list[tuple[str, _Tensor]] = []
    for name, tensor in weights:
        if name.startswith(CODE_PREDICTOR_PREFIX):
            code_predictor.append((name, tensor))
        else:
            yield name, tensor
    code_predictor.sort(key=lambda item: item[0])
    yield from code_predictor
