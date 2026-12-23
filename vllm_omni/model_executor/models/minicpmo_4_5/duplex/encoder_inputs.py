# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniCPM-o encoder input layouts and scheduling costs."""

from torch.utils._pytree import tree_flatten, tree_unflatten, treespec_dumps, treespec_loads

from vllm_omni.model_executor.common.duplex.encoder.transport import IpcInputs, mapped_tensors

_DEFAULT_ENCODER_TOKEN_BUDGET = 16384


def vision_inputs(frames) -> IpcInputs:
    pixels, layout = tree_flatten([frame["pixel_values"] for frame in frames])
    return IpcInputs("vision_ipc", pixels, (treespec_dumps(layout), [f["tgt_sizes"] for f in frames]))


def _mapped_vision_inputs(descriptor, buffer):
    dtype, shapes, layout, targets = descriptor
    pixels = tree_unflatten(mapped_tensors(dtype, shapes, buffer), treespec_loads(layout))
    return [{"pixel_values": p, "tgt_sizes": t} for p, t in zip(pixels, targets, strict=True)]


def _audio_rows(features) -> int:
    return (features["audio_features"].shape[-1] + 3) // 4
