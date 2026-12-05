# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Snapshot the NPU policy result without fencing its submission stream."""

import torch


def npu_sampling_snapshot(model, tokens):
    if tokens.device.type != "npu" or not getattr(model.config, "duplex_npu_sample_snapshot", False):
        return None

    host = torch.empty(tokens.shape, dtype=tokens.dtype, pin_memory=True)
    event = torch.npu.Event()
    host.copy_(tokens, non_blocking=True)
    event.record(torch.npu.current_stream(tokens.device))

    return host, event
