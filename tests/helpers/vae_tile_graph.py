# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from vllm_omni.diffusion.vae_tile_runtime import DeviceSubmissionGate


def assert_replica_ownership(backend):
    example = torch.zeros(1, device=backend.device)
    signature = (tuple(example.shape), example.dtype, str(example.device))
    backend.open(3)

    def decode(x):
        return x + 1

    with DeviceSubmissionGate().authorize_capture("test") as auth:
        backend.capture_replicas({signature: example}, decode, {signature: 2}, authorization=auth)

    left = backend.submit(0, decode, example + 2)
    right = backend.submit(2, decode, example + 3)
    backend.synchronize()
    values = sorted(replica.static_input.item() for replica in backend._graphs[signature])
    assert values == [2, 3]
    with pytest.raises(RuntimeError, match="No idle graph replica"):
        backend.submit(1, decode, example + 4)

    backend.discard(left)
    next_unit = backend.submit(1, decode, example + 4)
    saved = backend.finish(right)
    assert not saved.is_inference()
    assert saved.item() == 4
    saved.add_(1)
    assert backend.finish(backend.submit(2, decode, example + 7)).item() == 8
    assert saved.item() == 5
    assert backend.finish(next_unit).item() == 5
    backend.release("done")


def assert_temporary_workspace_measured(backend):
    example = torch.zeros(1, device=backend.device)
    workspace_bytes = 2**20

    def decode(x):
        workspace = x.new_empty(workspace_bytes, dtype=torch.uint8)
        output = x + 1
        del workspace
        return output

    with DeviceSubmissionGate().authorize_capture("test") as auth:
        profile = backend.measure_costs({"test": example}, authorization=auth, execute=decode)
    cost = profile.signatures["test"]
    assert cost.first_replica_bytes >= workspace_bytes
    assert cost.additional_replica_bytes >= workspace_bytes
    backend.release("done")
