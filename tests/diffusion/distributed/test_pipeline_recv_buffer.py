# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from unittest.mock import Mock

import pytest
import torch

from vllm_omni.diffusion.distributed.group_coordinator import PipelineGroupCoordinator
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.diffusion, pytest.mark.parallel, pytest.mark.core_model, pytest.mark.cpu]


@pytest.fixture
def coordinator(monkeypatch):
    monkeypatch.setattr(torch.distributed, "get_rank", lambda: 0)
    monkeypatch.setattr(torch.distributed, "new_group", lambda ranks, backend: object())
    monkeypatch.setattr(current_omni_platform, "get_torch_device", lambda local_rank: torch.device("cpu"))
    coordinator = PipelineGroupCoordinator(group_ranks=[[0, 1]], local_rank=0, torch_distributed_backend="gloo")
    coordinator.set_recv_buffer(
        num_pipefusion_patches=2,
        patches_shape_list=[[2, 3], [1, 3]],
        feature_map_shape=[3, 3],
        dtype=torch.float32,
    )
    return coordinator


def test_set_recv_buffer_allocates_latent_patches_and_full_map(coordinator):
    for idx, shape in [(0, (2, 3)), (1, (1, 3)), (-1, (3, 3))]:
        tensor = coordinator.recv_buffer["latent"][idx]
        assert tensor.shape == shape
        assert tensor.dtype == torch.float32
        assert tensor.device == torch.device("cpu")


@pytest.mark.parametrize("idx", [0, 1, -1])
def test_queued_recv_reuses_buffer_for_known_shape(coordinator, monkeypatch, idx):
    buffer = coordinator.recv_buffer["latent"][idx]
    coordinator.recv_shape["latent"] = {idx: buffer.shape}
    communicate_shapes = Mock(return_value=None)
    monkeypatch.setattr(coordinator, "_communicate_shapes", communicate_shapes)

    sentinel = 7
    work = Mock(spec=["wait"])

    def irecv(tensor):
        assert tensor is buffer
        work.wait.side_effect = lambda: tensor.fill_(sentinel)
        return work

    monkeypatch.setattr(coordinator, "_pipeline_irecv", irecv)
    coordinator.add_pipeline_recv_task(idx)
    coordinator.recv_next()
    communicate_shapes.assert_called_once_with(tensor_send_to_next=None, recv_prev=False)
    work.wait.assert_not_called()
    assert torch.count_nonzero(buffer).item() == 0

    received = coordinator.get_pipeline_recv_data(idx)
    work.wait.assert_called_once_with()
    assert received is buffer
    assert torch.equal(received, torch.full_like(buffer, sentinel))
