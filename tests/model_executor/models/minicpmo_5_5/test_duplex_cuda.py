# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.config import DuplexOptions
from vllm_omni.model_executor.models.minicpmo_5_5.duplex.sampling import UnitSampler
from vllm_omni.model_executor.models.minicpmo_5_5.graphs import UnitGraphs

pytestmark = [pytest.mark.core_model, pytest.mark.nvidia_only]


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_sampling_graph_preserves_draws_on_device():
    graphs = UnitGraphs("sampling test", 1)
    sampler = UnitSampler(0, 1, 2, 3, (), frozenset())
    options = DuplexOptions()
    rng = torch.Generator(device="cuda").manual_seed(9)
    eager = torch.Generator(device="cuda").manual_seed(42)
    replay = torch.Generator(device="cuda").manual_seed(42)
    for i in range(6):
        logits = torch.randn(248168, dtype=torch.bfloat16, device="cuda", generator=rng)
        logits[sampler.chunk_eos] = -torch.inf
        history = [4, 5, 6, 100 + i]
        token = sampler.text(logits, options, history, (), eager)
        assert sampler.text(logits, options, history, (), replay, graphs) == token
        assert torch.equal(eager.get_state(), replay.get_state())
    assert len(graphs._graphs) == 1


@hardware_test(res={"cuda": "L4"}, num_cards=1)
def test_camera_replay_after_bicubic_filter_eviction():
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.stage0 import MiniCPMO55Stage0DuplexRuntime
    from vllm_omni.model_executor.models.minicpmo_5_5.duplex.vision import _bicubic_axis

    worker = object.__new__(MiniCPMO55Stage0DuplexRuntime)
    worker.device = torch.device("cuda")
    worker._camera_graphs = UnitGraphs("camera test", 1)
    grid = (4, 6)

    def upload(pixels):
        frame = {"pixel_values": [[pixels]], "camera_grid": grid, "tgt_sizes": [torch.tensor([grid])]}
        return worker._upload_camera_frame(frame)["pixel_values"][0][0]

    original = torch.arange(80 * 112 * 3).byte().reshape(80, 112, 3)
    for _ in range(3):
        upload(original)
    (replay,) = worker._camera_graphs._graphs.values()
    assert len(replay.inputs) == 5
    for size in range(120, 160):
        _bicubic_axis(size, 84, replay.inputs[0].device)
    changed = original.flip(0)
    actual = upload(changed)
    worker._camera_graphs = None
    expected = upload(changed)
    assert torch.equal(actual, expected)
