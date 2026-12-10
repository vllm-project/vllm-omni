# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Calibration stream ownership; no peer exchange or attention is executed."""

import pytest
import torch

from tests.helpers.mark import hardware_test
from vllm_omni.diffusion.attention.parallel import ulysses_ce_overlap as ce
from vllm_omni.diffusion.attention.parallel.head_overlap import fa3_warmup
from vllm_omni.platforms import current_omni_platform

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion]


@hardware_test(res={"cuda": "H100"}, num_cards=1)
@pytest.mark.skipif(not current_omni_platform.is_cuda(), reason="Requires CUDA streams")
@pytest.mark.parametrize("world", (2, 4))
def test_calibration_capture_does_not_alias_copy_streams(monkeypatch, world):
    control = object()
    monkeypatch.setattr(ce.dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(ce.dist, "barrier", lambda group: None)

    def gather(peers, local, group):
        peers[:] = [local]

    monkeypatch.setattr(ce.dist, "all_gather_object", gather)
    device = torch.device("cuda", 0)
    output = torch.zeros(1, device=device)
    fa3_warmup._measure(lambda: output.add_(1), control)
    plans = []
    for measurements in (3, 3, 3, 3, 1, 1):
        with monkeypatch.context() as dimensions:
            dimensions.setattr(ce.dist, "get_world_size", lambda group: world)
            dimensions.setattr(ce.dist, "get_rank", lambda group: 0)
            plan = ce.CEOverlapUlysses(object(), device=device)
        plans.append(plan)
        handles = {stream.cuda_stream for stream in (*plan.t_in.values(), *plan.t_out.values())}

        def callback():
            assert torch.cuda.current_stream(device).cuda_stream not in handles
            output.add_(1)

        for _ in range(measurements):
            assert fa3_warmup._measure(callback, control) > 0
