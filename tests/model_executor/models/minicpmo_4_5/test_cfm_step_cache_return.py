# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Step graphs return private cache outputs instead of filling caller buffers."""

from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import BatchedToken2Wav

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize("batch", [1, 3], ids=["batch1", "batch3"])
@pytest.mark.parametrize("private_outputs", [True, False], ids=["graph", "eager"])
def test_estimator_step_keeps_returned_cnn_cache(batch, private_outputs):
    backend = BatchedToken2Wav.__new__(BatchedToken2Wav)
    torch.nn.Module.__init__(backend)
    backend._trt_stepper = None
    cfg_rows, depth, frames = 2 * batch, 2, 3
    cnn_shape = (depth, cfg_rows, 4, 2)
    att_shape = (depth, 2, cfg_rows, 1, frames, 2)
    provided = []

    def buffers(estimator, x, old_att):
        cnn = torch.full(cnn_shape, float("nan"))
        att = torch.full(att_shape, float("nan"))
        provided.append(cnn)
        return cnn, att

    class StepWrapper:
        calls = 0

        def replay(self, x, time_emb, cnn, att, cnn_out, att_out, mask):
            self.calls += 1
            value = 11.0 * self.calls
            actual_cnn = torch.full_like(cnn_out, value)
            actual_att = torch.full_like(att_out, value + 1)
            if not private_outputs:
                cnn_out.copy_(actual_cnn)
                att_out.copy_(actual_att)
                actual_cnn, actual_att = cnn_out, att_out
            estimate = x.new_full((cfg_rows, 2, frames), value + 2)
            return estimate, actual_cnn, actual_att

    backend._estimator_buffers = buffers
    backend._cfm_graph_wrapper = StepWrapper()
    estimator = SimpleNamespace(blocks=[None] * depth)
    returned = []
    for step in range(2):
        _, cnn, att = backend._estimator_step(
            estimator,
            x=torch.zeros(cfg_rows, 2, frames),
            mu=torch.zeros(cfg_rows, 2, frames),
            time=torch.zeros(cfg_rows),
            speakers=torch.zeros(cfg_rows, 2),
            cond=torch.zeros(cfg_rows, 2, frames),
            cnn_cache=torch.zeros(cnn_shape),
            att_cache=torch.zeros(depth, 2, cfg_rows, 1, 0, 2),
            time_embedding=torch.zeros(cfg_rows, 1, 4),
        )
        torch.testing.assert_close(cnn, torch.full(cnn_shape, 11.0 * (step + 1)), rtol=0, atol=0)
        torch.testing.assert_close(att, torch.full(att_shape, 11.0 * (step + 1) + 1), rtol=0, atol=0)
        returned.append(cnn)
    torch.testing.assert_close(returned[0], torch.full(cnn_shape, 11.0), rtol=0, atol=0)
    if private_outputs:
        assert all(torch.isnan(buffer).all() for buffer in provided)
