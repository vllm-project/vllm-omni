# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Local resource admission is completed before peer rendezvous."""

import pytest
import torch

pytestmark = [pytest.mark.core_model, pytest.mark.cpu, pytest.mark.diffusion]


@pytest.mark.parametrize("failure,recoverable", [(MemoryError("allocation"), True), (ValueError("bad layout"), False)])
def test_prepare_local_votes_before_rendezvous(monkeypatch, failure, recoverable):
    from vllm_omni.diffusion.attention.parallel import ulysses_ce_overlap as ce

    def prepare():
        raise failure

    def gather(peers, local, group):
        peers[:] = [None, local]

    monkeypatch.setattr(ce.dist, "get_world_size", lambda group: 2)
    monkeypatch.setattr(ce.dist, "all_gather_object", gather)
    with pytest.raises(RuntimeError, match=str(failure)) as caught:
        ce.prepare_local(prepare, object())
    assert isinstance(caught.value, ce.PreparationError) is recoverable


def test_prepare_local_scratch_survives_inference_mode_boundary(monkeypatch):
    from vllm_omni.diffusion.attention.parallel import ulysses_ce_overlap as ce

    monkeypatch.setattr(ce.dist, "get_world_size", lambda group: 1)
    monkeypatch.setattr(ce.dist, "all_gather_object", lambda peers, local, group: None)
    with torch.inference_mode():
        scratch = ce.prepare_local(lambda: torch.zeros(4), object())
        assert torch.is_inference_mode_enabled()
    assert not scratch.is_inference()
    scratch.copy_(torch.ones_like(scratch))
    torch.testing.assert_close(scratch, torch.ones(4))
