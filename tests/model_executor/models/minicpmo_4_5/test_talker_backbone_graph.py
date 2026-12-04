# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
from types import SimpleNamespace

import pytest
import torch

from vllm_omni.model_executor.models.minicpmo_4_5.duplex import talker_backbone
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_tts import MiniCPMO45OmniTTSForConditionalGeneration

from .test_talker_kstep_feedback import _cuda_prepare_stub

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    "native,drain,eligible,fallback",
    [(True, True, True, True), (True, False, True, False), (False, True, True, False), (True, True, False, False)],
)
def test_decoder_graph_only_arms_on_declined_native_blocks(native, drain, eligible, fallback):
    model, states, _ = _cuda_prepare_stub()
    owner = model._native_backbone_graphs = talker_backbone.NativeTalkerGraphs()
    model.config = SimpleNamespace(duplex_talker_nonterminal_graph=True)
    states["a"].update(min_tokens=8, max_tokens=9, turn_end_drain=drain)
    # The preparation decision uses device allocation only for the sampling workspace.
    hidden = SimpleNamespace(is_cuda=True, device=torch.device("cpu"), dtype=torch.float32)
    workspace = MiniCPMO45OmniTTSForConditionalGeneration.prepare_cuda_kstep(
        model,
        hidden,
        2,
        model_intermediate_buffer=[{"request_id": "a", "native_duplex": native, "duplex": {"epoch": 0, "turn_id": 1}}],
        request_sample_eligible=[eligible],
        request_token_spans=[(0, 1)],
    )
    assert (workspace is not None) is (native and not drain and eligible)
    assert (owner.pending is hidden) is fallback


def test_decoder_graph_replay_keeps_previous_frame_hidden_and_checks_bound_view(monkeypatch):
    owner = talker_backbone.NativeTalkerGraphs()
    inputs, positions, output = torch.ones(1, 3), torch.zeros(1), torch.zeros(1, 3)
    context = SimpleNamespace(attn_metadata={})
    graph = SimpleNamespace(replay=lambda: output.add_(1))
    owner.current = SimpleNamespace(
        embeddings=inputs, failed=False, positions=positions, metadata=context.attn_metadata, graph=graph, output=output
    )
    monkeypatch.setattr(talker_backbone, "get_forward_context", lambda: context)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    first = owner.forward(None, positions, inputs)
    second = owner.forward(None, positions, inputs)
    assert first.tolist() == [[1, 1, 1]] and second.tolist() == [[2, 2, 2]]
    assert owner.forward(None, positions.clone(), inputs) is None
    context.attn_metadata = {}
    assert owner.forward(None, positions, inputs) is None
