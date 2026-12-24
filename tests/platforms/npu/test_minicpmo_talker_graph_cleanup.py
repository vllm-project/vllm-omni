# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Real NPUGraph lifecycle regression; the backbone is a small linear probe.

This verifies host cleanup across replay, not Llama attention/KV correctness.
"""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

pytest.importorskip("torch_npu")

from tests.helpers.mark import hardware_marks
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni import MiniCPMO45OmniForConditionalGeneration
from vllm_omni.model_executor.models.minicpmo_4_5.minicpmo_4_5_omni_tts import MiniCPMO45OmniTTSForConditionalGeneration
from vllm_omni.platforms.npu.models.minicpmo_runner import MiniCPMONPUARModelRunner

pytestmark = [pytest.mark.core_model, pytest.mark.omni, *hardware_marks(res={"npu": "A3"}, num_cards=1)]


class _Backbone(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(8, 8, bias=False)
        self.calls = 0

    def forward(self, *, inputs_embeds, **kwargs):
        self.calls += 1
        return self.projection(inputs_embeds)


@pytest.mark.parametrize("rows", [1, 4, 16])
@torch.inference_mode()
def test_cleanup_runs_when_device_graph_skips_talker_forward(rows):
    talker = MiniCPMO45OmniTTSForConditionalGeneration.__new__(MiniCPMO45OmniTTSForConditionalGeneration)
    nn.Module.__init__(talker)
    talker.tts_model = _Backbone().to("npu")
    talker._deferred_cleanup_ids = set()
    talker._request_audio_states = {"live": {"step": 1}}
    talker._request_condition_states = {"live": {"condition_seq": 1}}
    talker._request_codec_history = {"live": [2]}
    talker._request_host_codec_states = {"live": {"history": [2]}}
    model = MiniCPMO45OmniForConditionalGeneration.__new__(MiniCPMO45OmniForConditionalGeneration)
    nn.Module.__init__(model)
    model.model_stage = "tts"
    model.talker = talker
    model.model = talker
    talker._request_codec_device_inputs = {}
    inputs = torch.randn(rows, 8, device="npu")
    for _ in range(3):
        talker(inputs_embeds=inputs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        output = talker(inputs_embeds=inputs)
    calls = talker.tts_model.calls

    def replay(_desc):
        graph.replay()
        return output

    runner = SimpleNamespace(
        model=model,
        _kstep_active=lambda: True,
        cudagraph_manager=SimpleNamespace(graphs={}, run_fullgraph=replay),
        use_aux_hidden_state_outputs=False,
        _split_fullgraph_output=lambda value: (value, None),
        _run_kstep_frames=lambda inputs, batch, run_model: run_model(),
    )
    for step in range(3):
        done = f"done-{step}"
        talker._request_audio_states[done] = {}
        talker._request_condition_states[done] = {}
        talker._request_codec_device_inputs[done] = inputs
        talker._request_codec_history[done] = [3]
        talker._request_host_codec_states[done] = {"history": [3]}
        model.on_requests_finished([done])
        assert not talker._deferred_cleanup_ids
        assert talker._request_audio_states == {"live": {"step": 1}}
        assert talker._request_condition_states == {"live": {"condition_seq": 1}}
        assert talker._request_codec_history == {"live": [2]}
        assert talker._request_host_codec_states == {"live": {"history": [2]}}
        inputs.normal_()
        expected = talker.tts_model.projection(inputs)
        MiniCPMONPUARModelRunner._full_graph_step_output(runner, rows, model_inputs={}, input_batch=None)
        torch.npu.synchronize()
        torch.testing.assert_close(output, expected)
        assert talker.tts_model.calls == calls
        assert not talker._request_codec_device_inputs
        assert not talker._deferred_cleanup_ids
