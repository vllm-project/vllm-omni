# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Graph state, stream ownership and output lifetime without model weights."""

import pytest
import torch
from vllm.config import VllmConfig, set_current_vllm_config

from tests.helpers.mark import hardware_marks
from vllm_omni.diffusion.models.matrix_game4.graph import MatrixGraph

pytestmark = [pytest.mark.core_model, pytest.mark.diffusion, *hardware_marks(res={"cuda": "L4"}, num_cards=1)]


@pytest.fixture(params=["default", "side"])
def caller_stream(request):
    api = torch.get_device_module()
    stream = api.default_stream() if request.param == "default" else torch.Stream()
    with api.stream(stream):
        yield torch.accelerator.current_stream()


@torch.inference_mode()
@pytest.mark.parametrize("num_tokens", [405, 920])
def test_graph_preserves_caller_stream_state_and_owned_outputs(num_tokens, caller_stream):
    with set_current_vllm_config(VllmConfig()):
        caller = torch.accelerator.current_stream()
        state = torch.zeros(16, device="cuda")

        def advance(value):
            output = state + value
            state.copy_(output)
            return output

        graph = MatrixGraph(advance, (state,), num_tokens=num_tokens)
        assert torch.accelerator.current_stream() == caller
        assert graph.stream != caller
        assert graph.stream != torch.get_device_module().default_stream()
        outputs = []
        for value in (1, 2, 3):
            outputs.append(graph(torch.full_like(state, value)))
            assert torch.accelerator.current_stream() == caller
        assert [output.cpu().tolist() for output in outputs] == [[1.0] * 16, [3.0] * 16, [6.0] * 16]
        assert len(graph.wrapper.concrete_cudagraph_entries) == 1
        graph.close()
        assert not graph.wrapper.concrete_cudagraph_entries


@torch.inference_mode()
def test_decoder_graph_continuation(caller_stream):
    from vllm_omni.diffusion.models.matrix_game4.codec import MatrixCodec
    from vllm_omni.diffusion.models.wan2_2.taew2_2 import TAEW2DecodeState

    class Decoder:
        def new_decode_state(self, session_id):
            return TAEW2DecodeState(session_id, memory=[None])

        def decode_chunk(self, value, state):
            assert state.started
            state.memory[0] = value + state.memory[0]
            return state.memory[0]

    with set_current_vllm_config(VllmConfig()):
        codec = MatrixCodec.__new__(MatrixCodec)
        torch.nn.Module.__init__(codec)
        codec.use_graph = True
        codec.graphs = {}
        codec.decoder = Decoder()
        value = torch.ones(1, 1, 1, 1, 1, device="cuda")
        codec.decoder_state = TAEW2DecodeState("matrix", memory=[value.clone()], frames_decoded=1, chunks_decoded=1)
        outputs = [codec.decode_stream(value) for _ in range(3)]
        assert [v.item() for v in outputs] == [2.0, 3.0, 4.0]
        assert codec.decoder_state.frames_decoded == codec.decoder_state.chunks_decoded == 4
        assert torch.accelerator.current_stream() == caller_stream
        codec.graphs["decode"].close()


@torch.inference_mode()
def test_compiled_rms_rope():
    from vllm_omni.diffusion.models.matrix_game4.pointwise import compiled_ops, rms_rope

    x = torch.randn(1, 6, 3072, device="cuda", dtype=torch.bfloat16)
    weight = torch.ones_like(x[0, 0])
    angles = torch.randn(1, 6, 1, 64, device="cuda", dtype=torch.float64)
    rotation = torch.polar(torch.ones_like(angles), angles)
    torch.testing.assert_close(
        compiled_ops().rms_rope(x, weight, rotation), rms_rope(x, weight, rotation), atol=0.03125, rtol=0.016
    )
