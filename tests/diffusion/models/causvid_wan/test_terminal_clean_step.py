# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Check the CausVid final clean step at streaming session boundaries."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from tests.diffusion.models.causvid_wan.test_async_chunk_decode import _FakeDecoder, _FakeVae
from tests.diffusion.models.causvid_wan.test_causvid_wan_layers import _bare_pipeline, _GroupTransformer
from vllm_omni.diffusion.data import DiffusionOutput
from vllm_omni.diffusion.request import OmniDiffusionRequest
from vllm_omni.diffusion.request_streaming import (
    bind_emit_chunk,
    request_chunk_emitter,
    request_chunk_transport,
    reset_emit_chunk,
)
from vllm_omni.experimental.ar_diffusion.kv_cache.noisy import ARDiffusionNoisyKVSpec, NoisyKVCache, NoisyKVState
from vllm_omni.experimental.ar_diffusion.request_binding import kv_request_binding
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

pytestmark = [pytest.mark.core_model, pytest.mark.cpu]


@pytest.mark.parametrize(
    ("lifecycle", "streaming", "emitter", "skip_last"),
    [
        ({"close_session": True}, True, True, True),
        ({"close_session": False}, True, True, False),
        ({}, True, True, False),
        ({"close_session": True, "chunk_base": 2}, True, True, False),
        ({"close_session": True}, False, True, False),
        ({"close_session": True}, True, False, False),
    ],
    ids=["closing", "open", "default", "continuation", "no-stream", "no-emitter"],
)
def test_self_forcing_final_clean_step(lifecycle, streaming, emitter, skip_last):
    pipeline = _bare_pipeline()
    pipeline.od_config = SimpleNamespace(streaming_output=streaming)
    req = OmniDiffusionRequest(
        prompt="x",
        request_id="terminal-clean",
        sampling_params=OmniDiffusionSamplingParams(
            extra_args={"session_id": "s", "num_chunks": 2, "num_denoise_steps": 3, **lifecycle}
        ),
    )
    binding = kv_request_binding(req)
    token = bind_emit_chunk((lambda output: None) if emitter else None)
    try:
        plan, _, steps = pipeline._plan_for(req, chunk_base=binding.chunk_base, same_step_session=binding.persist)
    finally:
        reset_emit_chunk(token)

    first = binding.chunk_base
    expected = [(first, step, 0) for step in range(steps + 1)]
    expected.extend((first + 1, step, 0) for step in range(steps if skip_last else steps + 1))
    assert [plan.task(slot, 0) for slot in range(plan.num_slots)] == expected


def test_single_closing_chunk_streams_before_completion(monkeypatch):
    pipeline = _bare_pipeline()
    pipeline.od_config = SimpleNamespace(streaming_output=True)
    pipeline.vae = _FakeVae()
    pipeline._streaming_decoder = _FakeDecoder()
    transformer = _GroupTransformer(is_layer_group_first=True, is_layer_group_last=True)
    monkeypatch.setattr(transformer, "parameters", pipeline.vae.parameters, raising=False)
    block = Mock(wraps=transformer.block)
    monkeypatch.setattr(transformer, "block", block)
    pipeline.transformer = transformer
    monkeypatch.setattr(pipeline, "_encode_prompt", lambda *_: torch.zeros(1, 1, 8))
    cache = NoisyKVCache(
        ARDiffusionNoisyKVSpec(1, 1, 1, 3, 3, 1),
        dtype=torch.float32,
        device=torch.device("cpu"),
        layer_groups=1,
        max_batch_size=1,
    )
    req = OmniDiffusionRequest(
        prompt="x",
        request_id="single-closing-chunk",
        sampling_params=OmniDiffusionSamplingParams(
            extra_args={
                "session_id": "s",
                "close_session": True,
                "num_chunks": 1,
                "num_denoise_steps": 1,
                "latent_shape": (1, 4, 1, 2, 2),
            }
        ),
    )
    events: list[DiffusionOutput] = []
    with (
        request_chunk_transport(lambda _: events.append),
        request_chunk_emitter([req], enabled=True),
        pipeline.bind_ar_diffusion_noisy_kv(NoisyKVState(cache)),
    ):
        events.extend(pipeline.forward(req))

    assert [call.kwargs["steps"] for call in block.call_args_list] == [[0]]
    assert [(event.finished, event.chunk_index, event.total_chunks) for event in events] == [
        (False, 0, 1),
        (True, 0, 1),
    ]
    assert events[0].output.shape == (1, 3, 1, 2, 2)
    assert events[1].output is None
