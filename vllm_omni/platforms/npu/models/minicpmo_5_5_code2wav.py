# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend replay of MiniCPM-o 5.5 streaming Flow with per-turn history."""

from copy import copy

import torch
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.token2wav import _timestep_frequencies, _undecorate_dynamo
from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner


def enable_causal_flow_graphs(decoder, max_graphs: int) -> NPUExactGraphRunner:
    """Capture steady-state chunks. The native decoder still owns setup, trimming and final flush."""
    runner = NPUExactGraphRunner(
        max_graphs=max_graphs,
        component_name="MiniCPM-o 5.5 causal Flow",
        disable_config_hint="set code2wav_enable_npu_graph=false",
        use_shared_pool=False,
    )
    flow = decoder.flow
    fp16 = decoder.float16
    embedder = flow.decoder.estimator.t_embedder
    dim = embedder.frequency_embedding_size
    if max_graphs <= 0 or not runner.is_supported() or dim % 2:
        return runner

    _undecorate_dynamo(flow.encoder, "forward_chunk")
    with set_default_torch_dtype(torch.float32):
        freqs = _timestep_frequencies(dim).to(decoder.device)

    def timestep_embedding(t, dim):
        phase = t[:, None] * freqs.to(t)[None]
        return torch.cat((phase.cos(), phase.sin()), -1)

    def inference_chunk(token, spk, cache, last_chunk=False, n_timesteps=10):
        names = tuple(cache)
        inputs = (token, spk, *cache.values())
        if last_chunk or not all(isinstance(x, torch.Tensor) and x.device.type == "npu" for x in inputs):
            return flow.inference_chunk(token, spk, cache, last_chunk, n_timesteps)

        def forward(ids, speaker, *history):
            with torch.autocast("npu", dtype=torch.float16, enabled=fp16, cache_enabled=False):
                mel, updated = flow.inference_chunk(
                    token=ids,
                    spk=speaker,
                    cache=dict(zip(names, history, strict=True)),
                    last_chunk=False,
                    n_timesteps=n_timesteps,
                )
            return mel, *(updated[name] for name in names)

        mel, *history = runner.run("flow", inputs, (names, n_timesteps), forward)
        return mel, dict(zip(names, history, strict=True))

    embedder.timestep_embedding = timestep_embedding
    decoder.flow = copy(flow)
    decoder.flow.inference_chunk = inference_chunk
    return runner
