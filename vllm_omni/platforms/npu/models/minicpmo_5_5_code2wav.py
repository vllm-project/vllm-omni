# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend replay of MiniCPM-o 5.5 streaming Flow with per-turn history."""

import torch
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_omni.model_executor.models.minicpmo_5_5.causal_graphs import _Flow, _prepare_hift
from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner


class _NPUFlow(_Flow):
    def __init__(self, decoder, runner: NPUExactGraphRunner, *, replay_tails: bool):
        self.flow = decoder.flow
        self.runner = runner
        self.fp16 = decoder.float16
        self.replay_tails = replay_tails

    def _can_replay(self, inputs, last_chunk):
        return (not last_chunk or self.replay_tails) and all(
            isinstance(x, torch.Tensor) and x.device.type == "npu" for x in inputs
        )

    def _run(self, key, forward, inputs):
        def compute(*args):
            with torch.autocast("npu", dtype=torch.float16, enabled=self.fp16, cache_enabled=False):
                return forward(*args)

        return self.runner.run("flow", inputs, key, compute)


def enable_causal_flow_graphs(decoder, max_graphs: int, *, replay_tails: bool = False) -> NPUExactGraphRunner:
    """Wrap Flow only. The native decoder still owns setup, trimming and vocoder flush."""
    runner = NPUExactGraphRunner(
        max_graphs=max_graphs,
        component_name="MiniCPM-o 5.5 causal Flow",
        disable_config_hint="set code2wav_enable_npu_graph=false",
        use_shared_pool=False,
        # All tail lengths read the same shape of full history, hundreds of
        # MB per graph. This decoder processes one chunk at a time.
        share_input_buffers=replay_tails,
    )
    if max_graphs <= 0 or not runner.is_supported():
        return runner
    if decoder.flow.decoder.estimator.t_embedder.frequency_embedding_size % 2:
        return runner

    with set_default_torch_dtype(torch.float32):
        decoder.bounded_vocoder.model = _prepare_hift(decoder.hift, hift_fp16=False)
        _NPUFlow(decoder, runner, replay_tails=replay_tails).install(decoder)
    return runner
