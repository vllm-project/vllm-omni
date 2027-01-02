# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend replay of MiniCPM-o 5.5 streaming Flow and causal HiFT with per-turn history."""

import torch
from vllm.logger import init_logger
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_omni.model_executor.models.minicpmo_5_5.causal_graphs import _Flow, _istft, _prepare_hift
from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner

logger = init_logger(__name__)


class _NPUFlow(_Flow):
    def __init__(self, decoder, runner: NPUExactGraphRunner):
        self.flow = decoder.flow
        self.runner = runner
        self.fp16 = decoder.float16

    def _can_replay(self, inputs, last_chunk):
        return not last_chunk and all(isinstance(x, torch.Tensor) and x.device.type == "npu" for x in inputs)

    def _run(self, key, forward, inputs):
        def compute(*args):
            with torch.autocast("npu", dtype=torch.float16, enabled=self.fp16, cache_enabled=False):
                return forward(*args)

        return self.runner.run("flow", inputs, key, compute)


def _install_npu_hift_graphs(decoder, *, max_graphs: int, hift_fp16: bool) -> NPUExactGraphRunner | None:
    """Capture causal HiFT decode chunks on NPU and widen the streaming block to 50 mel frames."""
    hift = decoder.hift
    if max_graphs <= 0:
        fp16_note = "ignoring tts_hift_fp16=True and " if hift_fp16 else ""
        logger.warning_once(
            "Skipping MiniCPM-o 5.5 causal HiFT NPU graphs (max_graphs=%d); %skeeping eager HiFT in FP32.",
            max_graphs,
            fp16_note,
        )
        decoder.bounded_vocoder.model = _prepare_hift(hift, hift_fp16=False)
        return None
    istft_params = getattr(hift, "istft_params", None)
    if not (isinstance(istft_params, dict) and callable(getattr(hift, "decode", None))):
        logger.warning_once(
            "Skipping MiniCPM-o 5.5 causal HiFT NPU graphs (missing istft_params or decode); "
            "keeping eager HiFT in FP32."
        )
        decoder.bounded_vocoder.model = _prepare_hift(hift, hift_fp16=False)
        return None

    hop = istft_params["hop_len"]
    if (istft_params["n_fft"], hop) != (16, 4):
        raise ValueError("Expected MiniCPM-o 5.5 causal HiFT's 16-point transform and 4-sample hop")

    model = _prepare_hift(hift, hift_fp16=hift_fp16)
    model._istft = lambda magnitude, phase: _istft(magnitude.float(), phase.float(), model.stft_window, hop)
    decode = model.decode
    hift_runner = NPUExactGraphRunner(
        max_graphs=max_graphs,
        component_name="MiniCPM-o 5.5 causal HiFT",
        disable_config_hint="set code2wav_enable_npu_graph=false",
        use_shared_pool=False,
    )

    def decode_chunk(x, s, finalize=True):
        if not (
            isinstance(x, torch.Tensor)
            and x.device.type == "npu"
            and isinstance(s, torch.Tensor)
            and s.device.type == "npu"
        ):
            return decode(x, s, finalize=finalize)

        def synthesize(mel, source):
            with (
                torch.device(mel.device),
                torch.autocast("npu", dtype=torch.float16, enabled=hift_fp16, cache_enabled=False),
            ):
                return (decode(mel, source, finalize=finalize),)

        return hift_runner.run("hift", (x, s), finalize, synthesize)[0]

    model.decode = decode_chunk
    decoder.bounded_vocoder.model = model
    decoder.bounded_vocoder.block_frames = 50
    return hift_runner


def enable_causal_flow_graphs(
    decoder,
    max_graphs: int,
    *,
    hift_fp16: bool = False,
    hift_max_graphs: int | None = None,
) -> NPUExactGraphRunner:
    """Capture steady-state Flow and HiFT chunks. The native decoder still owns setup, trimming and final flush."""
    runner = NPUExactGraphRunner(
        max_graphs=max_graphs,
        component_name="MiniCPM-o 5.5 causal Flow",
        disable_config_hint="set code2wav_enable_npu_graph=false",
        use_shared_pool=False,
    )
    if max_graphs <= 0 or not runner.is_supported():
        return runner
    if decoder.flow.decoder.estimator.t_embedder.frequency_embedding_size % 2:
        return runner

    resolved_hift_max_graphs = max_graphs if hift_max_graphs is None else hift_max_graphs
    with set_default_torch_dtype(torch.float32):
        _install_npu_hift_graphs(
            decoder,
            max_graphs=resolved_hift_max_graphs,
            hift_fp16=hift_fp16,
        )
        _NPUFlow(decoder, runner).install(decoder)
    return runner
