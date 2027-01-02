# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Ascend NPUGraph replay of MiniCPM-o 5.5 causal Flow and causal HiFT."""

from types import MethodType

import torch
import torch.nn.functional as F
from vllm.utils.torch_utils import set_default_torch_dtype

from vllm_omni.model_executor.models.minicpmo_4_5.code2wav.dit_fused import supports_fused_body
from vllm_omni.model_executor.models.minicpmo_5_5.causal_graphs import _Flow, _istft, _prepare_hift
from vllm_omni.platforms.npu import is_a5
from vllm_omni.platforms.npu.graph_tools import NPUExactGraphRunner
from vllm_omni.platforms.npu.models.minicpmo_fused import blocks_forward_chunk_causal_npu, prepare_estimator


def _patch_causal_conv_for_npu_graph(model: torch.nn.Module) -> None:
    """Replace CPU-allocated zero padding in CausalConv1d with on-device F.pad.

    Upstream ``CausalConv1d.forward`` constructs ``torch.zeros(...).to(x)`` when
    no streaming cache is passed, which triggers a synchronous H2D copy
    (``aclrtMemcpy`` error 107030) during NPUGraph capture.
    """
    for mod in model.modules():
        if (
            type(mod).__name__ != "CausalConv1d"
            or not isinstance(mod, torch.nn.Conv1d)
            or not isinstance(getattr(mod, "causal_padding", None), int)
            or mod.padding_mode != "zeros"
        ):
            continue
        if getattr(mod, "_npu_graph_pad_patched", False):
            continue

        def _graph_safe_forward(self, x, cache=None):
            if cache is None or cache.size(2) == 0:
                if getattr(self, "causal_type", "left") == "left":
                    padded = F.pad(x, (self.causal_padding, 0))
                else:
                    padded = F.pad(x, (0, self.causal_padding))
                return torch.nn.Conv1d.forward(self, padded)
            return type(self).forward(self, x, cache)

        mod.forward = MethodType(_graph_safe_forward, mod)
        mod._npu_graph_pad_patched = True


class _NPUFlow(_Flow):
    def __init__(self, decoder, runner: NPUExactGraphRunner, *, allow_last_chunk: bool = False):
        self.flow = decoder.flow
        self.runner = runner
        self.fp16 = decoder.float16
        self.allow_last_chunk = allow_last_chunk

    def _can_replay(self, inputs, last_chunk):
        return (self.allow_last_chunk or not last_chunk) and all(
            isinstance(x, torch.Tensor) and x.device.type == "npu" for x in inputs
        )

    def _run(self, key, forward, inputs):
        def compute(*args):
            with torch.autocast("npu", dtype=torch.float16, enabled=self.fp16, cache_enabled=False):
                return forward(*args)

        return self.runner.run("flow", inputs, key, compute)


def enable_causal_flow_graphs(
    decoder,
    max_graphs: int,
    *,
    hift_fp16: bool = False,
) -> NPUExactGraphRunner:
    """Capture causal Flow (and on Ascend A5, final Flow + causal HiFT) NPUGraphs."""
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

    allow_a5 = bool(is_a5(getattr(decoder, "device", None)))
    with set_default_torch_dtype(torch.float32):
        estimator = decoder.flow.decoder.estimator
        if supports_fused_body(estimator):
            prepare_estimator(estimator, pack_convs=True)
            estimator.blocks_forward_chunk = MethodType(blocks_forward_chunk_causal_npu, estimator)
        model = _prepare_hift(decoder.hift, hift_fp16=hift_fp16)
        istft_params = getattr(model, "istft_params", None)
        if (
            allow_a5
            and isinstance(istft_params, dict)
            and (istft_params.get("n_fft"), istft_params.get("hop_len")) == (16, 4)
            and callable(getattr(model, "decode", None))
        ):
            _patch_causal_conv_for_npu_graph(model)
            hop = istft_params["hop_len"]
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
                    and isinstance(s, torch.Tensor)
                    and x.device.type == "npu"
                    and s.device.type == "npu"
                ):
                    if isinstance(x, torch.Tensor) and x.device.type in {"cuda", "npu"}:
                        with torch.autocast(x.device.type, dtype=torch.float16, enabled=hift_fp16, cache_enabled=False):
                            return decode(x, s, finalize=finalize)
                    return decode(x, s, finalize=finalize)

                def synthesize(mel, source):
                    with torch.autocast("npu", dtype=torch.float16, enabled=hift_fp16, cache_enabled=False):
                        return (decode(mel, source, finalize=finalize),)

                return hift_runner.run("hift", (x, s), (finalize,), synthesize)[0]

            model.decode = decode_chunk
            decoder.bounded_vocoder.block_frames = 50
            decoder._npu_hift_runner = hift_runner
        decoder.bounded_vocoder.model = model
        _NPUFlow(decoder, runner, allow_last_chunk=allow_a5).install(decoder)
    return runner
