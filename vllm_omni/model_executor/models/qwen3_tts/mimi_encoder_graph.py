# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

from __future__ import annotations

import time
from collections.abc import Sequence
from dataclasses import dataclass
from types import MethodType

import torch
import torch.nn as nn
from transformers.models.mimi.modeling_mimi import MimiConv1d
from vllm.logger import init_logger

logger = init_logger(__name__)

DEFAULT_MIMI_BATCH_BUCKETS: tuple[int, ...] = (1, 2, 4)
DEFAULT_MIMI_FRAME_BUCKETS: tuple[int, ...] = (64, 96, 128)


@dataclass
class CapturedMimiBucket:
    graph: torch.cuda.CUDAGraph
    static_in: torch.Tensor
    static_len: torch.Tensor
    static_out: torch.Tensor


def collect_causal_strided_convs(encoder: nn.Module) -> tuple[list[tuple[MimiConv1d, int]], int]:
    """Return ``(strided_convs, total_stride)`` in execution order if all are causal constant/replicate-pad."""
    if not hasattr(encoder, "encoder_stages"):
        return [], 1
    seanet, _transformer, downsample = encoder.encoder_stages()
    strided: list[tuple[MimiConv1d, int]] = []
    cum_stride = 1
    for module in seanet.modules():
        if isinstance(module, MimiConv1d):
            if not module.causal or module.pad_mode not in ("constant", "replicate"):
                return [], 0
            st = int(module.conv.stride[0])
            if st > 1:
                strided.append((module, cum_stride))
                cum_stride *= st
    if isinstance(downsample, MimiConv1d):
        if not downsample.causal or downsample.pad_mode not in ("constant", "replicate"):
            return [], 0
        st = int(downsample.conv.stride[0])
        if st > 1:
            strided.append((downsample, cum_stride))
            cum_stride *= st
    return strided, cum_stride


class MimiEncoderGraphRunner:
    """Captures bucketed ``(B, F * downsample_rate)`` CUDA Graphs for Mimi ``encode()``.

    Preserves causal strided-convolution boundary semantics by zero-masking tail
    positions ``>= ceil(sample_len / cum_stride)`` before each strided conv via
    a static device length tensor (no host sync, CUDA-Graph-safe).
    """

    def __init__(
        self,
        encoder: nn.Module,
        *,
        device: torch.device,
        dtype: torch.dtype,
        downsample_rate: int,
        num_quantizers: int,
        batch_buckets: Sequence[int] = DEFAULT_MIMI_BATCH_BUCKETS,
        frame_buckets: Sequence[int] = DEFAULT_MIMI_FRAME_BUCKETS,
    ) -> None:
        self.encoder = encoder
        self.params = tuple(encoder.parameters())
        self.device = self.params[0].device if self.params else device
        self.dtype = dtype
        self.downsample_rate = int(downsample_rate)
        self.num_quantizers = int(num_quantizers)
        self.batch_buckets = tuple(sorted({int(b) for b in batch_buckets if int(b) > 0}))
        self.frame_buckets = tuple(sorted({int(f) for f in frame_buckets if int(f) > 0}))
        self.active_len_holder: list[torch.Tensor | None] = [None]
        self.strided_convs, self.total_stride = collect_causal_strided_convs(encoder)
        self.orig_forwards: list[tuple[MimiConv1d, object]] = []
        self.param_ptrs: tuple[int, ...] = ()
        self.captured: dict[tuple[int, int], CapturedMimiBucket] = {}

    def install_mask_hooks(self) -> None:
        if self.orig_forwards:
            return
        holder = self.active_len_holder
        for conv_mod, pre_stride in self.strided_convs:
            orig_fwd = conv_mod.forward
            self.orig_forwards.append((conv_mod, orig_fwd))

            def make_wrapped(orig, div: int):
                def wrapped(mod, hidden_states: torch.Tensor, padding_cache=None):
                    s_len = holder[0]
                    if s_len is not None and padding_cache is None and mod.causal:
                        t_len = hidden_states.shape[-1]
                        valid_t = (s_len + (div - 1)) // div
                        pos = torch.arange(t_len, device=hidden_states.device, dtype=torch.long)
                        mask = (pos < valid_t).view(1, 1, t_len)
                        if mod.pad_mode == "constant":
                            hidden_states = torch.where(mask, hidden_states, hidden_states.new_zeros(()))
                        elif mod.pad_mode == "replicate":
                            last_idx = (valid_t - 1).clamp(min=0, max=t_len - 1).view(1, 1, 1)
                            last_val = hidden_states.gather(
                                2, last_idx.expand(hidden_states.shape[0], hidden_states.shape[1], 1)
                            )
                            hidden_states = torch.where(mask, hidden_states, last_val)
                    return orig(hidden_states, padding_cache=padding_cache)

                return wrapped

            conv_mod.forward = MethodType(make_wrapped(orig_fwd, pre_stride), conv_mod)

    def uninstall_mask_hooks(self) -> None:
        for conv_mod, orig_fwd in self.orig_forwards:
            conv_mod.forward = orig_fwd
        self.orig_forwards.clear()
        self.active_len_holder[0] = None

    def close(self) -> None:
        self.captured.clear()
        self.param_ptrs = ()
        self.uninstall_mask_hooks()

    def params_intact(self) -> bool:
        current = tuple(self.encoder.parameters())
        return len(current) == len(self.param_ptrs) and all(
            old is new and new.data_ptr() == ptr
            for old, new, ptr in zip(self.params, current, self.param_ptrs, strict=True)
        )

    def capture(self) -> None:
        if (
            not self.batch_buckets
            or not self.frame_buckets
            or self.device.type != "cuda"
            or getattr(torch.version, "hip", None) is not None
            or not self.strided_convs
            or self.total_stride != self.downsample_rate
        ):
            return
        t0 = time.perf_counter()
        captured: dict[tuple[int, int], CapturedMimiBucket] = {}
        try:
            self.install_mask_hooks()
            pool = torch.cuda.graph_pool_handle()
            with torch.inference_mode():
                for b in self.batch_buckets:
                    for f in self.frame_buckets:
                        width = f * self.downsample_rate
                        static_in = torch.zeros((b, 1, width), device=self.device, dtype=self.dtype)
                        static_len = torch.tensor(width, device=self.device, dtype=torch.long)
                        self.active_len_holder[0] = static_len
                        for _ in range(2):
                            _ = self.encoder.encode(
                                input_values=static_in,
                                num_quantizers=self.num_quantizers,
                                return_dict=True,
                            )
                        torch.accelerator.synchronize(self.device)
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph, pool=pool):
                            out = self.encoder.encode(
                                input_values=static_in,
                                num_quantizers=self.num_quantizers,
                                return_dict=True,
                            )
                            static_out = out.audio_codes[:, : self.num_quantizers]
                        captured[(b, f)] = CapturedMimiBucket(
                            graph=graph,
                            static_in=static_in,
                            static_len=static_len,
                            static_out=static_out,
                        )
            torch.accelerator.synchronize(self.device)
            self.param_ptrs = tuple(p.data_ptr() for p in self.params)
            self.captured = captured
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            logger.info(
                "Captured Mimi reference encoder CUDA graphs: count=%d batches=%s frames=%s dtype=%s elapsed_ms=%.1f",
                len(captured),
                self.batch_buckets,
                self.frame_buckets,
                self.dtype,
                elapsed_ms,
            )
        except Exception:
            self.close()
            raise
        finally:
            self.uninstall_mask_hooks()

    def maybe_encode(self, input_values: torch.Tensor, num_quantizers: int) -> torch.Tensor | None:
        """Encode ``[B, 1, L]`` via captured CUDA Graph, or return ``None`` for eager fallback."""
        if (
            not self.captured
            or self.encoder.training
            or torch.is_grad_enabled()
            or (self.device.type == "cuda" and torch.cuda.is_current_stream_capturing())
            or input_values.ndim != 3
            or input_values.shape[1] != 1
            or input_values.device != self.device
            or input_values.dtype != self.dtype
            or int(num_quantizers) != self.num_quantizers
            or not self.params_intact()
        ):
            return None

        bsz = int(input_values.shape[0])
        sample_len = int(input_values.shape[2])
        if bsz <= 0 or sample_len <= 0:
            return None
        valid_frames = (sample_len + self.downsample_rate - 1) // self.downsample_rate
        target_b = next((b for b in self.batch_buckets if b >= bsz), None)
        target_f = next((f for f in self.frame_buckets if f >= valid_frames), None)
        if target_b is None or target_f is None:
            return None

        bucket = self.captured[(target_b, target_f)]
        bucket.static_in.zero_()
        bucket.static_in[:bsz, :, :sample_len].copy_(input_values)
        bucket.static_len.fill_(sample_len)
        bucket.graph.replay()
        return bucket.static_out[:bsz, : self.num_quantizers, :valid_frames].clone()
