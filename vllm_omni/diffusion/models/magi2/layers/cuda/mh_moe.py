# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""MAGI-2 local routed experts on NVIDIA GPUs."""

from __future__ import annotations

import os
from functools import cache

import torch

from vllm_omni.platforms import current_omni_platform

from ...parallel import Magi2ParallelGroup
from ..native.mh_moe import Magi2MultiHeadMoE as NativeMagi2MultiHeadMoE
from ..native.mh_moe import Magi2MultiHeadMoEConfig


@cache
def _flashinfer_ops():
    try:
        from flashinfer.fused_moe import multi_head_latent_moe, prepare_multi_head_latent_moe_weights
    except ImportError as exc:
        raise RuntimeError(
            "MAGI-2 CUDA routed MoE requires FlashInfer with multi_head_latent_moe and the CuTe DSL backend. "
            "See recipes/SandAI/MAGI-2-preview/README.md for FlashInfer 0.7.8 (flashinfer-ai/flashinfer#10199)."
        ) from exc
    return prepare_multi_head_latent_moe_weights, multi_head_latent_moe


def require_flashinfer_moe(device_id: int) -> None:
    """Check the CUDA worker before downloading the checkpoint or allocating expert weights."""
    capability = current_omni_platform.get_device_capability(device_id)
    if capability is None or capability.major not in (9, 10, 12):
        sm = "unknown" if capability is None else f"SM{capability.major}{capability.minor}"
        raise RuntimeError(
            f"MAGI-2 CUDA routed MoE requires FlashInfer on SM90, SM100 or SM120/121; got {sm}. "
            "See recipes/SandAI/MAGI-2-preview/README.md for supported GPUs."
        )
    _flashinfer_ops()


class Magi2MultiHeadMoE(NativeMagi2MultiHeadMoE):
    """Keep the loader's checkpoint tensors and run the rank-local FlashInfer operator."""

    def __init__(self, config: Magi2MultiHeadMoEConfig, *, ep_group: Magi2ParallelGroup | None = None):
        super().__init__(config, ep_group=ep_group)
        self._streamed_weights = False
        self._prepared = None
        self._weight_key = None
        self._checkpoint_loaded = False

    def enable_weight_streaming(self) -> None:
        """Layerwise offload may reuse storage for different weights at the same address."""
        self._streamed_weights = True
        self._prepared = self._weight_key = None

    def _apply(self, fn, recurse: bool = True):
        self._prepared = self._weight_key = None
        module = super()._apply(fn, recurse=recurse)
        if self._checkpoint_loaded and self.gate.is_cuda:
            self.prepare_bf16_weights()
        return module

    def _key(self):
        return tuple(
            (id(p), p.data_ptr(), None if p.is_inference() else p._version)
            for p in (self.gate, self.W_gate, self.W_up, self.W_down)
        )

    def _pack(self):
        if self.config.score_func != "sigmoid" or not self.config.route_norm:
            raise ValueError("MAGI-2 FlashInfer requires normalized sigmoid routing")
        if any(w.dtype != torch.bfloat16 for w in (self.W_gate, self.W_up, self.W_down)):
            raise ValueError("MAGI-2 FlashInfer requires BF16 expert weights")
        prepare, _ = _flashinfer_ops()
        device = self.gate.device
        return prepare(
            self.W_gate.to(device),
            self.W_up.to(device),
            self.W_down.to(device),
            self.gate.reshape(self.local_num_heads, self.num_experts, self.d_head).float(),
        )

    @torch.no_grad()
    def prepare_bf16_weights(self) -> None:
        self._checkpoint_loaded = True
        self._prepared = self._weight_key = None
        if self._streamed_weights or not self.gate.is_cuda or not self.has_real_moe_heads:
            return
        prepared = self._pack()
        for param in (self.W_gate, self.W_up, self.W_down):
            if param.is_cuda:
                param.data = param.detach().cpu()
        self._prepared = prepared
        self._weight_key = self._key()

    def _load_from_state_dict(self, *args, **kwargs):
        self._prepared = self._weight_key = None
        self._checkpoint_loaded = True
        return super()._load_from_state_dict(*args, **kwargs)

    def _local_forward(self, x_heads: torch.Tensor) -> torch.Tensor:
        if not x_heads.is_cuda:
            return super()._local_forward(x_heads)
        if x_heads.shape[0] == 0:
            return torch.empty_like(x_heads)
        if x_heads.dtype != torch.bfloat16:
            raise ValueError("MAGI-2 FlashInfer requires BF16 activations")
        if self._streamed_weights:
            weights = self._pack()
        else:
            if self._prepared is None or self._key() != self._weight_key:
                self.prepare_bf16_weights()
            weights = self._prepared
        _, run = _flashinfer_ops()
        main_bias = (os.environ.get("MAGI2_ROUTER_BIAS_SOURCE") or "ema").strip().lower() == "main"
        bias = self.router.expert_bias if main_bias else self.router.expert_bias_ema
        return run(
            x_heads,
            weights,
            bias.reshape(self.local_num_heads, self.num_experts).float().contiguous(),
            top_k=self.top_k,
            route_scale=self.config.route_scale,
        )


def restore_resident_transformer(transformer: torch.nn.Module, device: str) -> None:
    """Repack from the original host tensors without copying them back from CUDA."""
    host_weights = {
        id(weight)
        for layer in transformer.modules()
        if isinstance(layer, Magi2MultiHeadMoE) and layer._checkpoint_loaded and not layer._streamed_weights
        for weight in (layer.W_gate, layer.W_up, layer.W_down)
    }
    transformer._apply(lambda tensor: tensor if id(tensor) in host_weights else tensor.to(device))
