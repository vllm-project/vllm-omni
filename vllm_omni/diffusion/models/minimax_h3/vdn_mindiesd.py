# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""MiniMax-H3 VDN attention computed by MindIE-SD's ``VDNAttention``.

Importing this module imports the SDK, so only an explicit
``additional_config.minimax_h3_vdn_mindiesd`` reaches it through
``vdnh3.resolve_vdn_mindiesd``. Omni keeps the input projection, weight loading and
scheduling; the SDK runs both VDN branches and returns one ``[L, hidden]`` tensor.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
from mindiesd.layers.flash_attn import VDNAttention
from vllm.distributed import get_tensor_model_parallel_world_size, get_tp_group
from vllm.model_executor.layers.linear import RowParallelLinear
from vllm.model_executor.model_loader.weight_utils import sharded_weight_loader

from .minimax_h3_blocks import MiniMaxH3Attention, MiniMaxH3DiTArchConfig, _vdn_requires_vdnh3_candidate
from .vdnh3 import VDNConfig, _column, _replicated

if TYPE_CHECKING:
    from vllm.model_executor.layers.quantization.base_config import QuantizationConfig

    from vllm_omni.diffusion.attention.backends.vdnh3_attn import VDNLayout


def sdk_config(config: VDNConfig, arch: MiniMaxH3DiTArchConfig) -> dict[str, Any]:
    """The checkpoint's window and recurrence options over the DiT dimensions."""
    return dict(
        hidden_size=arch.hidden_size,
        num_heads=arch.num_attention_heads,
        head_dim=arch.attention_head_dim,
        qk_norm_eps=arch.qk_norm_eps,
        rotary_dim=6 * arch.rope_inv_freq_len,
        scale=arch.attention_head_dim**-0.5,
        chunk=config.chunk,
        radius=config.radius,
        anchor_frames=config.anchor_frames,
        bridge=config.bridge,
        enable_text_state=config.enable_text_state,
        short_conv=config.short_conv,
        enable_softmax_gate=config.enable_softmax_gate,
    )


def _layer_factory(prefix: str, quant_config: QuantizationConfig | None) -> Callable:
    """vLLM TP layers for the SDK's gates and projections; ``name`` is relative to the attention layer."""

    def factory(kind: str, in_features: int, out_features: int, *, bias: bool, name: str) -> torch.nn.Module:
        layer_prefix = f"{prefix}.{name}"
        if kind == "column":
            return _column(in_features, out_features, bias=bias, prefix=layer_prefix)
        if kind == "row":
            return RowParallelLinear(
                in_features,
                out_features,
                bias=bias,
                input_is_parallel=True,
                params_dtype=torch.bfloat16,
                quant_config=quant_config,
                prefix=layer_prefix,
            )
        if kind == "replicated" and not bias:
            return _replicated(in_features, out_features, prefix=layer_prefix)
        raise ValueError(f"MindIE-SD VDN requested an unsupported {kind} layer with bias={bias}")

    def shard(param: torch.nn.Parameter, dim: int) -> None:
        """Bind the TP shard loader of a head-major parameter such as ``A_log``."""
        param.weight_loader = sharded_weight_loader(dim)

    factory.shard = shard
    return factory


@dataclass(frozen=True)
class MindIEVDN:
    """Options shared by the DiT layers. VDN-H3 supports tensor parallelism only."""

    config: dict[str, Any]
    linear_backend: str
    parallel: dict[str, Any] | None

    @classmethod
    def from_config(cls, config: VDNConfig, arch: MiniMaxH3DiTArchConfig, *, linear_backend: str) -> MindIEVDN:
        parallel = None
        if get_tensor_model_parallel_world_size() > 1:
            parallel = dict(tp_group=get_tp_group().device_group, ulysses_group=None)
        return cls(sdk_config(config, arch), linear_backend, parallel)


class OmniVDNAttention(VDNAttention):
    """A DiT block's attention whose complete VDN hybrid runs in MindIE-SD.

    It replaces ``blocks.i.attn`` and keeps that layer's ``qkv_proj``, ``q_norm``, ``k_norm``,
    ``out_proj`` and ``Attention``, so parameter names and schedule guards are unchanged.
    """

    h3_attention = True

    def __init__(self, old: MiniMaxH3Attention, runtime: MindIEVDN) -> None:
        attention = old.attention
        backend = attention.attn_backend.get_name()
        if backend != "VDNH3_ATTN":
            raise ValueError(f"VDN-H3 attention needs the VDNH3_ATTN backend, but {old._prefix} resolved {backend}")
        super().__init__(
            config=runtime.config,
            window_backend="flash_attn",
            linear_backend=runtime.linear_backend,
            parallel=runtime.parallel,
            layer_factory=_layer_factory(old._prefix, old._gate_quant_config),
            q_norm=old.q_norm,
            k_norm=old.k_norm,
            out_proj=old.out_proj,
        )
        self.qkv_proj = old.qkv_proj
        self.attention = attention
        self._prefix = old._prefix
        self.local_heads = old.num_heads
        self.head_dim = old.head_dim
        # The VDN-only check supersedes both bound checks. Keeping either
        # would retain the replaced module after its projections are moved.
        attention.remove_schedule_candidate_check(old._sla_candidate_check)
        attention.remove_schedule_candidate_check(old._vsa_candidate_needs_gate)
        attention.add_schedule_candidate_check(_vdn_requires_vdnh3_candidate)

    def forward(
        self,
        x: torch.Tensor,
        *,
        rope_table: torch.Tensor | None,
        max_seqlen: int,
        vdn_window: VDNLayout,
        packed_total: int | None = None,
        num_requests: int = 1,
        reference_kv_state: Any = None,
        reference_kv_compact: bool = False,
        reference_isolation: Any = None,
        **unused: Any,
    ) -> torch.Tensor:
        total = packed_total if packed_total is not None else x.shape[0]
        if (
            vdn_window is None
            or num_requests != 1
            or reference_kv_state is not None
            or reference_kv_compact
            or reference_isolation is not None
            or total != x.shape[0]
            or not 0 < vdn_window.used == max_seqlen <= total
        ):
            raise ValueError(f"{self._prefix} needs one complete VDN window without reference KV shortcuts")
        _, backend, _ = self.attention.effective_attention()
        if backend is None or backend.get_name() != "VDNH3_ATTN":
            raise ValueError(f"{self._prefix} delegates VDN to MindIE-SD only with VDNH3_ATTN")
        qkv = self.qkv_proj(x)
        qkv = qkv[0] if isinstance(qkv, tuple) else qkv
        q, k, v = qkv.unflatten(-1, (-1, self.head_dim)).split([self.local_heads] * 3, dim=1)
        return super().forward(
            hidden_states=x,
            q=q,
            k=k,
            v=v,
            rope=rope_table,
            layout=dict(
                used=vdn_window.used,
                text_len=vdn_window.text_len,
                video_start=vdn_window.video_start,
                grid=(vdn_window.num_frames, vdn_window.frame_height, vdn_window.frame_width),
            ),
        )
