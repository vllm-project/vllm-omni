# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""``SAGE_ATTN`` on Intel XPU: deepklox SageAttention on Xe3P, auto-round-lib elsewhere.

``XPUOmniPlatform.get_attn_backend_impl_path`` maps the ``SAGE_ATTN`` backend name to
``XPUSageAttentionBackend``. Devices without the deepklox kernels (Xe2 and older, or no deepklox
installed) run the generic ``SageAttentionImpl.forward_xpu`` (auto-round-lib) unchanged.
"""

from collections.abc import Callable

import torch
from vllm.logger import init_logger

from vllm_omni.diffusion.attention.backends.abstract import AttentionMetadata
from vllm_omni.diffusion.attention.backends.sage_attn import (
    SageAttentionBackend,
    SageAttentionImpl,
    _slice_valid_kv_prefix,
    _validate_sage_metadata,
)
from vllm_omni.platforms.xpu import utils as xpu_utils
from vllm_omni.platforms.xpu.attention.precision import sage_attn_precision

logger = init_logger(__name__)

# deepklox SageAttention precision ("auto", "fp8" or "mxfp8"), derived from SAGE_ATTN_PRECISION
# (precision.py); ignored by the auto-round-lib path.
_SAGE_ATTN_PRECISION = sage_attn_precision().sage_attn

_xpu_deepklox_sageattn: Callable[..., torch.Tensor] | None
try:
    from deepklox.sageattn_interface import sageattn as _deepklox_sageattn

    _xpu_deepklox_sageattn = _deepklox_sageattn
except ImportError:
    _xpu_deepklox_sageattn = None

if not hasattr(torch.ops.vllm_omni, "deepklox_sageattn"):

    @torch.library.custom_op("vllm_omni::deepklox_sageattn", mutates_args=())
    def _deepklox_sageattn_op(
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        is_causal: bool,
        sm_scale: float,
        precision: str,
    ) -> torch.Tensor:
        # deepklox's quantization calls .item(); traced inline it breaks the compiled graph.
        from deepklox.sageattn_interface import sageattn as kernel

        output = kernel(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            tensor_layout="NHD",
            is_causal=is_causal,
            sm_scale=sm_scale,
            precision=precision,
        )
        return output.contiguous()

    @_deepklox_sageattn_op.register_fake
    def _(query, key, value, is_causal, sm_scale, precision):
        return torch.empty(query.shape, dtype=query.dtype, device=query.device)


_deepklox_sageattn_op = torch.ops.vllm_omni.deepklox_sageattn


class XPUSageAttentionBackend(SageAttentionBackend):
    @staticmethod
    def get_impl_cls() -> type["XPUSageAttentionImpl"]:
        return XPUSageAttentionImpl


class XPUSageAttentionImpl(SageAttentionImpl):
    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        # deepklox's SageAttention kernels target Xe3P; Xe2 (BMG) and older keep auto-round-lib.
        self._use_deepklox = _xpu_deepklox_sageattn is not None and xpu_utils.is_xe3p()
        if self._use_deepklox:
            logger.info_once("XPU SageAttention: using the deepklox kernel (precision=%s).", _SAGE_ATTN_PRECISION)

    def forward_xpu(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: AttentionMetadata | None = None,
    ) -> torch.Tensor:
        if not self._use_deepklox:
            return super().forward_xpu(query, key, value, attn_metadata)
        _validate_sage_metadata(attn_metadata)
        if self.dropout != 0.0:
            raise ValueError(f"SAGE_ATTN: does not support dropout (dropout_p={self.dropout}).")
        key, value = _slice_valid_kv_prefix(key, value, attn_metadata, self.causal)
        return _deepklox_sageattn_op(query, key, value, self.causal, self.softmax_scale, _SAGE_ATTN_PRECISION)
