# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Pure 16-bit dense Ascend C / CCE fused operators for MiniMax-H3-Image on Ascend A3 (dav-2201).

Pure C/CCE sources under ``csrc/`` (zero precompiled binaries; build with ``build.sh``).
Capability checks return ``False`` when unsupported or unbuilt. High-level FlashAttention
wrappers default to ``fallback=True`` (PyTorch reference) and ``pack_weight_fc1_paired``
runs a PyTorch packer when unbuilt; direct native entries (``flash_attn_nz_to_bsnd``,
``fc1_swiglu_a3``, ``SioIpcContext``, ``AscendA3ViTVAEDecoder``) raise ``RuntimeError``
so callers explicitly gate with ``*_supported()`` or catch ``RuntimeError``/``ValueError``.
"""

from ._runtime import (
    ALL_LIBS,
    LIB_ATTN,
    LIB_FC1,
    LIB_MC2,
    LIB_VAE,
    ascend_a3_lib_dir,
    is_ascend_a3_device,
    is_ascend_a3_supported,
    is_library_built,
    resolve_library_path,
)
from .fc1_swiglu import (
    fc1_swiglu_a3,
    fc1_swiglu_a3_supported,
    fc1_swiglu_reference,
    get_fc1_workspace,
    pack_bias_fc1_paired,
    pack_weight_fc1_paired,
)
from .flash_attn import (
    flash_attn_bf16_all,
    flash_attn_bf16_qk_fp16_pv,
    flash_attn_forward,
    flash_attn_nz_to_bsnd,
    flash_attn_reference,
    flash_attn_supported,
    pack_bnsd_to_hnd_nz,
)
from .mc2 import (
    MODE_LAYERNORM_ADALN,
    MODE_PURE_AR_RES,
    MODE_RMSNORM_ADALN,
    SioIpcContext,
    fc2_mc2_tp2,
    install_sigterm_handler,
    mc2_a3_supported,
    mc2_epilogue_reference,
    outproj_mc2_tp2,
    p2p_reduce_add_rms_tp2,
    pack_mc2_weight_nz,
)
from .vit_vae import (
    AscendA3ViTVAEDecoder,
    build_vae_rope_cos_sin,
    build_vae_stitch_tables,
    pack_vae_weight_dual128,
    split_vae_tiles,
    vit_vae_a3_supported,
)

__all__ = [
    "ALL_LIBS",
    "LIB_ATTN",
    "LIB_FC1",
    "LIB_MC2",
    "LIB_VAE",
    "MODE_LAYERNORM_ADALN",
    "MODE_PURE_AR_RES",
    "MODE_RMSNORM_ADALN",
    "AscendA3ViTVAEDecoder",
    "SioIpcContext",
    "ascend_a3_lib_dir",
    "build_vae_rope_cos_sin",
    "build_vae_stitch_tables",
    "fc1_swiglu_a3",
    "fc1_swiglu_a3_supported",
    "fc1_swiglu_reference",
    "fc2_mc2_tp2",
    "flash_attn_bf16_all",
    "flash_attn_bf16_qk_fp16_pv",
    "flash_attn_forward",
    "flash_attn_nz_to_bsnd",
    "flash_attn_reference",
    "flash_attn_supported",
    "get_fc1_workspace",
    "install_sigterm_handler",
    "is_ascend_a3_device",
    "is_ascend_a3_supported",
    "is_library_built",
    "mc2_a3_supported",
    "mc2_epilogue_reference",
    "outproj_mc2_tp2",
    "p2p_reduce_add_rms_tp2",
    "pack_bias_fc1_paired",
    "pack_bnsd_to_hnd_nz",
    "pack_mc2_weight_nz",
    "pack_vae_weight_dual128",
    "pack_weight_fc1_paired",
    "resolve_library_path",
    "split_vae_tiles",
    "vit_vae_a3_supported",
]
