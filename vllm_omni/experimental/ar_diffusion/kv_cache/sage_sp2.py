# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Transient Sage SM90 inputs. The model owns only the original BF16 pages."""

from functools import lru_cache

import torch


@lru_cache(maxsize=1)
def _sage_ops():
    try:
        from sageattention import _fused, _qattn_sm90

        quantize = _fused.quant_per_warp_int8_cuda
        attention = _qattn_sm90.qk_int8_sv_f8_accum_f32_fuse_v_scale_attn_inst_buf
    except (ImportError, OSError, AttributeError) as exc:
        raise RuntimeError(
            "LingBot SP2 Sage requires SageAttention built with the _fused and _qattn_sm90 CUDA extensions."
        ) from exc
    try:
        from .sage_sp2_pack import launch_k, launch_v, v_configurations

        config = v_configurations()["32x128w4"]
    except (ImportError, OSError, AttributeError) as exc:
        raise RuntimeError("LingBot SP2 Sage requires Triton with triton.experimental.gluon support.") from exc
    return quantize, attention, launch_k, launch_v, config


def validate_runtime(device):
    if torch.cuda.get_device_capability(device) != (9, 0):
        raise RuntimeError("LingBot SP2 Sage requires SM90.")
    return _sage_ops()


def attend(query, key_cache, value_cache, table, length, softmax_scale):
    device = query.device
    quantize, attention, launch_k, launch_v, config = validate_runtime(device)
    tokens, heads, dim = query.shape
    tiles = (length + 127) // 128
    q8 = torch.empty((1, tokens, heads, dim), device=device, dtype=torch.int8)
    qs = torch.empty((1, heads, ((tokens + 63) // 64) * 4), device=device, dtype=torch.float32)
    quantize(query[None], q8, qs, 64, 16, 0)
    k8 = torch.empty((1, length, heads, dim), device=device, dtype=torch.int8)
    ks = torch.empty((1, heads, tiles), device=device, dtype=torch.float32)
    launch_k(key_cache, table, k8, ks, length, 4)
    v8 = torch.empty((1, dim, heads, tiles * 128), device=device, dtype=torch.float8_e4m3fn)
    launch_v(value_cache, table, v8, length, config)
    vs = torch.ones((1, heads, dim), device=device, dtype=torch.float32)
    out = torch.empty_like(query)
    attention(q8, k8, v8, out[None], qs, ks, vs, 0, 0, 2, softmax_scale, 0)
    return out
