#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hif8_entry — vllm serve 入口注入：注册 hif8 量化方法 + 覆盖 FLASH_ATTN。

serve 启动时通过 PYTHONPATH 或 `python -m hif8_dev.hif8_entry` 触发，
在 vllm 加载模型前完成两件事：
  1. 把 DiffusionHif8Config 注册为 vllm quantization method "hif8"
     （使 --quantization hif8 生效，H3 DiT 的 qkv/fc1/fc2/out 走 HiF8 linear）
  2. 覆盖 DiffusionAttentionBackendEnum.FLASH_ATTN -> Hif8V9AttentionImpl
     （使 FA 走 v9 all-hiF8 kernel）

用法：serve 命令前 `import hif8_dev.hif8_entry`（或设 PYTHONSTARTUP），
或将本模块添加到 vllm 启动会 import 的位置。
"""
from __future__ import annotations

import os
import sys


def _register_quant():
    """把 hif8 注册进 vllm quantization method 注册表。"""
    try:
        from vllm.model_executor.layers.quantization import (
            register_quantization_config,
        )
        from hif8_dev import hif8_config  # noqa: F401
        from hif8_dev.hif8_config import DiffusionHif8Config
        register_quantization_config("hif8")(DiffusionHif8Config)
        print("[hif8_entry] hif8 quant method registered via register_quantization_config")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[hif8_entry] quant register FAILED: {e}")


def _register_attn():
    """覆盖 FLASH_ATTN -> Hif8V9AttentionImpl。"""
    try:
        from hif8_dev import hif8_v9_attn  # noqa: F401 触发注册
        from hif8_dev.hif8_v9_attn import Hif8V9AttentionBackend
        from vllm_omni.diffusion.attention.backends.registry import (
            DiffusionAttentionBackendEnum, register_diffusion_backend,
        )
        register_diffusion_backend(
            DiffusionAttentionBackendEnum.FLASH_ATTN,
            "hif8_dev.hif8_v9_attn.Hif8V9AttentionBackend",
        )
        print(f"[hif8_entry] FLASH_ATTN override -> {Hif8V9AttentionBackend}")
    except Exception as e:
        import traceback
        traceback.print_exc()
        print(f"[hif8_entry] attn register FAILED: {e}")


def hif8_entry():
    """serve 启动入口。"""
    os.environ.setdefault("HIF8_V9_MOCK", "0")
    _register_quant()
    _register_attn()
    print("[hif8_entry] entered")


if __name__ == "__main__":
    hif8_entry()

# --- op-level step profiler hook (env-gated: HIF8_PROF=1) ---
try:
    from hif8_dev.hif8_step_profiler import install as _install_step_profiler
    _install_step_profiler()
except Exception:
    pass
