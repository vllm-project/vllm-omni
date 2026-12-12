#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""hif8_serve — vllm-omni serve 入口 wrapper：先注入 HiF8 量化 + v9 FA，再启动 serve。

用法：容器内
  python /home/h00638954/hif8_infer/hif8_dev/hif8_serve.py serve <model> <vllm args...>
或
  python /home/h00638954/hif8_infer/hif8_dev/hif8_serve.py <model> <vllm args...>
"""
import os
import sys

# 保证 hif8_dev 可 import（父目录在 PYTHONPATH）
_HIF = "/home/h00638954/hif8_infer"
if _HIF not in sys.path:
    sys.path.insert(0, _HIF)

# opp_91 custom op 环境（v9 kernel）
os.environ.setdefault("ASCEND_CUSTOM_OPP_PATH",
                      "/home/h00638954/v9_deploy/opp_91/customize")
os.environ.setdefault("HIF8_V9_MOCK", "0")

import hif8_dev.hif8_entry as _entry
_entry.hif8_entry()

from vllm_omni.entrypoints.cli.main import main

if __name__ == "__main__":
    # 确保有 serve 子命令：若调用方没给，自动插入 "serve"
    args = sys.argv[1:]
    if args and args[0] != "serve" and not args[0].startswith("-"):
        sys.argv = [sys.argv[0], "serve"] + args
    main()
