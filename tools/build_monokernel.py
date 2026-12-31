# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Checkout shortcut for vllm-omni-build-monokernel."""

import runpy
from pathlib import Path

if __name__ == "__main__":
    builder = Path(__file__).resolve().parents[1] / "vllm_omni/platforms/npu/monokernel/build.py"
    runpy.run_path(str(builder), run_name="__main__")
