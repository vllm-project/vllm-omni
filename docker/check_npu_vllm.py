# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Check the Ascend image without loading torch_npu or requiring a host driver."""

import ast
import sys
from importlib.metadata import version
from importlib.util import find_spec
from pathlib import Path

from packaging.version import Version


def check_planner(omni: Path, planner: Path, actual: str, expected: str) -> None:
    if expected and Version(actual.partition("+")[0]) != Version(expected.partition("+")[0]):
        raise SystemExit(f"NPU image expected vLLM {expected}, found {actual}")

    required = {
        name.name
        for node in ast.parse(omni.read_text()).body
        if isinstance(node, ast.ImportFrom) and node.module == "vllm.v1.core.kv_cache_planning"
        for name in node.names
    }
    functions = {node.name for node in ast.parse(planner.read_text()).body if isinstance(node, ast.FunctionDef)}
    missing = required - functions
    if missing:
        raise SystemExit(
            f"NPU image has vLLM {actual}. {planner} lacks {', '.join(sorted(missing))} required by {omni}. "
            "Select a matching VLLM_ASCEND_VERSION before running NPU tests."
        )
    print(f"Verified NPU vLLM {actual} planning functions: {', '.join(sorted(required))}")


if __name__ == "__main__":
    spec = find_spec("vllm")
    if spec is None or spec.origin is None:
        raise SystemExit("NPU image has no vLLM package")
    check_planner(
        Path("vllm_omni/diffusion/diffusion_kv/initialization.py"),
        Path(spec.origin).parent / "v1/core/kv_cache_planning.py",
        version("vllm"),
        sys.argv[1],
    )
