# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Check the Ascend image without loading torch_npu or requiring a host driver."""

import ast
import sys
from importlib.metadata import version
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
            "Install the matching vLLM core before running NPU tests."
        )
    print(f"Verified NPU vLLM {actual} planning functions: {', '.join(sorted(required))}")


if __name__ == "__main__":
    import vllm

    installed = version("vllm")
    if Version(vllm.__version__).public != Version(installed).public:
        raise SystemExit(f"Imported vLLM {vllm.__version__} differs from installed vLLM {installed}")
    print(f"Imported vLLM {vllm.__version__} from {vllm.__file__}")
    check_planner(
        Path("vllm_omni/diffusion/diffusion_kv/initialization.py"),
        Path(vllm.__file__).parent / "v1/core/kv_cache_planning.py",
        installed,
        sys.argv[1],
    )
