# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Backport MiniCPM-o 5.5 model files from upstream vLLM PR #76852 onto vLLM 0.36.0.

Used by both ``docker/Dockerfile.ci`` and ``docker/Dockerfile.npu.ci`` via bind
mount. Becomes a no-op once ``vllm/model_executor/models/minicpmo5_5.py`` is
present in the installed vLLM release (vLLM >= 0.37.0).

Notes on scope:
- ``minicpmv4_6.py`` at ``d3e02700`` also carries upstream's ``mm_input_norm``
  and ``keep_on_cpu`` updates, both of which are present in pinned vLLM 0.36.0.
- Upstream PR #76852's ``MiniCPMO5_5Config`` (``interleave_mm_strings``) and
  ``MiniCPMO5_5Renderer`` are intentionally omitted from this minimal backport:
  current CI covers WebSocket duplex, offline ``OmniRunner``, and text-only
  HTTP chat; full multimodal HTTP chat-template support arrives with vLLM >=
  0.37.0.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import time
import urllib.request
from collections.abc import Callable
from importlib.util import find_spec
from pathlib import Path

BASE_URL = (
    "https://raw.githubusercontent.com/vllm-project/vllm/"
    "d3e0270018e5f77054b3de951855007238176cd9/vllm/model_executor/models"
)

PINNED_FILES: dict[str, str] = {
    "minicpmo.py": "3e02e0fb950365df7255bbd161482a1565fb6c565327d307f0771b057628566f",
    "minicpmo5_5.py": "0b4182e52eb9edee4435e23114c20933bd139e2c3f3c5469f35c963314741d5f",
    "minicpmv4_6.py": "6026f2a4f5c701ca86cb608c50c8dd841fad7c2e3c2fe68b9aa04291ce047f3b",
    "minicpmv4_7.py": "7adeab5dcdf28d0dc215b0a42e3fc042f412f5e814b0009b6880ece8e8556e27",
}

_REQUIRED_CLASSES = (
    "MiniCPMO5_5",
    "MiniCPMO5_5ProcessingInfo",
    "MiniCPMO5_5MultiModalProcessor",
)


def _fetch_bytes(url: str, *, retries: int = 5, timeout_s: int = 60) -> bytes:
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=timeout_s) as response:
                return response.read()
        except OSError:
            if attempt == retries - 1:
                raise
            time.sleep(min(2 * (2**attempt), 16))
    raise AssertionError("unreachable")


def verify_backport_tree(vllm_root: Path) -> None:
    """Driver-free AST check that the backported files and vLLM 0.36.0 hooks align."""
    models = vllm_root / "model_executor" / "models"
    for name in PINNED_FILES:
        path = models / name
        if not path.is_file():
            raise SystemExit(f"Missing expected MiniCPM model file: {path}")
        ast.parse(path.read_text(encoding="utf-8"), filename=str(path))

    o55_path = models / "minicpmo5_5.py"
    o55_classes = {
        node.name
        for node in ast.parse(o55_path.read_text(encoding="utf-8"), filename=str(o55_path)).body
        if isinstance(node, ast.ClassDef)
    }
    missing_classes = [cls for cls in _REQUIRED_CLASSES if cls not in o55_classes]
    if missing_classes:
        raise SystemExit(f"{o55_path} is missing required classes: {', '.join(missing_classes)}")

    # Verify the two vLLM 0.36.0 APIs required by minicpmv4_6.py at d3e02700.
    norm_path = vllm_root / "model_executor" / "layers" / "fusion" / "mm_input_norm.py"
    if not norm_path.is_file():
        raise SystemExit(f"Missing vLLM helper required by minicpmv4_6.py: {norm_path}")
    norm_funcs = {
        node.name
        for node in ast.parse(norm_path.read_text(encoding="utf-8"), filename=str(norm_path)).body
        if isinstance(node, ast.FunctionDef)
    }
    if "build_mm_input_norm" not in norm_funcs:
        raise SystemExit(f"{norm_path} lacks build_mm_input_norm required by minicpmv4_6.py")

    mm_inputs_path = vllm_root / "multimodal" / "inputs.py"
    if not mm_inputs_path.is_file():
        raise SystemExit(f"Missing vLLM multimodal inputs module: {mm_inputs_path}")
    mm_tree = ast.parse(mm_inputs_path.read_text(encoding="utf-8"), filename=str(mm_inputs_path))
    has_keep_on_cpu = False
    for node in mm_tree.body:
        if isinstance(node, ast.ClassDef) and node.name == "MultiModalFieldConfig":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "batched":
                    arg_names = {a.arg for a in (*item.args.args, *item.args.kwonlyargs)}
                    has_keep_on_cpu = "keep_on_cpu" in arg_names
    if not has_keep_on_cpu:
        raise SystemExit(f"{mm_inputs_path}: MultiModalFieldConfig.batched lacks keep_on_cpu")


def backport_minicpmo_5_5(
    vllm_root: Path,
    *,
    fetch: Callable[[str], bytes] = _fetch_bytes,
) -> bool:
    """Install the four pinned model files when ``minicpmo5_5.py`` is absent.

    Returns ``True`` when files were written and ``False`` on no-op.
    """
    models = vllm_root / "model_executor" / "models"
    wrote = False
    if not (models / "minicpmo5_5.py").exists():
        staged: dict[str, bytes] = {}
        for name, expected in PINNED_FILES.items():
            data = fetch(f"{BASE_URL}/{name}")
            actual = hashlib.sha256(data).hexdigest()
            if actual != expected:
                raise SystemExit(f"SHA-256 mismatch for {name}: expected {expected}, got {actual}")
            staged[name] = data
        for name, data in staged.items():
            (models / name).write_bytes(data)
        wrote = True
    verify_backport_tree(vllm_root)
    return wrote


def _check_runtime_import() -> None:
    import torch
    from vllm.model_executor.models.minicpmo5_5 import MiniCPMO5_5

    assert MiniCPMO5_5 is not None
    assert not torch.cuda.is_initialized(), "MiniCPM-o 5.5 import must not initialize CUDA during image build"


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--check-import",
        action="store_true",
        help="Also import MiniCPMO5_5 after verification (safe on CPU CUDA builders; skip on driverless NPU builds).",
    )
    args = parser.parse_args(argv)
    spec = find_spec("vllm")
    if spec is None or not spec.submodule_search_locations:
        raise SystemExit("vllm package not found in Python environment")
    vllm_root = Path(spec.submodule_search_locations[0])
    wrote = backport_minicpmo_5_5(vllm_root)
    status = "installed backport" if wrote else "already present (no-op)"
    print(f"MiniCPM-o 5.5 vLLM model files: {status} under {vllm_root / 'model_executor' / 'models'}")
    if args.check_import:
        _check_runtime_import()
        print("Verified MiniCPMO5_5 import without initializing CUDA")


if __name__ == "__main__":
    main()
