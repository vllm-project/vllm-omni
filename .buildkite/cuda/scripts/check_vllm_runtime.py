# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Verify pinned vLLM identity and either CUDA runtime or comparison-client imports."""

from __future__ import annotations

import argparse
import importlib
import re
import sys
from pathlib import Path

_BENCH_EXTRA_ERROR = "Please install vllm[bench] for bench support"


def _require_custom_jsonl_support() -> None:
    """Custom JSONL uses upstream CustomDataset, which reads rows with pandas.

    On vLLM 0.34, ``vllm.benchmarks.datasets`` is a package. It re-exports
    ``CustomDataset`` and leaves ``pd`` bound only in
    ``vllm.benchmarks.datasets.datasets``. A missing bench extra sets that
    name to PlaceholderModule, which fails when CustomDataset calls
    ``read_json``.
    """
    try:
        pandas_mod = importlib.import_module("pandas")
    except ModuleNotFoundError as exc:
        raise ImportError(_BENCH_EXTRA_ERROR) from exc
    datasets_mod = importlib.import_module("vllm.benchmarks.datasets")
    if getattr(datasets_mod, "CustomDataset", None) is None:
        raise ImportError(_BENCH_EXTRA_ERROR)
    # The public package does not re-export pd. Read the module that binds it.
    datasets_impl = importlib.import_module("vllm.benchmarks.datasets.datasets")
    bound = getattr(datasets_impl, "pd", None)
    try:
        read_json = None if bound is None else getattr(bound, "read_json", None)
    except ImportError as exc:
        raise ImportError(_BENCH_EXTRA_ERROR) from exc
    if not callable(read_json) or not callable(getattr(pandas_mod, "read_json", None)):
        raise ImportError(_BENCH_EXTRA_ERROR)


def main(*, benchmark_client: bool = False) -> None:
    root = Path(__file__).resolve().parents[3]
    dockerfile = root / "docker" / "Dockerfile.ci"
    text = dockerfile.read_text()
    match = re.search(
        r"^ARG VLLM_PRECOMPILED_WHEEL_COMMIT=([0-9a-f]{40})$",
        text,
        re.MULTILINE,
    )
    if match is None:
        raise RuntimeError(f"Missing vLLM commit pin in {dockerfile}")
    expected_commit = match.group(1)
    version_match = re.search(r"^ARG VLLM_VERSION=(\S+)$", text, re.MULTILINE)
    if version_match is None:
        raise RuntimeError(f"Missing vLLM version pin in {dockerfile}")
    expected_version = version_match.group(1)

    import vllm
    from vllm._version import __commit_id__

    # Release wheels omit the SHA from __version__, but retain the build
    # commit in _version. Check it so a different wheel of the same release
    # cannot silently pass the pin check.
    installed_commit = (__commit_id__ or "").removeprefix("g")
    assert len(installed_commit) >= 8 and expected_commit.startswith(installed_commit), (
        f"Expected vLLM {expected_commit}, got {__commit_id__} ({vllm.__version__})"
    )
    # A final wheel can share its source SHA with an RC while containing
    # different native binaries. Both identities must match this CI cycle.
    assert vllm.__version__ == expected_version, f"Expected vLLM version {expected_version}, got {vllm.__version__}"
    if benchmark_client:
        # The comparison image runs only SGLang inference. Its vLLM venv owns
        # the common HTTP benchmark client and source-checkout pytest runner.
        sys.path.insert(0, str(root))
        for module in ("vllm_omni.benchmarks.patch.patch", "tests.dfx.perf.scripts.run_benchmark"):
            importlib.import_module(module)
        # Custom JSONL workloads need the bench extra. The diffusion image
        # build and every comparison GPU job run this path.
        _require_custom_jsonl_support()
        print(f"Verified vLLM comparison client: vllm={vllm.__version__} commit={expected_commit}")
        return

    cudnn_requirements = root / "requirements/cudnn-runtime.txt"
    cudnn_match = re.search(
        r"^nvidia-cudnn-cu13==(\d+)\.(\d+)\.(\d+)\.\d+(?:\s|$)",
        cudnn_requirements.read_text(),
        re.MULTILINE,
    )
    if cudnn_match is None:
        raise RuntimeError(f"Missing cuDNN runtime pin in {cudnn_requirements}")
    major, minor, patch = map(int, cudnn_match.groups())
    expected_cudnn = major * 10000 + minor * 100 + patch

    import torch

    assert torch.cuda.is_available(), "vLLM runtime check requires a GPU worker"
    actual_cudnn = torch.backends.cudnn.version()
    assert actual_cudnn == expected_cudnn, f"Expected cuDNN {expected_cudnn}, got {actual_cudnn}"
    # Python dependency metadata cannot detect a retained connector wheel's
    # Torch ABI mismatch. Import it on the GPU worker before running models.
    for module in ("flashinfer", "vllm._C_stable_libtorch", "lmcache.cuda_ops"):
        importlib.import_module(module)
    print(
        f"Verified vLLM CUDA runtime: vllm={vllm.__version__} "
        f"commit={expected_commit} torch={torch.__version__} "
        f"cuda={torch.version.cuda} cudnn={actual_cudnn} device={torch.cuda.get_device_name()}"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark-client", action="store_true", help="Check the comparison client without GPU inference"
    )
    main(benchmark_client=parser.parse_args().benchmark_client)
