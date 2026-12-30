# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

"""Install H100 test extras without changing the candidate Omni wheel."""

import argparse
import hashlib
import subprocess
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def wheel_snapshot() -> dict[Path, bytes]:
    dist = metadata.distribution("vllm-omni")
    files = dist.files
    if not files:
        raise RuntimeError("Missing installed vllm-omni file list")
    paths = {Path(entry.locate()) for entry in files}
    package = Path(dist.locate_file("vllm_omni"))
    paths.update(path for path in package.rglob("*") if path.is_file())
    return {path: hashlib.sha256(path.read_bytes()).digest() for path in paths if path.suffix != ".pyc"}


def install_extras(extras: str) -> None:
    before = wheel_snapshot()
    pins = "".join(f"{name}=={metadata.version(name)}\n" for name in ("torch", "triton", "vllm"))
    subprocess.run(
        ["uv", "pip", "install", "--python", sys.executable, "--constraint", "-", f"vllm-omni[{extras}]==0.0.0"],
        input=pins,
        text=True,
        check=True,
    )
    after = wheel_snapshot()
    for path in sorted(before.keys() | after.keys()):
        if before.get(path) != after.get(path):
            raise RuntimeError(f"Installing {extras} changed the candidate vllm-omni wheel: {path}")
    subprocess.run([sys.executable, str(ROOT / "tools/prepare_ci_telemetry.py"), "--check-runtime"], check=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("extras", choices=("fa4", "fa4,cudnn-bsa"))
    install_extras(parser.parse_args().extras)
