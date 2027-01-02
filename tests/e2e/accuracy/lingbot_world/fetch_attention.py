# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
"""Fetch the pinned public SP1 attention tensors captured by Buildkite build #14995.

Temporary helper for the #12225 attention diagnostic: instead of regenerating
the SP4->SP1 videos on the NPU, replay the exact first-DiT-block tensors that
the public job already uploaded. Every URL and SHA-256 is hard-coded; a file
only appears under ``<scene-dir>/trace_sp1/ops/`` after its digest matched.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

# Public artifacts of one job in build #14995; only the artifact ID varies.
URL_PREFIX = (
    "https://buildkite.com/organizations/vllm/pipelines/vllm-omni-npu-ci/builds/14995"
    "/jobs/01a29d8a-703c-4653-b5e2-c8348a3b9ca1/artifacts/"
)

# scene -> file name -> (artifact ID, SHA-256)
PINNED: dict[str, dict[str, tuple[str, str]]] = {
    "blossom-42": {
        "manifest.json": (
            "01a29ddf-289f-463a-ae90-9c7203221b8b",
            "6898684aa2bc51db0af428df8399bf4c08de4dff5ac390030dbba8783a4aa29f",
        ),
        "attn.bfloat16.npy": (
            "01a29ddf-3efd-4516-a743-bb5aef739c4d",
            "e59d154d7032f068ad1faa9f8203e4e6d783652e42dbf5c3d32043c0c9faf661",
        ),
        "qkv.bfloat16.npy": (
            "01a29ddf-4c87-49d6-983f-99330b585d09",
            "671dc2cf33ba7d9336d87ed50b149a2129888f2d1a7fa82741e4d7767527224d",
        ),
        "q_rope.bfloat16.npy": (
            "01a29ddf-3eff-40a6-b913-161c2a4470f2",
            "3938b53f32874bb41562d002c8d0fc0fc0f9214aff994ba4b3acb7fd1c8c555b",
        ),
        "k_rope.bfloat16.npy": (
            "01a29ddf-3efb-43da-ad51-2847ef8dbddb",
            "abd5dbd5a7ee9b5ed4cb09e09284b553a4adc7d4791c6554b7c27ef4f142dfaa",
        ),
    },
    "street-42": {
        "manifest.json": (
            "01a29ddf-3b46-4564-ae23-5164c0c6b341",
            "6898684aa2bc51db0af428df8399bf4c08de4dff5ac390030dbba8783a4aa29f",
        ),
        "attn.bfloat16.npy": (
            "01a29ddf-4573-4ad3-bc3d-b6900e14fc27",
            "552b2338119defb0ac463aadad0ae908a15981aa19bf6ddff70944a26ab46271",
        ),
        "qkv.bfloat16.npy": (
            "01a29ddf-4c87-4309-92b8-a3e8f6fe79c6",
            "5a4a4ab12bea3dcd7506274f006a46f38910cdeb09fc0d2469b647bd2e0430f3",
        ),
        "q_rope.bfloat16.npy": (
            "01a29ddf-4575-4999-9eee-f82efcea16cb",
            "bbe2ce8224b333d08d8466d1b6239696d23e87e806fe5b9fc11a49c417a28118",
        ),
        "k_rope.bfloat16.npy": (
            "01a29ddf-4572-4057-9197-e18e035aaaa8",
            "2de2481029eb37f9cb8cc0ef13f764c8b0edffc417b3c44a19876944ae1417ee",
        ),
    },
}

MAX_BYTES = 4 * 1024**3  # per file
ATTEMPTS = 3
RETRY_DELAY_S = 10
# Only what curl needs to reach the network; no tokens are forwarded.
CURL_ENV_KEYS = (
    "PATH",
    "https_proxy",
    "HTTPS_PROXY",
    "no_proxy",
    "NO_PROXY",
    "SSL_CERT_FILE",
    "SSL_CERT_DIR",
    "CURL_CA_BUNDLE",
)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _matches(path: Path, sha256: str) -> bool:
    return path.is_file() and not path.is_symlink() and path.stat().st_size <= MAX_BYTES and _sha256(path) == sha256


def _download(curl: str, url: str, target: Path) -> None:
    command = [
        curl,
        "-q",  # ignore any curlrc
        "-fsSL",
        "--proto",
        "=https",
        "--proto-redir",
        "=https",
        "--max-redirs",
        "5",
        "--connect-timeout",
        "30",
        "--max-time",
        "600",
        "--speed-limit",
        "1024",
        "--speed-time",
        "60",
        "--max-filesize",
        str(MAX_BYTES),
        "--output",
        str(target),
        url,
    ]
    env = {key: os.environ[key] for key in CURL_ENV_KEYS if key in os.environ}
    subprocess.run(command, check=True, env=env, stdin=subprocess.DEVNULL, timeout=660)


def _fetch(curl: str, ops: Path, name: str, artifact_id: str, sha256: str) -> None:
    destination = ops / name
    if _matches(destination, sha256):
        print(f"[fetch_attention] {destination}: already verified", flush=True)
        return
    # Never leave an unverified file where the probe would read it.
    if destination.is_symlink() or destination.exists():
        destination.unlink()

    url = URL_PREFIX + artifact_id
    error = "no attempt made"
    for attempt in range(1, ATTEMPTS + 1):
        handle, temp_name = tempfile.mkstemp(prefix=".fetch-", suffix=".part", dir=ops)
        os.close(handle)
        temp = Path(temp_name)
        try:
            _download(curl, url, temp)
            size = temp.stat().st_size
            if size > MAX_BYTES:
                raise RuntimeError(f"{size} bytes exceeds the {MAX_BYTES} byte limit")
            actual = _sha256(temp)
            if actual != sha256:
                # A wrong digest is not transient: stop instead of retrying.
                raise SystemExit(f"[fetch_attention] {name}: sha256 {actual} != pinned {sha256}")
            os.replace(temp, destination)
            print(f"[fetch_attention] {destination}: verified {size} bytes", flush=True)
            return
        except (subprocess.SubprocessError, OSError, RuntimeError) as exc:
            error = str(exc)
            print(
                f"[fetch_attention] {name}: attempt {attempt}/{ATTEMPTS} failed: {error}", file=sys.stderr, flush=True
            )
        finally:
            temp.unlink(missing_ok=True)
        if attempt < ATTEMPTS:
            time.sleep(RETRY_DELAY_S)
    raise SystemExit(f"[fetch_attention] {name}: download failed: {error}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--scene-dir",
        type=Path,
        required=True,
        help=f"output directory whose last component is one of: {', '.join(PINNED)}",
    )
    scene_dir: Path = parser.parse_args().scene_dir

    files = PINNED.get(scene_dir.name)
    if files is None:
        raise SystemExit(f"[fetch_attention] unknown scene {scene_dir.name!r}; expected one of {sorted(PINNED)}")
    curl = shutil.which("curl")
    if curl is None:
        raise SystemExit("[fetch_attention] curl is not available")

    ops = scene_dir / "trace_sp1" / "ops"
    ops.mkdir(parents=True, exist_ok=True)
    for name, (artifact_id, sha256) in files.items():
        _fetch(curl, ops, name, artifact_id, sha256)


if __name__ == "__main__":
    main()
