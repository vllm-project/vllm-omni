#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

set -euo pipefail

commit=89a179d9749db0b58f34f7e2fc4e230d5a7051de
sha256=bdc160cbe0b2b5738acf924fe3e77b8e75a3146fd850e2359711ba1fe15ff575
workdir=$(mktemp -d)
trap 'rm -rf "$workdir"' EXIT

curl -fsSL --retry 3 "https://codeload.github.com/vllm-project/vllm/tar.gz/$commit" -o "$workdir/core.tar.gz"
echo "$sha256  $workdir/core.tar.gz" | sha256sum -c -
tar -xzf "$workdir/core.tar.gz" -C "$workdir"
python3 -m pip install --no-cache-dir 'urllib3>=2.0.0' 'setuptools>=77.0.3,<81' 'setuptools-scm>=8' 'setuptools-rust>=1.9'
VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.36.0rc1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 CARGO_NET_OFFLINE=true \
    python3 -m pip install --no-cache-dir --no-build-isolation --no-deps "$workdir/vllm-$commit"

python3 - <<'PY'
from importlib.util import find_spec
from pathlib import Path

ascend = Path(find_spec("vllm_ascend").origin).parent
rc0 = 'if vllm_version_is("0.36.0rc0"):'
both = 'if vllm_version_is("0.36.0rc0") or vllm_version_is("0.36.0rc1"):'
for module in ("core/kv_cache_compat.py", "patch/platform/patch_kv_cache_owner_map.py", "ops/rotary_embedding.py"):
    path = ascend / module
    source = path.read_text()
    if source.count(rc0) + source.count(both) != 1:
        raise SystemExit(f"Unexpected Ascend version guard in {path}")
    if rc0 in source:
        path.write_text(source.replace(rc0, both))
PY
