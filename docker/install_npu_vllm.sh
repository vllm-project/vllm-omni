#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

set -euo pipefail

commit=770a0d5eab903ce8c34f7fd24334cb190dabae94
sha256=2bd7b71c5efe17468a286daaa12dab302369af3e3b322628ff3a759c022d94a4
workdir=$(mktemp -d)
trap 'rm -rf "$workdir"' EXIT

curl -fsSL --retry 3 "https://codeload.github.com/vllm-project/vllm/tar.gz/$commit" -o "$workdir/core.tar.gz"
echo "$sha256  $workdir/core.tar.gz" | sha256sum -c -
tar -xzf "$workdir/core.tar.gz" -C "$workdir"
python3 -m pip install --no-cache-dir 'urllib3>=2.0.0' 'setuptools>=77.0.3,<81' 'setuptools-scm>=8' 'setuptools-rust>=1.9'
VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.36.0 TORCH_DEVICE_BACKEND_AUTOLOAD=0 CARGO_NET_OFFLINE=true \
    python3 -m pip install --no-cache-dir --no-build-isolation --no-deps "$workdir/vllm-$commit"

python3 - <<'PY'
from importlib.util import find_spec
from pathlib import Path

ascend = Path(find_spec("vllm_ascend").origin).parent
old_guards = (
    'if vllm_version_is("0.36.0rc0"):',
    'if vllm_version_is("0.36.0rc0") or vllm_version_is("0.36.0rc1"):',
)
target = 'if vllm_version_is("0.36.0rc0") or vllm_version_is("0.36.0rc1") or vllm_version_is("0.36.0"):'
for module in ("core/kv_cache_compat.py", "patch/platform/patch_kv_cache_owner_map.py", "ops/rotary_embedding.py"):
    path = ascend / module
    source = path.read_text()
    if sum(source.count(guard) for guard in (*old_guards, target)) != 1:
        raise SystemExit(f"Unexpected Ascend version guard in {path}")
    for guard in old_guards:
        if guard in source:
            path.write_text(source.replace(guard, target))
            break
PY
