#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

set -euo pipefail

commit=f7096899436ed16da368e23166aa175aab414acc
sha256=3def81515c8a1edbc693fc45801c425cd13fd7ad879a270feecd5806ea957af7
workdir=$(mktemp -d)
trap 'rm -rf "$workdir"' EXIT

curl -fsSL --retry 3 "https://codeload.github.com/vllm-project/vllm/tar.gz/$commit" -o "$workdir/core.tar.gz"
echo "$sha256  $workdir/core.tar.gz" | sha256sum -c -
tar -xzf "$workdir/core.tar.gz" -C "$workdir"
python3 -m pip install --no-cache-dir 'urllib3>=2.0.0' 'setuptools>=77.0.3,<81' 'setuptools-scm>=8' 'setuptools-rust>=1.9'
VLLM_TARGET_DEVICE=empty VLLM_VERSION_OVERRIDE=0.36.0rc1.dev902 TORCH_DEVICE_BACKEND_AUTOLOAD=0 CARGO_NET_OFFLINE=true \
    python3 -m pip install --no-cache-dir --no-build-isolation --no-deps "$workdir/vllm-$commit"

python3 - <<'PY'
from importlib.util import find_spec
from pathlib import Path

spec = find_spec("vllm_ascend")
if spec is None or spec.origin is None:
    raise SystemExit("vllm_ascend is not installed")
ascend = Path(spec.origin).parent

# vllm-ascend:v0.36.0 already routes non-0.36.0 versions (including
# 0.36.0rc1.dev902) through its vLLM main lane, but predates two upstream
# vLLM main changes present in f709689943:
# 1. vLLM #77520 moved ec_connector.example_connector to example.connector
#    (imported unconditionally during platform patch startup).
ec_path = ascend / "patch/platform/patch_example_connector.py"
ec_source = ec_path.read_text()
ec_old = "vllm.distributed.ec_transfer.ec_connector.example_connector"
ec_new = "vllm.distributed.ec_transfer.ec_connector.example.connector"
if ec_new not in ec_source:
    if ec_old not in ec_source:
        raise SystemExit(f"Unexpected Ascend EC example connector import in {ec_path}")
    ec_path.write_text(ec_source.replace(ec_old, ec_new))

# 2. vLLM d5f8dfa7 replaced upstream.get_aux_output_connector with
#    upstream.attach_aux_output_connector(self) in GPUModelRunner.
mr_path = ascend / "patch/worker/patch_model_runner.py"
mr_source = mr_path.read_text()
aux_old = (
    "        if self.vllm_config.aux_output_config.enabled:\n"
    "            if self.aux_output_connector is None:\n"
    "                self.aux_output_connector = upstream.get_aux_output_connector(  # type: ignore[call-arg]\n"
    "                    self.model, self.vllm_config\n"
    "                )\n"
    "            self.aux_output_connector.initialize_output_storage(kv_cache_config)"
)
aux_new = (
    "        if (connector := upstream.attach_aux_output_connector(self)) is not None:\n"
    "            connector.initialize_output_storage(kv_cache_config)"
)
if "upstream.attach_aux_output_connector(self)" not in mr_source:
    if mr_source.count(aux_old) != 1:
        raise SystemExit(f"Unexpected Ascend aux output connector hook in {mr_path}")
    mr_path.write_text(mr_source.replace(aux_old, aux_new))
PY
