#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -euo pipefail

wheel=$1
tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT

uv pip install --no-deps --target "$tmp_dir/installed" "$wheel"
python3 tools/check_wheel_package_data.py \
  --source-root . --wheel "$wheel" --installed-root "$tmp_dir/installed"

if [[ "${VLLM_OMNI_TARGET_DEVICE:-cuda}" == xpu ]]; then
  exit 0
fi

archive_dir="$tmp_dir/source"
mkdir "$archive_dir"
git archive HEAD | tar -x -C "$archive_dir"
(
  cd "$archive_dir"
  VLLM_OMNI_VERSION_OVERRIDE=0.0.0 python3 -m build --wheel
)

shopt -s nullglob
archive_wheels=("$archive_dir"/dist/*.whl)
if (( ${#archive_wheels[@]} != 1 )); then
  echo "Expected exactly one wheel from the Git archive" >&2
  exit 1
fi
uv pip install --no-deps --target "$tmp_dir/archive-installed" "${archive_wheels[0]}"
python3 tools/check_wheel_package_data.py \
  --source-root "$archive_dir" --wheel "${archive_wheels[0]}" \
  --vcs-wheel "$wheel" --installed-root "$tmp_dir/archive-installed"
