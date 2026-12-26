#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -euo pipefail

tmp_dir=$(mktemp -d)
trap 'rm -rf "$tmp_dir"' EXIT
if ! command -v uv >/dev/null; then
  python3 -m pip install --target "$tmp_dir/uv" uv
  export PATH="$tmp_dir/uv/bin:$PATH"
fi

export VLLM_OMNI_TARGET_DEVICE=cuda
bash scripts/build_wheel.sh --python "$1" --venv-dir "$tmp_dir/venv"
python_bin="$tmp_dir/venv/bin/python"

archive_dir="$tmp_dir/source"
mkdir "$archive_dir"
git archive HEAD | tar -x -C "$archive_dir"
(
  cd "$archive_dir"
  VLLM_OMNI_VERSION_OVERRIDE=0.0.0 "$python_bin" -m build --wheel
)

shopt -s nullglob
vcs_wheels=(dist/*.whl)
archive_wheels=("$archive_dir"/dist/*.whl)
if (( ${#vcs_wheels[@]} != 1 || ${#archive_wheels[@]} != 1 )); then
  echo "Expected exactly one wheel from each of the checkout and the Git archive" >&2
  exit 1
fi

"$python_bin" -m pip install --no-deps --target "$tmp_dir/installed" "${archive_wheels[0]}"
"$python_bin" tools/check_wheel_package_data.py \
  --source-root "$archive_dir" \
  --wheel "${archive_wheels[0]}" \
  --vcs-wheel "${vcs_wheels[0]}" \
  --installed-root "$tmp_dir/installed"
