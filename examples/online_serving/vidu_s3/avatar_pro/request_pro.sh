#!/usr/bin/env bash
set -euo pipefail

here="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
repo="$(cd -- "$here/../../../.." && pwd)"
root="$(dirname -- "$repo")"
cd "$repo"
exec env VIDU_RUNTIME_ROOT="${VIDU_RUNTIME_ROOT:-/tmp/vidu-refiner-comm-runtime}" \
  bash "$root/reports/vidu_avatar_mini_910b2c/runtime/vidu-avatar-env.sh" \
  "${VIDU_PYTHON:-/opt/vllm-v032/bin/python}" -u "$here/send_request.py" "$@"
