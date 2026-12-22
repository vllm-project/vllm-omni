#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -euo pipefail
cd "$(dirname "$0")/../../.."
case "${1:-}" in
    ""|--offline) ;;
    *) echo "Usage: $0 [--offline]" >&2; exit 2 ;;
esac
python="${VLIVE_PYTHON:-python3}"
temp="$(mktemp -d)"
trap 'rm -rf "$temp"' EXIT
"$python" - "$temp" <<'PYTHON'
import sys
from pathlib import Path

from apps.vlive.platforms.macos.build import stage_sources

stage_sources(Path(sys.argv[1]))
PYTHON
cp tests/apps/vlive/{test_python_client,test_client_duplex,test_mac_desktop}.py "$temp/"
"$python" -m pytest -o addopts='' --confcutdir=tests/apps/vlive -rs \
    tests/apps/vlive/test_server_audio.py
python="$("$python" -c 'import sys; print(sys.executable)')"
(cd "$temp" && "$python" -m pytest -o addopts='' --confcutdir=. test_python_client.py test_client_duplex.py test_mac_desktop.py -rs)
