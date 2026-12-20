#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

set -euo pipefail
cd "$(dirname "$0")/../.."
manifest=rust/python/Cargo.toml
cargo fmt --manifest-path "$manifest" -- --check
cargo clippy --locked --manifest-path "$manifest" --all-targets -- -D warnings
native=$(rust/scripts/build-native.sh)
export PYTHONPATH="$native:$PWD${PYTHONPATH:+:$PYTHONPATH}"
unset OMNI_CONTROL_BACKEND OMNI_WIRE_BACKEND
python3 -m pytest -q -c /dev/null --rootdir=. rust/python/tests
if [[ "${1:-}" == --integration ]]; then
    for control in python rust; do
        for wire in python rust; do
            echo "OMNI_CONTROL_BACKEND=$control OMNI_WIRE_BACKEND=$wire"
            OMNI_CONTROL_BACKEND="$control" OMNI_WIRE_BACKEND="$wire" \
                python3 -m pytest -q -o addopts= tests/engine/test_orchestrator*.py \
                tests/engine/test_duplex_orchestrator.py tests/distributed/omni_coordinator \
                rust/python/integration
        done
    done
fi
