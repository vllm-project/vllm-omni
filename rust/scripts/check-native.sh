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
# A missing or unloadable build must fail even if pytest would skip optional cases.
python3 -c 'import _omni_control'
# Skip the parent tests/conftest.py bootstrap in the lightweight CPU job.
python3 -m pytest -q --confcutdir=tests/rust -o addopts= tests/rust/bindings
if [[ "${1:-}" == --integration ]]; then
    for control in python rust; do
        for wire in python rust; do
            echo "OMNI_CONTROL_BACKEND=$control OMNI_WIRE_BACKEND=$wire"
            OMNI_CONTROL_BACKEND="$control" OMNI_WIRE_BACKEND="$wire" \
                python3 -m pytest -q -o addopts= tests/engine/test_orchestrator*.py \
                tests/engine/test_duplex_orchestrator.py tests/distributed/omni_coordinator \
                tests/engine/test_stage_pool_send_rollback.py \
                tests/rust/integration tests/rust/equivalence
        done
    done
fi
