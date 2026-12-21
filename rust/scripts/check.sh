#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

set -euo pipefail
cd "$(dirname "$0")/.."
unset OMNI_COMPARE_HEAD
if [[ "${1:-}" == --offline ]]; then export CARGO_NET_OFFLINE=true; fi
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$PWD/target}"
cargo fmt --all -- --check
cargo clippy --locked --workspace --all-features --all-targets -- -D warnings
# The shadow tool enables replay transitively in workspace builds.
cargo test --locked -p omni-orchestrator --no-default-features --test native_runtime
core=$(cargo tree --locked --edges normal --prefix none -p omni-orchestrator --no-default-features)
if grep -E '^(omni-wire-schema|serde|serde_json) ' <<<"$core"; then
    echo "Replay dependency reached the default orchestrator" >&2
    exit 1
fi
cargo test --locked --workspace --all-features
cargo check --locked -p omni-coordinator --no-default-features
tree=$(cargo tree --locked --edges normal --prefix none -p omni-orchestrator -p omni-wire-schema -p omni-shadow)
if grep -E '^(pyo3|tokio|zmq|zeromq)(-| )' <<<"$tree"; then
    echo "Unexpected runtime dependency in orchestration, schema or shadow" >&2
    exit 1
fi
echo "PASS core dependency boundary"
cargo build --locked --workspace --all-features --bins --examples
python3 tests/check_replay.py "$CARGO_TARGET_DIR/debug/omni-replay"
python3 -m unittest discover -s tests/shadow -v
python3 -m unittest discover -s tests/inference -v
shopt -s nullglob
traces=(tests/compat/fixtures/*.trace.json)
if (("${#traces[@]}" == 0)); then echo "Missing replay fixtures" >&2; exit 1; fi
for trace in "${traces[@]}"; do
    "$CARGO_TARGET_DIR/debug/omni-replay" "$trace"
done
if [[ "${1:-}" == --offline ]]; then
    echo "Offline checks only. Reference regeneration and live ZMQ interoperability skipped."
    exit 0
fi
shadow_check=(python3 tests/shadow/check_differential.py "$CARGO_TARGET_DIR/debug/omni-shadow" "$CARGO_TARGET_DIR/debug/omni-replay")
if [[ "${1:-}" != --head-only ]]; then
    : "${OMNI_SRC:?Set OMNI_SRC to the pinned vllm-omni checkout or use --offline}"
    python3 tests/compat/gen_traces.py --check
    python3 tests/check_interleavings.py "$CARGO_TARGET_DIR/debug/omni-replay"
    OMNI_COMPAT_RUST=1 \
    OMNI_COMPAT_CODEC_CMD="\"$CARGO_TARGET_DIR/debug/examples/codec\"" \
    OMNI_COMPAT_REPLAY_CMD="\"$CARGO_TARGET_DIR/debug/omni-replay\"" \
        python3 -m unittest discover -s tests/compat -v
    cargo test --locked -p omni-coordinator --features client --test python_interop -- --ignored --nocapture
    python3 tests/shadow/check_subscribers.py "$CARGO_TARGET_DIR/debug/examples/coord_subscriber"
    "${shadow_check[@]}"
fi
OMNI_COMPARE_HEAD=1 OMNI_SRC="$PWD/.." python3 tests/compat/gen_traces.py --check
OMNI_COMPARE_HEAD=1 OMNI_SRC="$PWD/.." "${shadow_check[@]}"
