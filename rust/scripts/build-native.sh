#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

set -euo pipefail
root=$(cd "$(dirname "$0")/.." && pwd)
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$root/bindings/python/target}"
dest=${1:-"$CARGO_TARGET_DIR/native"}
cargo build --locked --release --manifest-path "$root/bindings/python/Cargo.toml"
mkdir -p "$dest"
tmp=$(mktemp "$dest/.omni_control.XXXXXXXX")
trap 'rm -f "$tmp"' EXIT
install -m 755 "$CARGO_TARGET_DIR/release/lib_omni_control.so" "$tmp"
mv -f "$tmp" "$dest/_omni_control.abi3.so"
(cd "$dest" && pwd)
