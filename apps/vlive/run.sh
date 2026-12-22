#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
set -euo pipefail
umask 077

src="$(cd "$(dirname "$0")/client" && pwd)"
build="$(cd "$src/../../.." && pwd)/.local_private/vlive"
mkdir -p "$build"
installed="${VLIVE_APP_PATH:-$HOME/Applications/vLive.app}"
bundle=org.vllm.vlive.prototype
pin="$build/apple-development.sha1"

development_ids() {
    security find-identity -v -p codesigning |
        awk '/"Apple Development: / && length($2) == 40 {print toupper($2)}' |
        sort -u
}

read_signing_pin() {
    if [[ ! -f "$pin" ]]; then
        echo "No pinned Apple Development identity. Run $0 --pin-signing first." >&2
        exit 1
    fi
    identity="$(cat "$pin")"
    [[ "$identity" =~ ^[0-9A-F]{40}$ ]] || { echo "Invalid signing pin." >&2; exit 1; }
}

require_development_id() {
    read_signing_pin
    if ! grep -Fxq "$identity" < <(development_ids); then
        echo "Pinned Apple Development identity unavailable. Build stopped." >&2
        exit 1
    fi
}

verify_vlive_signature() {
    local requirement="anchor apple generic and identifier \"$bundle\""
    read_signing_pin
    requirement+=" and certificate leaf = H\"$identity\""
    codesign --verify --strict --deep -R="$requirement" "$1"
}

case "${1:-}" in
    --pin-signing)
        if [[ -e "$pin" ]]; then
            require_development_id
            echo "Keeping the existing Apple Development identity."
            exit 0
        fi
        identity="${VLIVE_SIGN_IDENTITY:-$(development_ids)}"
        if [[ ! "$identity" =~ ^[0-9A-F]{40}$ ]] || ! grep -Fxq "$identity" < <(development_ids); then
            echo "Need one valid Apple Development identity. If multiple, set VLIVE_SIGN_IDENTITY to the full fingerprint." >&2
            exit 1
        fi
        (set -C; printf '%s\n' "$identity" > "$pin")
        echo "Pinned Apple Development identity locally."
        exit 0
        ;;
    --check-update)
        [[ $# == 2 && -d "$installed" && -d "$2" ]] || exit 2
        verify_vlive_signature "$installed"
        verify_vlive_signature "$2"
        requirement="$(codesign -dr - "$installed" 2>&1 | sed -n 's/^#* *designated => //p')"
        if [[ -z "$requirement" ]] || ! codesign --verify --strict -R="$requirement" "$2"; then
            echo "Blocked: code identity changed. Keeping installed app." >&2
            exit 1
        fi
        echo "Code identity matches. Runtime permissions still need verification."
        exit 0
        ;;
    --install)
        if [[ -e "$installed" || -L "$installed" ]]; then
            echo "Keeping existing $installed. Check a candidate with --check-update first." >&2
            exit 1
        fi
        require_development_id
        mkdir -p "$(dirname "$installed")"
        app="$installed"
        ;;
    --candidate)
        require_development_id
        destination="$(mktemp -d "$build/candidate.XXXXXXXX")"
        app="$destination/vLive.app"
        ;;
    ""|--agent)
        [[ -d "$installed" ]] || { echo "No installed vLive. Run --install first." >&2; exit 1; }
        app="$installed"
        ;;
    *) echo "Usage: $0 [--pin-signing | --candidate | --check-update candidate.app | --install | --agent]" >&2; exit 2 ;;
esac

binary="$app/Contents/MacOS/vLive"
if [[ "$app" != "$installed" || "${1:-}" == --install ]]; then
    staging="$(mktemp -d "$build/staging.XXXXXXXX")"
    trap 'rm -rf "$staging"' EXIT
    python="${VLIVE_PYTHON:-$build/venv/bin/python}"
    if [[ ! -x "$python" ]]; then
        echo "Create the vLive Python environment first. See apps/vlive/README.md." >&2
        exit 1
    fi
    "$python" "$src/../platforms/macos/build.py" "$staging" "$identity"
    mv -n "$staging/dist/vLive.app" "$app"
    [[ ! -e "$staging/dist/vLive.app" ]] || exit 1
fi

verify_vlive_signature "$app"
[[ "$(plutil -extract CFBundleIdentifier raw "$app/Contents/Info.plist")" == "$bundle" ]]
if [[ "${1:-}" == --candidate ]]; then
    echo "Signed candidate: $app"
    exit 0
fi
if [[ "${1:-}" == --install ]]; then
    echo "Installed $app. Run $0 to launch."
    exit 0
fi
if [[ "$app" == "$installed" ]]; then
    if [[ -z "${VLIVE_SOLO_PORT:-}${VLIVE_DECLARED_PORT:-}${VLIVE_STREAM_PORT:-}" ]]; then
        VLIVE_SOLO_PORT="$(defaults read "$bundle" VLIVE_SOLO_PORT 2>/dev/null || true)"
    fi
    port="${VLIVE_SOLO_PORT:-${VLIVE_DECLARED_PORT:-18602}}"
    [[ "$port" =~ ^[0-9]{1,5}$ ]] && (( 10#$port > 0 && 10#$port < 65536 )) || exit 2
    if pgrep -fx "$binary" >/dev/null; then
        echo "vLive is already running. Skipping duplicate launch." >&2
        exit 1
    fi
fi
trace="$(mktemp "$build/trace.XXXXXX")"
echo "vLive trace: $trace" >&2
if [[ "$app" == "$installed" ]]; then
    (
        for ((i=0; i<100; i++)); do
            if grep -q '"event":"idle"' "$trace"; then
                if grep -q '"input_allowed":true' "$trace"; then
                    echo "Accessibility access granted. Actual input has not been verified." >&2
                else
                    echo "Control unavailable. Check Accessibility access for this copy of vLive. Read-only chat is available separately." >&2
                fi
                exit 0
            fi
            sleep 0.1
        done
        echo "Could not read launch status. Control permissions unknown." >&2
    ) &
fi
connection_env=()
if [[ -n "${VLIVE_STREAM_PORT:-}" ]]; then
    [[ "$VLIVE_STREAM_PORT" =~ ^[0-9]{1,5}$ ]] && (( 10#$VLIVE_STREAM_PORT > 0 && 10#$VLIVE_STREAM_PORT < 65536 )) || exit 2
    connection_env+=(--env "VLIVE_STREAM_PORT=$VLIVE_STREAM_PORT")
fi
if [[ -n "${VLIVE_SOLO_PORT:-}" ]]; then
    connection_env+=(--env "VLIVE_SOLO_PORT=$VLIVE_SOLO_PORT")
fi
if [[ -n "${VLIVE_MODEL_LABEL:-}" ]]; then connection_env+=(--env "VLIVE_MODEL_LABEL=$VLIVE_MODEL_LABEL"); fi
if [[ -n "${VLIVE_DECLARED_PORT:-}" ]]; then
    connection_env+=(--env "VLIVE_DECLARED_PORT=$VLIVE_DECLARED_PORT")
fi
if [[ ${1:-} == --agent ]]; then
    channel="$(mktemp -d "$build/channel.XXXXXXXX")"
    mkfifo -m 600 "$channel/output"
    exec 3<>"$channel/output"
    cat <&3 &
    reader=$!
    trap 'kill "$reader" 2>/dev/null || true; rm -f "$channel/output"; rmdir "$channel"' EXIT
    open -nW ${connection_env[@]+"${connection_env[@]}"} --env "VLIVE_AGENT_PIPE=$channel/output" \
        --stdout "$trace" "$app"
    exit 0
fi
exec open -nW ${connection_env[@]+"${connection_env[@]}"} --stdout "$trace" "$app" --args "$@"
