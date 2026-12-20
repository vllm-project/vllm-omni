#!/usr/bin/env bash
set -euo pipefail

output="${1:?Usage: bash compare_single_card.sh /absolute/output /absolute/reference/request [frames] [candidate options]}"
reference="${2:?Provide a reference request directory containing both MP4 files}"
frames="${3:-61}"
if [ "$#" -ge 3 ]; then shift 3; else shift 2; fi
case "$output" in /*) ;; *) exit 2 ;; esac
case "$reference" in /*) ;; *) exit 2 ;; esac
test -f "$reference/avatar.mp4" && test -f "$reference/first-playable.mp4"
export VIDU_CARD="${VIDU_CARD:-0}"
case "$VIDU_CARD" in 0|1|2|3|4|5|6|7) ;; *) exit 2 ;; esac

repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
root="$(dirname -- "$repo")"
cd "$repo"
export VIDU_RUNTIME_ROOT="${VIDU_RUNTIME_ROOT:-/tmp/vidu-refiner-comm-runtime}"
export ASCEND_RT_VISIBLE_DEVICES="$VIDU_CARD"
runtime="$root/reports/vidu_avatar_mini_910b2c/runtime/vidu-avatar-env.sh"
npu_table="$(bash "$runtime" npu-smi info -m)"
smi_card="$(awk -v id="$VIDU_CARD" '$3==id && $4=="Ascend" && $5=="910B2C" {print $1}' <<< "$npu_table")"
[[ "$smi_card" =~ ^[0-9]+$ ]]

trial=examples/offline_inference/vidu_s3/avatar_mini/inferrsi_trial.py
to_command() {
  python3 -c 'import shlex,sys; print(shlex.join(sys.argv[1:]))' "$@"
}
args=(--frames "$frames" --timeout "${VIDU_TRIAL_TIMEOUT:-220s}" --request-timeout "${VIDU_REQUEST_TIMEOUT:-90}"
  --case "${VIDU_TRIAL_CASE:-smoke}" --resolution "${VIDU_TRIAL_RESOLUTION:-512}")
quality=()
gate=check.exact
if [[ "${VIDU_QUALITY_SCREEN:-0}" == 1 ]]; then
  quality=(--quality-screen)
  gate=check.quality_screen
fi
args+=("${quality[@]}")
baseline="$(to_command python3 "$trial" trial '{result}' "$reference" "${args[@]}" --profile "${VIDU_BASE_PROFILE:-baseline}")"
candidate="$(to_command python3 "$trial" trial '{result}' "$reference" "${args[@]}" --profile "${VIDU_CANDIDATE_PROFILE:-balanced}" "$@")"
validation="$(to_command python3 "$trial" validate "$reference" "${quality[@]}")"
exec bash "$runtime" "${VIDU_INFERRSI_PYTHON:-$root/.venvs/inferrsi-vidu-realtime/bin/python}" \
  -m inferrsi run --repo . --repo-type vllm_omni --backend ascend \
  --device-ids "$smi_card" --device-model 910B2C --python "${VIDU_PYTHON:-/opt/vllm-v032/bin/python}" \
  --baseline-command "$baseline" --candidate-command "$candidate" --validation-command "$validation" \
  --metric-key media_p95_ms --metric-unit ms --require-trial-check "$gate" \
  --repetitions "${VIDU_REPETITIONS:-1}" --max-minutes "${VIDU_MAX_MINUTES:-8}" --output-dir "$output"
