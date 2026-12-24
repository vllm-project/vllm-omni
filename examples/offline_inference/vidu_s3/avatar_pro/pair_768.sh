#!/usr/bin/env bash
set -euo pipefail

output="${1:?Use a fresh absolute output directory}"
frames="${2:-241}"
repeats="${3:-2}"
candidate="${4:-VIDU_PRO_OVERLAP_ROUTER_PACK=1}"
arm="${5:-pair}"
[[ "$output" == /* && ! -e "$output" && "$candidate" =~ ^VIDU_PRO_[A-Z0-9_]+=1(,VIDU_PRO_[A-Z0-9_]+=1)*$ ]] || exit 2
IFS=, read -r -a candidates <<< "$candidate"
[[ "$frames" =~ ^[1-9][0-9]{1,2}$ && "$repeats" =~ ^[2-4]$ ]] || exit 2
[[ "$arm" == pair || "$arm" == baseline || "$arm" == candidate ]] || exit 2
repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../../.." && pwd)"
root="$(dirname -- "$repo")"
workspace="$(dirname -- "$root")"
device_ids="$(python3 -c 'from pathlib import Path; print(",".join(map(str,sorted(int(p.name[7:]) for p in Path("/dev").glob("davinci[0-9]*") if p.name[7:].isdigit())[:8])))')"
cd "$repo"
export VIDU_RUNTIME_ROOT="${VIDU_RUNTIME_ROOT:-/tmp/vidu-refiner-comm-runtime}"
export VIDU_PRO_RECIPROCAL_SEED=1 VIDU_PRO_FUSED_ROUTE_MAP=1 VIDU_PRO_SHARED_FC1_QUANT=1
export VIDU_PRO_FULL_ROW_COMBINE=1 VIDU_PRO_SPATIAL_HISTORY=1 VIDU_PRO_STATIC_WINDOW=1
export VIDU_PRO_BSND_ATTENTION=1 VIDU_PRO_VIDEO_TILED_ROPE=1 VIDU_PRO_PACK_FC2=1
export VIDU_PRO_PACK_BEFORE_GATHER=1 VIDU_PRO_TRANSPOSED_EXPERTS=1 VIDU_PRO_UNROLLED_COMBINE=1
export VIDU_PRO_FUSED_RMS=1 VIDU_PRO_PACK_COMPARE=0 VIDU_PRO_CAPTION_PREPASS=sliced
export VIDU_PRO_FUSED_AUDIO_RMS=1 VIDU_PRO_CACHE_POSITIONS=1 VIDU_PRO_ASYNC_REFINE_NOISE=1
export VIDU_PRO_384_PACKED_RGB=1 VIDU_PRO_ASYNC_BACKBONE_NOISE=1 VIDU_PRO_EQUAL_EXCHANGE=1
export VIDU_PRO_STREAM_CLOCK=0 VIDU_PRO_TRACE_TENSORS=0 VIDU_PRO_TRACE_TEXT=0 VIDU_PRO_384_VAE_TRIM=0
if [[ "${VIDU_PRO_ENCODER_DIAGNOSTIC:-0}" == 1 ]]; then
  export VIDU_PRO_TRACE_TENSORS=1 VIDU_PRO_TRACE_TEXT=1
elif [[ "${VIDU_PRO_ENCODER_DIAGNOSTIC:-0}" == 2 ]]; then
  export VIDU_PRO_TRACE_TEXT=1
fi
if [[ "$arm" == pair ]]; then
  export VIDU_RUN_TIMEOUT="${VIDU_RUN_TIMEOUT:-242s}" VIDU_REQUEST_TIMEOUT="${VIDU_REQUEST_TIMEOUT:-140}"
else
  export VIDU_RUN_TIMEOUT="${VIDU_RUN_TIMEOUT:-420s}" VIDU_REQUEST_TIMEOUT="${VIDU_REQUEST_TIMEOUT:-235}"
fi
for flag in "${candidates[@]}"; do
  export "${flag%%=*}=0"
done

trial=(python3 examples/offline_inference/vidu_s3/avatar_pro/inferrsi_trial.py)
flags=(--frames "$frames" --resolution 512 --repeats "$repeats" --pro-expert-matmul
  --pro-fused-linear --pro-fused-combine --pro-native-routes --reuse-history)
checks=(--require-trial-check check.repeatable)
if [[ "$frames" == 721 ]]; then
  flags+=(--reference "$root/reports/vidu_avatar_pro_realtime_20261215/runs/721-gmm/r02")
  checks+=(--require-trial-check check.reference)
elif [[ "$frames" == 241 ]]; then
  flags+=(--reference "$root/reports/vidu_avatar_pro_768_iteration_20261218/euler-tail-pair-241/20261218T104105Z-e5c74f7237/baseline/trial-001/media/r02")
  checks+=(--require-trial-check check.reference)
fi
if [[ "$arm" != pair ]]; then
  mkdir -p -- "$output"
  if [[ "$arm" == candidate ]]; then export "${candidates[@]}"; fi
  exec "${trial[@]}" trial "$output/result.json" "${flags[@]}"
fi
printf -v trial_command '%q ' "${trial[@]}"
printf -v trial_flags ' %q' "${flags[@]}"
printf -v candidate_flags '%q ' "${candidates[@]}"
exec timeout -k 15s 550s bash "$root/reports/vidu_avatar_mini_910b2c/runtime/vidu-avatar-env.sh" \
  "$workspace/.venvs/inferrsi-vidu-realtime/bin/inferrsi" run --repo . --repo-type vllm_omni --backend ascend \
  --device-ids "$device_ids" --device-model 910B2C --python /opt/vllm-v032/bin/python \
  --scenario external_benchmark --mode config --agent manual --executor local \
  --baseline-command "${trial_command}trial {result}${trial_flags}" \
  --candidate-command "env ${candidate_flags}${trial_command}trial {result}${trial_flags}" \
  --validation-command "${trial_command}validate" --metric-key media_p95_ms "${checks[@]}" \
  --metric-unit ms --comparison-scope external_command --direction minimize --repetitions 1 \
  --min-improvement-pct 0.01 --max-minutes 8.8 --workload-id "vidu-pro-${frames}f-768x1376" \
  --model "$workspace/models/Vidu-S3-Avatar-Pro" --output-dir "$output"
