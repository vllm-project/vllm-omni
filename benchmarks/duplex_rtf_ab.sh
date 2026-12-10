#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
#
# C1/C8 duplex RTF A/B for the MiniCPM-o 4.5 streaming profiles.
#
# Runs the same Seed-TTS workload against two server arms and prints the
# audio RTF, TTFA and WER columns side by side. The two arms differ only in
# the switches named in ARM_ENV; everything else (checkpoint, deploy config,
# request pool, concurrency) is identical, so a delta belongs to the switch.
#
# Usage:
#   ARM_ENV="duplex_vision_direct_jpeg" ./benchmarks/duplex_rtf_ab.sh
#   ARM_ENV="hift_upsample_tf32" CONCURRENCIES="1 8" ./benchmarks/duplex_rtf_ab.sh
#
# Requirements: a running target host with the vLLM-Omni wheel installed, the
# Seed-TTS eval dataset, and start/stop commands for each arm in
# SERVE_CMD_ON / SERVE_CMD_OFF (the profile YAMLs you are comparing).
set -euo pipefail

MODEL="${MODEL:-openbmb/MiniCPM-o-4_5}"
CONCURRENCIES="${CONCURRENCIES:-1 8}"
NUM_PROMPTS="${NUM_PROMPTS:-66}"
SEED_TTS_ROOT="${SEED_TTS_ROOT:-}"
BACKEND="${BACKEND:-openai-realtime-duplex}"
PORT="${PORT:-8091}"
OUT_DIR="${OUT_DIR:-duplex_rtf_ab_$(date +%Y%m%d_%H%M%S)}"
ARM_ENV="${ARM_ENV:-duplex_vision_direct_jpeg}"

# Each arm is a pair of commands: bring the profile up, then shut it down.
# Defaults target the shipped duplex profile with the switch toggled through
# an overlay; override them for your own layout.
SERVE_CMD_ON="${SERVE_CMD_ON:-}"
SERVE_CMD_OFF="${SERVE_CMD_OFF:-}"

if [[ -z "$SERVE_CMD_ON" || -z "$SERVE_CMD_OFF" ]]; then
  echo "Set SERVE_CMD_ON and SERVE_CMD_OFF to the commands that start and stop each arm." >&2
  echo "They are invoked as: SERVE_CMD_ON on | SERVE_CMD_OFF on, and likewise for off." >&2
  exit 2
fi

mkdir -p "$OUT_DIR"

wait_ready() {
  for _ in $(seq 1 120); do
    if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
      return 0
    fi
    sleep 5
  done
  echo "server did not become ready on port ${PORT}" >&2
  return 1
}

run_arm() {
  local arm="$1" conc="$2"
  local json="${OUT_DIR}/rtf_${arm}_c${conc}.json"
  echo "== arm=${arm} concurrency=${conc} =="
  vllm bench serve \
    --backend "$BACKEND" \
    --model "$MODEL" \
    --port "$PORT" \
    --dataset-name seed-tts \
    --seed-tts-locale en \
    ${SEED_TTS_ROOT:+--seed-tts-root "$SEED_TTS_ROOT"} \
    --num-prompts "$NUM_PROMPTS" \
    --max-concurrency "$conc" \
    --percentile-metrics ttft,tpot,itl,e2el,audio_ttfp,audio_rtf \
    --seed-tts-wer-eval \
    --save-result \
    --result-filename "$json" \
    2>&1 | tee "${OUT_DIR}/rtf_${arm}_c${conc}.log"
}

echo "arms differ only in: ${ARM_ENV}" | tee "${OUT_DIR}/README.txt"
echo "output: ${OUT_DIR}" | tee -a "${OUT_DIR}/README.txt"

for arm in off on; do
  # shellcheck disable=SC2086
  env "${ARM_ENV}=0" bash -c "$SERVE_CMD_ON $arm"
  wait_ready
  for conc in $CONCURRENCIES; do
    run_arm "$arm" "$conc"
  done
  bash -c "$SERVE_CMD_OFF $arm"
done

python - "$OUT_DIR" "$CONCURRENCIES" <<'PY'
import json
import sys
from pathlib import Path

out_dir, concurrency = Path(sys.argv[1]), sys.argv[2].split()
rows = []
for conc in concurrency:
    entry = {"concurrency": conc}
    for arm in ("off", "on"):
        path = out_dir / f"rtf_{arm}_c{conc}.json"
        if not path.exists():
            entry[arm] = None
            continue
        data = json.loads(path.read_text())
        entry[arm] = {
            "rtf_mean": data.get("mean_audio_rtf"),
            "ttfa_p50": data.get("p50_audio_ttfp_ms"),
            "wer": data.get("wer"),
            "sim": data.get("sim"),
        }
    rows.append(entry)

print(f"{'C':>3} {'arm':>4} {'RTF':>8} {'TTFA p50 ms':>12} {'WER':>7}")
for entry in rows:
    for arm in ("off", "on"):
        value = entry[arm]
        if value is None:
            print(f"{entry['concurrency']:>3} {arm:>4} {'n/a':>8}")
            continue
        rtf = value["rtf_mean"]
        ttfa = value["ttfa_p50"]
        wer = value["wer"]
        print(
            f"{entry['concurrency']:>3} {arm:>4} "
            f"{(f'{rtf:.4f}' if rtf is not None else 'n/a'):>8} "
            f"{(f'{ttfa:.1f}' if ttfa is not None else 'n/a'):>12} "
            f"{(f'{wer:.4f}' if wer is not None else 'n/a'):>7}"
        )
    off, on = entry["off"], entry["on"]
    if off and on and off["rtf_mean"] and on["rtf_mean"]:
        delta = 100 * (on["rtf_mean"] - off["rtf_mean"]) / off["rtf_mean"]
        print(f"{'':>3} {'Δ':>4} {f'{delta:+.1f}%':>8}")
PY
