# MiniCPM-o 5.5 on Ascend 910B2

This recipe records opt-in deployments for the **pinned** [#13183 integration](https://github.com/vllm-project/vllm-omni/commit/ecc3fd7fcfbda1537a4d70f7067c10e4a5294e31).
That revision provides the Turn pipeline and duplex graph APIs used here.
The standalone duplex profiles on main have different interfaces. Keep the
experiment in a separate worktree. Applying these patches to main or a moving
PR head is unsupported.

| Profile | Thinker TP2 groups | Talker devices | Code2Wav devices | Flow steps |
| --- | --- | --- | --- | --- |
| [Turn](turn.yaml) | 0–1, 2–3 | 0, 2, 4, 5 | 1, 3, 4, 5 | 5 |
| [Duplex](duplex.yaml) | 0–1, 2–3, 4–5 | 0, 2, 4 | 1, 3, 5 | 4 |

The following overlays inherit the base profiles. Keep the YAML files together.

| Overlay | Cards | Changes |
| --- | --- | --- |
| [Turn Ngram](turn-ngram.yaml) | 6 | Seven Thinker draft tokens, asynchronous single-frame Talker, four Flow steps |
| [Turn Ngram with three TP2 groups](turn-ngram-7.yaml) | 7 | Thinker on 0–5, Talker on 0, 2, 4, 6 and Code2Wav on 1, 3, 5, 6 |
| [Duplex with four admissions](duplex-admit4.yaml) | 6 | Admit up to four prefills at a time |

Use one profile at a time. All use BF16 Thinker weights and FP16 Flow.
The reduced step counts and Turn's 50-frame Flow reference limit can affect
quality. The tested configuration used 64 GiB per card.

## Prepare an isolated checkout

Run from the root of the checkout containing this recipe. Use a fresh
destination and a separate Python environment for the integration. The
second diff takes just the Thinker factory and its hybrid state from
[#13228](https://github.com/vllm-project/vllm-omni/pull/13228). This avoids
replacing the pinned Turn-aware vocoder with the standalone duplex backend.

```bash
set -eo pipefail
recipe="$PWD/recipes/OpenBMB/MiniCPM-o-5_5-910B2"
integration="$PWD/../omni-910b2"
upstream=https://github.com/vllm-project/vllm-omni.git
pin=ecc3fd7fcfbda1537a4d70f7067c10e4a5294e31
base=0dc6a036345380399b084dc8426204c5010ec591
state=f162ec180c45d09d3d40e8501721370d1093edfd
git fetch --no-tags "$upstream" "$pin" "$base" "$state"
git worktree add --detach "$integration" "$pin"
git -C "$integration" apply --check "$recipe/910b2.patch"
git -C "$integration" apply "$recipe/910b2.patch"
git diff -U1 "$base" "$state" -- \
  vllm_omni/model_executor/models/minicpmo_5_5/thinker.py \
  vllm_omni/platforms/npu/models/minicpmo_5_5_model_state.py |
  git -C "$integration" apply --whitespace=error
```

The integration used vLLM 0.36.0 with [MiniCPM-o 5.5 support](https://github.com/vllm-project/vllm/pull/76852),
vLLM-Ascend `3f7a35b5c`, CANN 9.3.0.P036, torch 2.13.0, torch-npu
2.13.0.post1+dev20261216 and Transformers 5.19.0. Use the 5.5 checkpoint
at `8d2d82f96122084356403e848b010217b9f2b30d`.

Speech requires an external NPU port of minicpmo-utils 2.0.2 with Step-Audio2
device placement, NPU autocast and reference WAV loading. In a **private copy**
of that port, set `UTILS_SRC` to the directory containing both `stepaudio2/`
and the bundled `s3tokenizer/`. The separate [S3 patch](s3-mask.patch) passes
the current feature width into the three non-padding masks so capture avoids
a host read of the maximum length. Preserve the checkpoint's FSQ codebook.

```bash
patch --dry-run -d "$UTILS_SRC" -p1 < "$recipe/s3-mask.patch"
patch -d "$UTILS_SRC" -p1 < "$recipe/s3-mask.patch"
cd "$integration"
export PYTHONPATH="$integration:$UTILS_SRC${PYTHONPATH:+:$PYTHONPATH}"
export VLLM_TARGET_DEVICE=npu VLLM_OMNI_TARGET_DEVICE=npu
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=4
```

## Validate and serve

Expose the reserved cards as consecutive logical IDs starting at 0. Use a vllm-omni CLI
installed for this integration. Set `MODEL_PATH` to the local checkpoint and
select a YAML filename without its extension as `profile`. The session
mode comes from the first part of the filename.

```bash
python -m pytest -o addopts= -q --run-level core_model -m 'not cuda' \
  tests/engine/test_scheduler_ngram_adapter.py \
  tests/core/sched/test_pd_phase_rotation.py \
  tests/model_executor/models/minicpmo_4_5/test_streaming_audio_batch.py \
  tests/model_executor/models/minicpmo_5_5

profile=turn-ngram
export VLLM_OMNI_MINICPMO_5_5_SESSION_MODE="${profile%%-*}"
vllm-omni serve "$MODEL_PATH" --omni --trust-remote-code \
  --host 127.0.0.1 --port 24385 --deploy-config "$recipe/$profile.yaml" \
  --parallel-stage-init --stage-init-timeout 1600 --init-timeout 1850
```

The [source patch](910b2.patch) reuses the pinned vocoder's shared graph pool
and the NPU exact-shape runner. It bounds causal Flow at 12 graphs and HiFT
at 24. Variable final Flow chunks stay eager. Streaming audio capture uses
the NPU runtime settings context to restore the internal format option.
Duplex keeps each session in one replica group and permits twelve consecutive
decode steps during contention. The scheduler regression also covers normal
single-step rotation on 4.5 and on CUDA.

The Turn overlays reuse the existing Ascend scheduler Ngram proposer.
The patch enables it for MiniCPM-o 5.5 on the NPU Turn Thinker only.
Keep that stage synchronous. The Talker uses asynchronous scheduling
with no speculative configuration. Its sampling temperature is 0.55.

## Workload and measurement boundaries

- Turn used the 1,088 English Seed-TTS rows in file order, one streaming
  chat request per row, concurrency 64, reference WAV and transcript, the
  Seed-TTS verbatim system prompt, TTS template enabled, thinking disabled,
  temperature 0 and seed 42. Warm-up used rows 0–3, 1000–1031, then 0–191.
  Compute each RTF from request send through the last audio chunk divided by
  emitted audio duration, including queueing.
- Duplex used the 120 PR_correction IDs from the repository's
  [Omni-DuplexEval list](../../../tests/dfx/perf/tests/test_minicpmo_4_5_omni_duplex_eval.json)
  at concurrency 16, real-time pacing, 1 fps, question mix, unit receipts
  and `assets/ref_audio_en.wav`. Warm up IDs 73 and 88 and the first 16 sessions.
  Use response aggregation and `mean_duplex_client_rtf` from client append to
  last received audio. Check input receipts and the latency tail separately.
- Warm-up rows overlap the measured sets. These YAML files are snapshots
  from that experiment. The packaged patch scopes the scheduling change
  to NPU 5.5, uses the shared runtime settings helper and uses the PR's
  model-state hook. The original full runs predate those packaging changes.

### Overlay experiments

With the `duplex-admit4` server running, use a second shell in the
integration environment. Set `MODEL_PATH` as above and `EVAL_JSONL` to a
local manifest of the 120 IDs in the same order with accessible media.
After warm-up, run the following measurement. The shared instruction can
affect both correction accuracy and response length.

```bash
duplex_args=(
  --extra-body '{"unit_receipts":true,"temperature":0.0,"ls_speak_threshold":0.3}'
  --duplex-eval-instructions "Streaming Omni Conversation. Look closely at the video and listen to the speaker. Check their description against the visible details. If anything is incorrect, politely correct it with the specific visual evidence. Respond in one short, natural sentence."
)
out=$(mktemp -d)
vllm-omni bench serve --omni --backend openai-realtime-duplex \
  --model "$MODEL_PATH" --trust-remote-code --host 127.0.0.1 --port 24385 \
  --endpoint /v1/realtime --dataset-name omni-duplex-eval --dataset-path "$EVAL_JSONL" \
  --max-concurrency 16 --num-prompts 120 --num-warmups 0 --disable-shuffle \
  --ready-check-timeout-sec 0 --duplex-eval-ref-audio "$MODEL_PATH/assets/ref_audio_en.wav" \
  --duplex-eval-fps 1 --duplex-eval-split PR_correction --duplex-eval-mix question \
  --duplex-eval-response-root "$out/responses" "${duplex_args[@]}" \
  --duplex-metric-aggregation response --omni-request-timeout-s 900 \
  --percentile-metrics ttft,audio_ttfp,audio_rtf,e2el,audio_duration \
  --metric-percentiles 50,95,99 --save-result --save-detailed \
  --result-dir "$out" --result-filename results.json
```

The overlays describe experiments on the pinned integration. Compare complete
runs with identical request settings, and report the number of cards. Measure
inter-chunk latency across consecutive audio packets within each response.
Include the final packet and exclude gaps between requests. Check this
alongside first text and first audio latency, word error rate and speaker
similarity. For duplex, measure correction accuracy and input receipts as well.
