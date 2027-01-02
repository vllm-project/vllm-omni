# MiniCPM-o 5.5 duplex replay and reporting

Use `replay` to check the first tool call on a running server. Use `results`
to compare previously recorded cache-off, cold and warm sessions on CPU.
Run both commands from the repository root. Neither starts a server.

## Replay one click

Use a local MiniCPM-o 5.5 duplex server with native tool calling enabled.
Install the vLLM-Omni client dependencies, including NumPy, Pillow and
websockets. Set `SERVED_MODEL` to the name exposed by the server. Supply a
reference clip and a recording of “Click the red square” lasting at most
eight seconds. Both files must be non-silent mono PCM16 WAVs.

```bash
python -m benchmarks.duplex_prefix.replay \
  --model "$SERVED_MODEL" --port 8099 --seed 13173 \
  --question click-red.wav --reference ref.wav
```

The client opens one fresh session at `ws://127.0.0.1:8099/v1/realtime`.
It resamples audio to 16 kHz, prepends two seconds of silence and sends
200 ms packets with a seeded screen once per second. It acknowledges tool
calls without interacting with the desktop.

The JSON output includes the target, the first tool name and arguments,
`first_ms` and `correct_ms`. Times start at the scheduled end of speech and
stop when the client receives the call, before it queues the event. A click
is early if it arrives before that end or before the last speech packet
finishes sending. Exit 0 requires the first call to be an on-time `click`
with integer coordinates inside the red square. A later correct click cannot
rescue an incorrect first call.

This single session measures client behavior only. It produces no scheduler
trace and cannot establish cache reuse.

## Rebuild a report without a server

Use Python 3.11–3.14. No model, GPU or third-party packages are needed.
For a worked example, extract the [redacted A100 records](https://github.com/user-attachments/files/37046936/13173-a100-6bbab351.zip)
and point the command at one run. Choose a new output directory each time.

```bash
python -m benchmarks.duplex_prefix.results \
  13173-a100-6bbab351/batch-invariant --out reports/invariant
```

The input directory must contain `manifest.json` with the workload, seed,
round count and tensor parallel size, and `raw.jsonl` with one client record
and its scheduler trace per session. The report skips warm-ups (index `-1`)
and checks each expected off/on pair against the manifest. Each cache setting
requires a distinct session ID per measured trial. Paired inputs must match
in reference audio identity and token count. The report rejects invalid counts
and inconsistent call records. The source files are left untouched.

- `summary.md` compares the second uncached session, the cold session after a
  cache reset and the warm repeat of the same input. Warm repeats include misses.
- `summary.json` contains findings, hit counts and paired cache-off minus
  cache-on deltas. Positive deltas mean the cached run took less time.
- `trials.csv` lists each measured session, its first call and token counts.

Prefill is scheduler wall time from first dispatch to the last successful
prefill reply. Timings are in milliseconds. The report gives the median and
computes p95 with at least 20 samples. Missing click times are excluded from
latency statistics. Check failures and hit counts before interpreting timings.

| Verdict | Exit | Meaning |
| --- | --- | --- |
| `PASS` | 0 | Inputs and first calls agree, checks pass and at least one repeat has verified reuse. |
| `FAIL` | 1 | The comparison failed. Inspect the findings, including missing pairs and differences in parsed arguments. |
| `NO_HIT` | 2 | Checks pass but no warm repeat reused a prefix. |

The example above gives `PASS`. Running the same command on the `default`
directory with a separate output path gives `FAIL` because six pairs differ
in click coordinates even though all clicks landed on target. These records
predate the final-packet timing fix. Offline reporting preserves the recorded
timings and cannot reconstruct missing send timestamps.

## Run both cache settings and collect scheduler traces

Use the package entry point from the repository root. It starts two dedicated
Thinker-only servers in sequence on loopback. Each accepts one session at a
time. The runner reuses the client and offline report above.

### Prepare inputs on CPU

Set `MODEL` to a trusted local MiniCPM-o 5.5 checkpoint with its tokenizer,
processor, weights and `fc_protocol.py`. Install NumPy, PyYAML and regex.
Use the same mono PCM16 WAV files on each machine. Every `--out` must be new.

```bash
export MODEL=/path/to/MiniCPM-o-5.5
python -m benchmarks.duplex_prefix --checkpoint "$MODEL" \
  --question click-red.wav --reference ref.wav --mode check-inputs
python -m benchmarks.duplex_prefix --checkpoint "$MODEL" \
  --question click-red.wav --reference ref.wav --mode prepare --gpus 0 --out runs/plan
```

`check-inputs` checks local files, indexed shards, WAV data and optional UTF-8
`--extra-instructions` (up to 12,000 characters). `prepare` also writes
`manifest.json`, `off.yaml` and `on.yaml`. These commands do not load weights,
execute checkpoint code or require CUDA. Each GPU run generates its own files.

- `--model` aliases `--checkpoint`. The fallback paths are
  `MINICPMO_5_5_MODEL_PATH` and then `MODEL_PATH`.
- Without `--question`, install espeak-ng to synthesize the instruction.
  The default reference is `assets/ref_audio_en.wav` or `assets/ref_audio_zh.wav`
  under the checkpoint. The alternate reference is a circular shift. To use
  `--alternate other.wav`, supply a different recording. Both references are
  trimmed to the shorter length.

### Run on one GPU or a TP2 pair

GPU comparison requires the Stage 0 prefix policy from
[#13173](https://github.com/vllm-project/vllm-omni/pull/13173) in the same
checkout. Preflight stops before serving if the policy is missing. Install
vLLM-Omni with GPU support, FlashAttention 2 and `nvidia-smi`. Use idle BF16
GPUs with compute capability 8.0 or newer. TP2 needs matching capabilities
and NCCL. Serving enables `--trust-remote-code` with offline Hub access.

```bash
# Check a single GPU, e.g. an A100 80 GB, without loading weights.
python -m benchmarks.duplex_prefix --checkpoint "$MODEL" --gpus 0 \
  --question click-red.wav --reference ref.wav --mode preflight --out runs/check
# One smoke round on the same card.
python -m benchmarks.duplex_prefix --checkpoint "$MODEL" --gpus 0 \
  --question click-red.wav --reference ref.wav --mode smoke --out runs/smoke
# Full comparison on a pair. Use --gpus 0 for TP1.
python -m benchmarks.duplex_prefix --checkpoint "$MODEL" --gpus 0,1 \
  --question click-red.wav --reference ref.wav --mode full --seed 13173 --out runs/full
python -m benchmarks.duplex_prefix.results runs/full --out reports/full
```

Use physical IDs or full GPU UUIDs from the existing `CUDA_VISIBLE_DEVICES`
mask. Inside the server these map in order to ranks 0 and 1. The default
`--util` per device is 0.95 for TP1 and 0.90 for TP2. Free memory at startup
does not guarantee a fit. Use `--context 4096` to reduce the default 8192.
Both arms use the same eager BF16 profile with synchronous scheduling and both
encoder caches disabled. Only `enable_prefix_caching` changes. To measure batch
invariance separately, set `VLLM_BATCH_INVARIANT=1` for the entire run.

The default smoke run scores four sessions. Full mode scores 140 sessions
(ten rounds × two arms × seven cases). Each arm first runs one unscored
warm-up. Cold starts after a cache reset on the enabled arm. Repeat opens a
new session with the same inputs. The other five cases change the reference,
tool schema, instructions or cache salt, then test a second reset. Salt
injection is local to this benchmark scheduler. Use `--order on,off` to
reverse startup order or `--rounds 20` to collect enough samples for p95.

### Inspect the trace

The client writes a session ticket before sending audio. The benchmark
scheduler matches that session's first append and writes `off/<trial>.json`
or `on/<trial>.json` after the last successful prefill reply. `common` bounds
possible reuse. A hit requires the admitted attention and recurrent blocks
to agree with the session, epoch, context digest and token count. Check
`proof == reused` and `computed + reused == prompt`. Prefill time excludes
the initial context hashing and history scan. Whole-device memory is sampled
by GPU UUID every 500 ms, including startup.

`raw.jsonl` joins each replay to its trace. The same report checks and exit
codes apply online and offline. A setup failure or missing trace stops the
run. Inspect `preflight.log` and each arm's `server.log` before retrying.
Review paths, recordings, session IDs and device identifiers before sharing
any run directory.

## CPU tests

With the repository test dependencies installed, run the following command.
The tests use synthetic audio, a loopback WebSocket with scripted replies,
simulated GPU telemetry and scheduler fixtures.

```bash
python -m pytest tests/benchmarks/test_duplex_prefix*.py -m "core_model and cpu" --run-level core_model
```
