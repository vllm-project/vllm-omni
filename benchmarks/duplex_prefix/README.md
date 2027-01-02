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

## CPU tests

With the repository test dependencies installed, run the following command.
The tests use synthetic audio and a loopback WebSocket with scripted replies.

```bash
python -m pytest tests/benchmarks/test_duplex_prefix.py -m "core_model and cpu" --run-level core_model
```
