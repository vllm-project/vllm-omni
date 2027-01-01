# MiniCPM-o 5.5 duplex prefix reuse

Compare the first tool call in fresh sessions with prefix caching off, cold and warm.
The driver starts two local Thinker servers in sequence and replays a spoken
“Click the red square” instruction over the same 1 FPS screens. It returns a
simulated tool result and never interacts with the desktop.

## Run from the repository root

Use an environment with vLLM, vLLM-Omni and the MiniCPM-o 5.5 model modules
installed, plus NumPy, Pillow, PyYAML, websockets and nvidia-smi. Use a trusted
local checkpoint including the tokenizer, processor, weights and `fc_protocol.py`.
The servers use `--trust-remote-code`, offline Hub access and loopback only.

```bash
python -m benchmarks.duplex_prefix --checkpoint /path/to/model --gpus 0,1 --mode full
```

- Use `--gpus 0` for one GPU (e.g. an A100 80 GB), or two IDs on one host
  for TP2. Use IDs from the existing CUDA visibility mask. Both configurations
  require BF16 and FlashAttention 2. TP2 also requires NCCL. Check memory fit
  on the target hardware. The initial free-memory check cannot predict final fit.
- `--checkpoint` also accepts `--model` as an alias. If omitted, the driver
  reads `MINICPMO_5_5_MODEL_PATH` followed by `MODEL_PATH`.
- For reproducible runs across machines, pass `--question click-red.wav`,
  `--reference ref.wav` and `--seed 13173`. Use mono PCM16 WAVs. Otherwise install
  espeak-ng to synthesize the question once. The reference defaults to
  `assets/ref_audio_en.wav` or `assets/ref_audio_zh.wav` in the checkpoint.
  The alternate reference uses a circular shift unless supplied with
  `--alternate other.wav`. A supplied pair is trimmed to the shorter length.
- `--mode check-inputs` checks local files, shard references and audio on CPU.
  `--mode preflight` additionally checks device placement, dependencies, profiles
  and available memory. Neither mode loads weights.
- The default `smoke` mode runs four scored sessions. Full mode runs ten rounds
  of seven cases per arm plus one unscored warm-up per arm. Set `--order on,off`
  to reverse startup order. Set `--rounds 20` for p95.

## Protocol and results

The process-local pipeline selects a synchronous measuring scheduler for one
BF16 eager Thinker session. Use a dedicated server with no other clients.
Both arms disable reference-embedding and silent encoder caches.
Only the prefix cache flag changes between profiles. The driver
sends 200 ms PCM packets with two seconds of initial silence. Each round uses
the same recording, reference, tool schema and screen seed for its matched
comparison. The target is a square in 0–1000 coordinates.

- **Off** uses the second uncached session to match the warm session's position.
  The first uncached session also participates in correctness checks.
- **Cold** starts after a verified prefix cache reset.
- **Warm** immediately repeats the cold input in a new session. Misses stay
  in the sample. The scheduler checks the admitted KV blocks, recurrent
  checkpoint and context against the actual reused token count. The longest
  shared prefix of static tokens and reference audio IDs under the same
  `cache_salt` bounds possible reuse. A verified hit requires both scheduler
  admission and successful worker replies.
- Full mode also changes the reference, tool schema, instructions and cache
  salt, then repeats after a reset. Salt injection is a benchmark-only
  scheduler diagnostic. It does not imply tenant partitioning in the API.

Read `summary.md` and `summary.json` under the printed output directory.
Prefill is scheduler wall time in ms from first dispatch through the final
successful prefill reply, including chunking. The timer starts after the
initial context hashing and scan of previous requests. First correct action time is
measured from the scheduled recording end to receipt of the correct tool call.
The replay client timestamps each call before it enters the subscriber queue.
To count, the call must arrive at or after both the scheduled end and completion
of the send for the 200 ms packet containing the last recorded sample. A click
queued during that send is premature even if the consumer reads it later.
The audio lead-in can mask prefill gains. The report includes paired off-minus-on
deltas, median, nearest-rank p95 for at least 20 observations, and whole-device
peak MiB sampled every 500 ms including startup. The sampler matches CUDA
devices to nvidia-smi by UUID and ignores incomplete lines at shutdown.
Timings exclude missing values.
Check the hit and timeout counts before interpreting any differences.

A premature, wrong or different first tool name or parsed arguments, an input
mismatch or an invalid hit fails the comparison. Exit 0 (`PASS`) requires at
least one verified warm hit. Exit 2 (`NO_HIT`) indicates no repeat hits.
A pass does not imply a speedup. Runtime errors stop the run. Inspect
`manifest.json`, `preflight.log`, `raw.jsonl` and the arm logs locally before
sharing since they can contain checkpoint paths and session IDs.

## CPU tests

```bash
python -m pytest tests/benchmarks/test_duplex_prefix*.py tests/core/sched/test_minicpmo55_duplex_prefix.py -m cpu --run-level core_model
```

The tests exercise the real scheduler and a loopback WebSocket with synthetic
inputs. Model responses and GPU telemetry are simulated.
