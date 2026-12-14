# Qwen-Image-2.1 Ulysses SP4 measurements for #12026

## Reproduction

Use four NVLink-connected GPUs. The recorded runs used NVIDIA L20X, BF16, the
standard Qwen/Qwen-Image-2.1 checkpoint from a local directory, SP4 and the
pipeline profiler. The local model directory has no pinned Hub revision.
The H100 marker selects the test. These measurements do not establish an H100 result.

Use the same environment on both revisions in `bench_results.json`. Run once
on the base (`base`), once on the candidate (`head`) and again on the candidate
with `export ZERO=1` (`zero`). Set `MODEL` to an offline copy if needed.

```bash
out=$(mktemp -d)
python - "$out/config.json" <<'PY'
import json, os, sys
from pathlib import Path
cases = json.loads(Path("tests/dfx/perf/tests/test_qwen_image_21_vllm_omni.json").read_text())
case = next(c for c in cases if c["test_name"] == "test_qwen_image_21_ulysses4")
case["server_params"]["model"] = os.getenv("MODEL", "Qwen/Qwen-Image-2.1")
case["benchmark_params"][0].update(max_concurrency=[1, 2, 1, 2], metric_percentiles="50,99,100")
if os.getenv("ZERO") == "1":
    case["server_params"]["serve_args"]["ulysses-a2a-auto-min-bytes"] = 0
Path(sys.argv[1]).write_text(json.dumps([case]))
PY
BENCHMARK_DIR="$out" python -m pytest -s -v tests/dfx/perf/scripts/run_benchmark.py \
  --test-config-file "$out/config.json" -k test_qwen_image_21_ulysses4 -m "H100 and cards_4"
```

The client uses seed 0 for random prompts, two warmups per point and ten
measured requests per point at 512×512. The local harness streamed server
stderr to verify all four ranks. Each row in `measurements` preserves the
per-run metrics and ten request latencies, in the order given by `columns`.
Durations from the pipeline profiler are in seconds. A null duration means
the stage was absent from that result. Peak memory is the benchmark's
`mean_peak_memory_mb`.

## Transport selection and output parity

After each benchmark, send a separate request to `/v1/images/generations`.
Use the following JSON, then repeat with `"size": "2048x2048"`.

```json
{
  "prompt": "A ceramic teapot on a wooden table, soft window light",
  "seed": 42,
  "size": "512x512",
  "num_inference_steps": 20,
  "n": 1,
  "response_format": "b64_json"
}
```

All three variants returned identical RGB bytes for this seed at each size.
The 512×512 RGB hash also matches the two earlier explicit transports.

The JPEGs are model-generated previews from an earlier explicit NCCL vs
copy-engine run with the same 512×512 input on four L20X GPUs. The SHA-256
hashes in `parity.json` distinguish RGB bytes decoded from API output, JPEG
files and RGB bytes decoded from those lossy previews. Hash the raw response
after decoding the base64 image with Pillow and calling
`convert("RGB").tobytes()`.

## Historical calibration

The `historical_calibration` rows come from the earlier December 12 sweep
on `5633d0b2` before the policy commit. The exact working tree was not
archived. These runs compare explicit transports and inform the heuristic.
They are separate from the pinned comparison above. Reuse the command with
`max_concurrency=1`, set `ulysses-a2a-backend` in `serve_args` and set both
dimensions in `extra_body` to the side length. Each cell averages two
fresh-server runs of ten requests at 20 steps.

| Side (px) | Per-rank Q/K/V (MiB) | NCCL req/s | Copy engine req/s |
| ---: | ---: | ---: | ---: |
| 512 | 6 | 1.1875 | 0.8080 |
| 768 | 13.5 | 1.1357 | 0.7770 |
| 1024 | 24 | 1.0591 | 0.7328 |
| 1536 | 54 | 0.4786 | 0.4830 |
| 2048 | 96 | 0.2456 | 0.2480 |

The 64 MiB cutoff keeps the three smallest cases on NCCL and selects the
copy engine at 2048. The difference near 1536 was about 1%. Hardware, batch
size, rank count and layout can move the crossover.
