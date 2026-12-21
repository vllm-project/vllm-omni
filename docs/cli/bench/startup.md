# Startup Benchmark

`vllm bench startup --omni` times Omni pipeline construction for cold and warm starts, which helps benchmark startup optimizations. Usage is the same as `vllm bench startup`; the only Omni-specific flag is an optional `--deploy-config` override. An example is shown below.

```bash
vllm bench startup --omni --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --num-iters-cold 1 --num-iters-warm 3 \
  --output-json startup.json
```

If `--model` is not a local path, an untimed eager initialization runs first so that every remote artifact needed will be downloaded before timing. If the repo is already fully downloaded, you can skip this by setting the environment variable `HF_HUB_OFFLINE=1`.

Each iteration constructs the pipeline in a new process and times the initialization for creating the `Omni` instance given the pre-downloaded model. Cold iterations reuse vLLM's helpers to run each iteration with a fresh Inductor & vLLM cache.

The measured `total_startup_time` remains the end-to-end benchmark metric. The benchmark also records the upstream vLLM #74339 worker-local timing breakdown and writes its per-iteration summary to `--output-json` as `cold_startup_timing` and `warm_startup_timing`. These diagnostics are not summed or maxed to reconstruct the end-to-end time.

Raw per-worker reports are written under a temporary directory by default. Set `VLLM_STARTUP_TIMING_DIR` to retain them; each iteration is isolated below that root, followed by `stage-*`, `replica-*`, and `launch-*` directories. The stage launch path passes these identities to workers without mutating a shared frontend environment while stages are starting.
