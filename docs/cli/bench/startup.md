# Startup Benchmark

`vllm bench startup --omni` times Omni pipeline construction for cold and warm starts, which helps benchmark startup optimizations. Usage is the same as `vllm bench startup`; the Omni-specific flags are an optional `--deploy-config` override and `--measure-shutdown`, described [below](#shutdown-time). An example is shown below.

```bash
vllm bench startup --omni --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --num-iters-cold 1 --num-iters-warm 3 \
  --output-json startup.json
```

If `--model` is not a local path, an untimed eager initialization runs first so that every remote artifact needed will be downloaded before timing. If the repo is already fully downloaded, you can skip this by setting the environment variable `HF_HUB_OFFLINE=1`.

Each iteration constructs the pipeline in a new process and times the initialization for creating the `Omni` instance given the pre-downloaded model. Cold iterations reuse vLLM's helpers to run each iteration with a fresh Inductor & vLLM cache.

Note that Omni currently reports only total startup time, not the compilation metrics that vLLM reports. Contributions for more granular metrics are welcome.

## Shutdown time

Add `--measure-shutdown` to also time `Omni.close()` in every measured iteration. The pipeline is already loaded at that point, so this gives paired startup and shutdown times without loading the model again.

`close()` can return before the stages are gone, so each iteration also records an outcome:

| Outcome | Meaning |
| --- | --- |
| `clean` | Every stage shut down without error, and its process exited. |
| `deferred` | The orchestrator did not stop in time, and cleanup moved to a background thread. |
| `failed` | Cleanup raised an error, or a stage process was still alive after `close()`. |
| `killed` | A stage process was killed, for example because it outlived its grace period. |
| `timeout` | `close()` did not return, or the benchmark process did not exit, within 180 seconds. |

Only `clean` iterations count toward the shutdown average and percentiles. The JSON output adds `avg_cold_shutdown_time`, `cold_shutdown_times` and `cold_shutdown_percentiles` for them (omitted if no iteration was clean), and `cold_shutdowns` with the outcome and `close()` time of every measured iteration, in the same order as `cold_startup_times`. Warm iterations use the `warm_` prefix. Warmup iterations are not reported. Without the flag, the output is unchanged.
