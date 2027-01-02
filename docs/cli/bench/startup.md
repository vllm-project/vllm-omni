# Startup Benchmark

`vllm bench startup --omni` times Omni pipeline construction for cold and warm starts, which helps benchmark startup optimizations. Usage is the same as `vllm bench startup`; the only Omni-specific flag is an optional `--deploy-config` override. It also reports the [shutdown time](#shutdown-time). An example is shown below.

```bash
vllm bench startup --omni --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --num-iters-cold 1 --num-iters-warm 3 \
  --output-json startup.json
```

If `--model` is not a local path, an untimed eager initialization runs first so that every remote artifact needed will be downloaded before timing. If the repo is already fully downloaded, you can skip this by setting the environment variable `HF_HUB_OFFLINE=1`.

Each iteration constructs the pipeline in a new process and times the initialization for creating the `Omni` instance given the pre-downloaded model. Cold iterations reuse vLLM's helpers to run each iteration with a fresh Inductor & vLLM cache.

Note that for startup, Omni currently reports only the total time, not the compilation metrics that vLLM reports. Contributions for more granular metrics are welcome.

## Shutdown time

Every measured iteration also times `Omni.close()`, with no requests in the engine. This gives paired startup and shutdown times without loading the model again.

`close()` can return before the stages are gone, so each iteration also records an outcome:

| Outcome | Meaning |
| --- | --- |
| `clean` | No stage replica died before `close()`, no stage client raised during it, and every process exited normally. |
| `deferred` | The orchestrator did not stop in time, and cleanup moved to a background thread. |
| `failed` | Cleanup raised an error, a process crashed or a stage replica had died before `close()`, a stage process was still alive after `close()`, or a process outlived the benchmark process by more than 5 seconds. |
| `killed` | A stage process was killed, for example because it outlived its grace period. If that takes the engine 30 seconds or more, the outcome is `deferred` instead. |
| `timeout` | `close()` did not return within 180 seconds, or it was clean but the benchmark process did not exit within another 180 seconds. |

Exit codes are checked for the processes that the benchmark process starts itself. For workers started by a separate stage process, for example for tensor parallelism, only a worker that keeps running is detected, not one that crashed. An inline diffusion worker that has to be terminated after its grace period (15 seconds) still counts as `clean`, because its exit code looks like that of a normally stopped stage. Unless the shutdown was clean, processes that are still running are killed before the next iteration.

Only `clean` iterations count toward the shutdown average and percentiles. The JSON output adds `avg_cold_shutdown_time`, `cold_shutdown_times` and `cold_shutdown_percentiles` for them (omitted if no iteration was clean), and `cold_shutdowns` with the outcome and `close()` time of every measured iteration, in the same order as `cold_startup_times`. `close_time` is `null` if `close()` raised or did not return. Warm iterations use the `warm_` prefix. Warmup iterations are not reported, and the untimed initialization that downloads a remote model is not checked. The command exits with 0 even if no shutdown was clean, so scripts should check the outcomes.
