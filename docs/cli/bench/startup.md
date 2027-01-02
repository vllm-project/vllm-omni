# Startup Benchmark

## Offline pipeline startup

By default, `vllm bench startup --omni` times Omni pipeline construction for cold and warm starts. Use `--deploy-config` to override the model's deployment configuration.

```bash
vllm bench startup --omni --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --num-iters-cold 1 --num-iters-warm 3 \
  --output-json startup.json
```

If `--model` is not a local path, an untimed eager initialization runs first so that every remote artifact needed will be downloaded before timing. If the repo is already fully downloaded, you can skip this by setting the environment variable `HF_HUB_OFFLINE=1`.

Each iteration constructs the pipeline in a new process and times the initialization for creating the `Omni` instance given the pre-downloaded model. Cold iterations reuse vLLM's helpers to run each iteration with a fresh Inductor & vLLM cache.

Offline runs report only total startup time. Contributions for more granular metrics are welcome.

## Server startup

Use `--serve-cmd` to measure time from server launch to readiness and to the first non-empty text in a streamed completion. The server must support `/health`, `/v1/models`, and streaming `/v1/completions`.

```bash
vllm bench startup --omni \
  --serve-cmd "vllm serve $MODEL --omni --deploy-config $DEPLOY_CONFIG" \
  --num-iters-cold 1 --num-iters-warm 3 \
  --output-json server-startup.json
```

Set `MODEL` to a compatible model and `DEPLOY_CONFIG` to its deploy YAML path. Keep all server options, including the server's own `--omni` and any `--deploy-config`, inside the quoted command. The benchmark skips offline pre-download, so cache the model first to exclude downloads from the timings.
