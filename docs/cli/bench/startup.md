# Startup Benchmark

`vllm bench startup --omni` times Omni pipeline construction for cold and warm starts, which helps benchmark startup optimizations. Usage is the same as `vllm bench startup`; the only Omni-specific flag is an optional `--deploy-config` override. An example is shown below.

```bash
vllm bench startup --omni --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --num-iters-cold 1 --num-iters-warm 3 \
  --output-json startup.json
```

If `--model` is not a local path, an untimed eager initialization runs first so that every remote artifact needed will be downloaded before timing. If the repo is already fully downloaded, you can skip this by setting the environment variable `HF_HUB_OFFLINE=1`.

Each iteration constructs the pipeline in a new process and times the initialization for creating the `Omni` instance given the pre-downloaded model. Cold iterations reuse vLLM's helpers to run each iteration with a fresh Inductor & vLLM cache.

Note that Omni currently reports only total startup time, not the compilation metrics that vLLM reports. Contributions for more granular metrics are welcome.
