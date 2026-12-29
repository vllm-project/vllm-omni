# MAGI-2 on NVIDIA GeForce RTX 5090

## Single-GPU NVFP4 streaming

Use one RTX 5090 with 32 GB of device memory for one text request.
[Pack the experts](MAGI-2-single-GPU.md#pack-once) before starting.
The [scope and limits](MAGI-2-single-GPU.md#scope) apply to this configuration.

Stream the dense DiT blocks through the layerwise offloader. On a 128 GiB
machine, limit pinned allocation rounding to 1 MiB. Otherwise a flattened
layer can occupy nearly twice its payload in the host allocator. The
following allocator settings use PyTorch 2.14.

This configuration retains file-backed views of the Qwen decoder weights
so Linux can reclaim those pages after encoding. Put the safetensors on
a local SSD that supports memory mapping. If the loader copies the
weights into RAM, start with a 12 GiB expert host cache or disable that
cache by setting its budget to zero.

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True,pinned_use_cuda_host_register:True,pinned_num_register_threads:8,pinned_max_round_threshold_mb:1
vllm serve /models/MAGI-2 --omni --model-class-name Magi2VideoPipeline \
  --host 127.0.0.1 --port 8000 --num-gpus 1 --max-num-seqs 1 \
  --dtype bfloat16 --enforce-eager \
  --diffusion-offload-config '{"mode":"layer","components":["dit"]}' \
  --custom-pipeline-args '{"magi2_nvfp4_path":"/ssd/magi2-nvfp4","magi2_nvfp4_vram_gib":5.25,"magi2_nvfp4_ram_gib":54,"magi2_nvfp4_chunk_rows":8192}' \
  --init-timeout 2400 --stage-init-timeout 1800
```

To fill the caches during startup, add `"magi2_nvfp4_preload":true`
to `--custom-pipeline-args`. This moves 69 pair reads out of the
first step and increases memory use during text encoding. The next
step still needs 219 pairs from SSD. Leave preloading off if host
memory is tight.

### Verification

Check [server health](MAGI-2-CUDA.md#check-the-server) and use the
[explicit 720p request fields](MAGI-2-single-GPU.md#request-size).
Check that the dense DiT uses layerwise offload.

We verified model loading, Qwen encoding and **two in-process steps**
on Linux with Python 3.12, PyTorch 2.14.0+cu132, vLLM 0.36.0,
FlashInfer 0.7.6.post1 and CuTe DSL 4.8.0. Use a vLLM-Omni checkout
with `magi2_nvfp4_path` support. The first step read all 288 expert
pairs. The second read 219 pairs from SSD, about 185 GiB.
The server command and full generation remain unverified.
