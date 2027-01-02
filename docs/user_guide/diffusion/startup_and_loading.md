# Diffusion Startup and Loading

## Unified startup

Supported pipelines can opt into
[unified weight management](cpu_offload.md#unified-weight-management).
Startup plans placement before loading weights. Workers within a deployment
automatically share eligible local host storage when their layouts and host
identities match. Different MoE shards can prevent sharing. Pinning controls
transfers independently of sharing.

| Startup event | What to check |
| --- | --- |
| `policy` | Effective offload selection, source and registration budget |
| `component_plan` | Mode, transfer method and device residency for each component |
| `host_share` | Whether the worker writes, maps or privately stores host weights |
| `unit_transfer` | Registered or staged transfer and the reason for staging |
| `startup_summary` | Host storage, registered ranges, staging, device slots and startup time |

Registered ranges overlap host storage. Adding these counters would count
some bytes twice. See [weight memory metrics](../../design/metrics.md#path-6-diffusion-weight-memory).

## Legacy startup

The following settings and measurements describe the default `legacy` backend.

Large diffusion models can take several minutes to load at startup. vLLM-Omni
loads safetensors shards in parallel to reduce this initialization time.

Multi-thread weight loading is enabled by default with four threads. No
configuration is needed for the default behavior.

## Configuration

| Parameter | CLI flag | Default | Description |
| --- | --- | --- | --- |
| `enable_multithread_weight_load` | `--disable-multithread-weight-load` | `True` | Pass the flag to disable multi-thread loading |
| `num_weight_load_threads` | `--num-weight-load-threads` | `4` | Number of parallel weight-loading threads |

!!! tip

    The default balances startup speed and disk I/O contention. Fast NVMe
    storage may benefit from more threads, while network storage or hard disks
    may not.

## Online Serving

```bash
# Default: multi-thread loading with four threads
vllm serve Qwen/Qwen-Image --omni --port 8091

# Increase the thread count
vllm serve Wan-AI/Wan2.2-I2V-A14B-Diffusers --omni \
  --num-weight-load-threads 8

# Disable multi-thread loading
vllm serve Qwen/Qwen-Image --omni --disable-multithread-weight-load
```

## Offline Inference

```python
from vllm_omni import Omni

# Default: multi-thread loading with four threads
omni = Omni(model="Qwen/Qwen-Image")

# Increase the thread count
omni = Omni(
    model="Wan-AI/Wan2.2-I2V-A14B-Diffusers",
    num_weight_load_threads=8,
)
```

## Reference Benchmarks

The following measurements were collected on NVIDIA H800 hardware. Treat them
as reference results rather than a guarantee for other storage or hardware
configurations.

| Model | Sequential loading | Multi-thread loading | Speedup |
| --- | ---: | ---: | ---: |
| **Qwen/Qwen-Image** (53.7 GiB) | 168 s | 27 s | **6.2x** |
| **Wan-AI/Wan2.2-I2V-A14B-Diffusers** (64.5 GiB) | 283 s | 56 s | **5.1x** |

For MiniMax-H3-Image on Ascend, see the
[NPU serving and VAE graph options](minimax_h3_image_npu.md). Compatible VAE graphs
default on with single-tile decoding and the native FP32 encoder. Approximate
batching and reduced precision require explicit configuration; eligible unquantized image
deployments also default to host-master AdaLN staging. The guide documents
explicit opt-outs and memory/precision limits.
