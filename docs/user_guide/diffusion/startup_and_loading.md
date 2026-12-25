# Diffusion Startup and Loading

Large diffusion models can take several minutes to load at startup. vLLM-Omni
loads safetensors shards in parallel to reduce this initialization time.

Multi-thread weight loading is enabled by default with four threads. No
configuration is needed for the default behavior.

For unfiltered safetensors, every strategy except `torchao` allows parallel
loading when multithreading is enabled; `torchao` always uses the upstream
vLLM reader. Sources that include tensors by name use serial per-tensor reads
and reject `torchao`. Sources that exclude tensors by name use serial
per-tensor reads and require the default or `lazy` strategy.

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

## MiniMax-H3 dormant vision mmap on Ascend

On Linux Ascend, a single-stage MiniMax-H3 server can keep unused vision
blocks mapped from the checkpoint. The boolean
`additional_config.minimax_h3_dormant_vision_mmap` defaults to `false`.
`--task-type t2va` selects the FL2VA partition. By itself it still allows
FL2VA requests on the official release.

```bash
vllm serve /models/MiniMax-H3 --omni --task-type t2va \
  --disable-multithread-weight-load \
  --diffusion-offload-config '{"mode":"layer","components":["dit","text_encoder"]}' \
  --additional-config '{"minimax_h3_dormant_vision_mmap":true}'
```

Use the same settings in the diffusion stage of a single-stage deploy YAML.

```yaml
stages:
  - stage_id: 0
    task_type: t2va
    enable_multithread_weight_load: false
    diffusion_offload_config:
      mode: layer
      components: [dit, text_encoder]
    additional_config:
      minimax_h3_dormant_vision_mmap: true
```

Enabling this option restricts every request to `t2va`. The server rejects
nonempty image or video references and explicit `fl2va` or `ref2va` tasks
even without references. Locked driving audio
(`audio_mode=lock_source`), `source_video` and `timeline_guides` remain available
through codec conditioning.

Empty image and video reference lists now count as absent. This intentional
compatibility change also applies when dormant vision mmap is disabled.

Startup fails if the pipeline cannot enforce this restriction, including
split-stage deployments, combined or Ref2VA partitions, and releases without
`t2va` support. Use the default pipeline loader, local VAEs and a local,
CPU-offloaded text encoder on every DiT rank. Disable HSDP, text-encoder
AllGather, file-backed offload and multithreaded weight loading.

The default strategy and explicit `--safetensors-load-strategy lazy` use a serial
filtered reader for the text encoder only. Explicit `eager`, `prefetch` and `torchao` fail
startup. The local `text_encoder` directory needs a canonical safetensors
index such as `model.safetensors.index.json` and complete BF16 vision blocks
with matching shapes. Missing or incompatible backing fails startup.

The encoder's `state_dict()` is partial because it omits mapped vision blocks.
Keep the original checkpoint and use it to restart the server.
