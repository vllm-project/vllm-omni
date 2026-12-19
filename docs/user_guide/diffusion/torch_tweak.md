# Torch Tweak on Intel GPUs

[Torch Tweak](https://github.com/intel/torch-tweak) picks a backend for each input shape of a
diffusion module on an Intel XPU. It measures XPU graphs, Torch Inductor, OpenVINO, and eager,
and keeps the fastest one that matches eager output. It replaces `torch.compile` for the stage.

It is off by default.

## Configuration

Offline:

```python
from vllm_omni.entrypoints.omni import Omni

omni = Omni(model="stabilityai/stable-diffusion-xl-base-1.0", additional_config={"torch_tweak": {"modules": ["unet"]}})
```

Server:

```bash
EnableLEO=1 vllm serve stabilityai/stable-diffusion-xl-base-1.0 --omni \
  --additional-config '{"torch_tweak": {"modules": ["unet"]}}'
```

OpenVINO runs on the XPU only with `EnableLEO=1` in the environment of the server.
Without it Torch Tweak still selects among XPU graphs, Torch Inductor, and eager.

| Key | Default | Meaning |
| --- | --- | --- |
| `modules` | the modules the pipeline declares (SDXL: `unet`) | Pipeline methods to tune, such as `"unet"` or `"vae.decode"`. One method per module, and no module inside another. Required for other pipelines |
| `idle_seconds` | `5.0` | Seconds without engine work before the engine tunes a waiting shape |
| `tune_on_call` | `false` | `true` tunes inside the first request with each shape |
| `max_active_shapes` | Torch Tweak default (4) | Shapes per module whose backends stay active |
| `max_active_weight_copies` | Torch Tweak default (1) | Active backends per module that hold their own copy of the weights, such as OpenVINO |
| `max_pending_shapes` | Torch Tweak default (16) | Shapes per module that wait for tuning, each with one copy of its inputs |
| `min_free_memory_gib` | unset | Free device memory that tuning must leave |

Unknown keys are rejected.

## When tuning happens

The first request with a new shape runs eager.
Its shape waits until the engine has had no requests for `idle_seconds`.
The engine then tunes one waiting shape and waits for another idle window before the next one.
A request that arrives during a tune waits for that shape.
One SDXL UNet shape took 14 to 22 seconds on an Arc B580 and 13 to 129 seconds on an Arc Pro B70.
A server that is never idle never tunes. Use `tune_on_call: true` there, or tune once and restart.

Startup warm-up and memory profiling requests never tune their shapes.

Torch Tweak publishes each selection under `TORCH_TWEAK_CACHE_DIR`.
A restarted server restores a published shape in its first idle window, in about 1.5 seconds for the SDXL UNet.
Put the cache on a persistent disk. Each OpenVINO shape stores its own converted model.

## Memory

An OpenVINO backend holds its own copy of the module weights.
Each XPU graph keeps its own memory pool.
Both limits apply per module, so `"modules": ["unet", "vae.decode"]` can hold two weight copies.

On a 12 GB Arc B580, SDXL leaves about 3.8 GiB free after loading, less than one copy of the UNet weights.
A shape evicted past `max_active_shapes` activates again inside its next request.
Raise `max_active_shapes` when memory allows and the server alternates between more shapes.

Each idle tune logs the free device memory before and after it.
With `min_free_memory_gib` set, tuning stops until restart once less memory is free,
and a module whose tune leaves less is reset to eager.

## Measured speedup

SDXL with the declared `unet`, 20 steps, one request at a time.
Each value is the median of three requests after the first one, with Torch Tweak after its idle tune:

| Card | Size | `enforce_eager` | Default (`torch.compile`) | Torch Tweak |
| --- | --- | --- | --- | --- |
| Arc B580 | 512x512 | 2.02 s | 1.79 s | 1.58 s |
| Arc B580 | 1024x1024 | 4.75 s | 4.92 s | 4.69 s |
| Arc Pro B70 | 512x512 | 1.80 s | 1.60 s | 1.36 s |
| Arc Pro B70 | 1024x1024 | 3.73 s | 3.89 s | 3.68 s |

Torch Tweak selected XPU graphs for the UNet in every case.
Its images matched eager bit for bit, except on the B70 at 512x512, where two eager runs also differ.
Peak device memory stayed within 0.2 GiB of eager.
These runs did not set `EnableLEO`, so OpenVINO was not a candidate.
With `EnableLEO=1`, OpenVINO fails to convert the SDXL UNet, so the selection does not change.

## Limitations

- XPU only, single-GPU stages.
- Not supported with CPU offloading, sleep mode, weight transfer, MixFusion, attention schedules, cache backends, `diffusion_use_graph`,
  attention strategies, or `diffusion_kv_mode="paged_scheduler"`.
- A backend serves the weights it was built on, so the stage rejects requests with a LoRA adapter.
- A tuned module must take its request inputs as arguments.
  An idle tune runs without the forward context, so a module that reads request state from it, such as `ref_latent`, tunes on the wrong inputs.
  Only SDXL declares its modules. Other pipelines need `modules`, and you check that the listed modules read nothing from the forward context.
