# Switching Caches Without a Restart

`Omni.reload_diffusion_cache()` replaces the diffusion cache of a loaded model;
`AsyncOmni` has the same method as a coroutine.
The weights stay on the device, so comparing cache settings needs one model load
instead of one per setting.

```python
from vllm_omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

omni = Omni(model="Qwen/Qwen-Image")
params = OmniDiffusionSamplingParams(num_inference_steps=50, seed=42)

baseline = omni.generate("A cat sitting on a windowsill", params)

omni.reload_diffusion_cache("tea_cache", {"rel_l1_thresh": 0.2})
with_teacache = omni.generate("A cat sitting on a windowsill", params)

omni.reload_diffusion_cache("cache_dit")
with_cache_dit = omni.generate("A cat sitting on a windowsill", params)

omni.reload_diffusion_cache("none")
```

`cache_config` takes the same settings as `Omni(cache_config=...)`. Leaving it out
selects the built-in defaults, not the settings the engine was started with.

## Requests during a switch

The engine applies the switch between batches. A request that is already running
finishes with the cache it started with. The call returns once the switch is done,
and requests that start afterwards, including queued ones, use the new cache.
While the call waits for a running batch, new requests and aborts wait too.
Cancelling `await omni.reload_diffusion_cache(...)` stops the waiting, not the switch
of the current stage. Stages whose turn had not come keep their cache.

## Limits

- Supported caches: `none`, `tea_cache` and `cache_dit`.
- Supported pipelines: `QwenImagePipeline`, `QwenImageEditPipeline`,
  `LongCatImagePipeline`, `LongCatImageEditPipeline`, and subclasses that do not opt
  out. Others raise an error and need a restart.
- `diffusion_compile_granularity="full"` is refused. The default `"regional"` works.
- With compiled blocks, the default, the first request after a switch can take longer,
  and rounding can differ from that of an engine started with that cache, so images can
  differ too. PyTorch may compile a block differently when it has already compiled
  another path through it. To compare images pixel by pixel, use `enforce_eager=True`
  in every engine you compare.
- A cache cannot be turned on together with step execution, live weight updates, an
  attention schedule or strategy, `hsdp_data_parallel`, or AllGather offload across
  data-parallel ranks. TeaCache cannot be turned on with distributed layerwise or
  submodule offload.
- A stage that refuses a switch keeps its current cache, and the error names it.
  Stages switch one after another, so earlier ones have already switched. If one
  replica of a stage fails, its other replicas may have switched.
- Some Cache-DiT settings are only checked when a request runs. If requests fail after
  a switch, switch again to recover. With the Ray executor, an error inside a worker
  stops the engine, so a restart is needed there.
- A replica that joins later starts with the cache from its own startup settings.
