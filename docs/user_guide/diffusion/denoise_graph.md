# Denoise Step Graphs

`diffusion_use_graph` records one denoise step of the diffusion transformer as a
device graph and replays it for the later steps. A step is a fixed sequence of
kernels over fixed buffers, so replay skips the per-kernel launch cost. The
output stays numerically equivalent to eager: in our checks it was identical or
within eager's own run-to-run variation.

It is off by default.

## Supported pipelines and platforms

| Pipeline | Graph runner name in logs |
| ---------- | --------------------------- |
| Wan2.1 / Wan2.2 (`Wan22Pipeline`) | `Wan DiT` |
| Z-Image (`ZImagePipeline`) | `ZImage DiT` |
| FLUX.3 flow-map, text-to-image (`Flux3Pipeline`) | `FLUX.3 DiT` |

Capture and replay use the platform's graphed-forward class
(`current_omni_platform.get_graphed_forward_cls()`: CUDA graphs on CUDA, XPU
graphs on Intel XPU), so the same pipeline code runs on both. Other pipelines log
`diffusion_use_graph=True is ignored: <pipeline> does not support denoise graphs`
and run eager.

## Configuration

Offline:

```python
from vllm_omni.entrypoints.omni import Omni

omni = Omni(model="Tongyi-MAI/Z-Image-Turbo", diffusion_use_graph=True)
```

Per-stage deploy configuration:

```yaml
stages:
  - stage_id: 0
    diffusion_use_graph: true
```

Online serving, without a deploy file:

```bash
vllm serve Tongyi-MAI/Z-Image-Turbo --omni \
  --stage-overrides '{"0": {"diffusion_use_graph": true}}'
```

The log states the decision for each pipeline, for example
`ZImage DiT: diffusion_use_graph=True`, followed by
`ZImage DiT XPU graph captured for ...` (`CUDA graph` on CUDA) on the first
request.

## Prewarm FLUX.3 graphs at server startup

For flow-map FLUX.3 text-to-image, provide one or two representative profiles.
Each profile specifies a resolution and an optional prompt. The server runs a
short dummy request for each profile during startup, before it accepts traffic:

```bash
vllm serve black-forest-labs/flux-3-image-klein --omni \
  --stage-overrides '{"0": {"diffusion_use_graph": true, "additional_config": {"diffusion_graph_warmup_profiles": [{"height": 512, "width": 512, "prompt": "a photo"}, {"height": 768, "width": 768, "prompt": "a photo"}]}}}'
```

Graph keys also include tensor shapes and non-tensor options, including prompt
token length; use representative prompts and check the graph-capture logs.
Changing the number of denoising steps does not itself require another graph.
Other request shapes capture lazily and can evict a warmed graph from the
two-entry LRU. Startup profiles need `diffusion_use_graph`, non-eager execution,
and graph retention (`diffusion_graph_release_after_denoise` disabled); an
invalid profile is rejected before the model loads. The server fails startup if
capture fails on any worker. Each captured graph uses device memory and
increases startup time. Sleep level 2 drops every graph; profiles are not
replayed on wake, so the next request of each shape captures again.

FLUX.3 image-conditioned requests and non-flow-map variants run eager in this
initial integration. Once a raw (non-PEFT) LoRA adapter has been loaded,
FLUX.3 denoising stays eager for every later request in that process.

## When graphs are refused

A replay repeats exactly what was recorded, so anything that changes a step's
work from outside the step's tensor arguments would be frozen at its capture
value. In these cases the runner is not built, a warning starting with
`diffusion_use_graph ignored because` is logged, and the request runs eager:

- `--enforce-eager`.
- A paged diffusion KV mode (`diffusion_kv_mode` other than `dense_legacy`).
- `diffusion_kv_cache_skip_steps` together with a quantized
  `diffusion_kv_cache_dtype` or an explicit `quant.precision` in
  `diffusion_attention_config.default` or `per_role`: attention quantization
  is switched on and off by step index. Skip steps without either precision
  selection have no effect and do not block graphs. Execution options such as
  `fp8_fa_mode` alone do not select a quantized precision.
- `TRTLLM_ATTN` with `skip_softmax.disabled_until_timestep > 0`: attention
  changes with the timestep.
- `diffusion_attention_schedule` profiles, even with an empty default schedule:
  the attention profile is selected by step index, and requests can bring their
  own ranges.
- A cache backend (`cache_backend` other than `none`): it decides per step
  whether the transformer runs.
- Any CPU offload strategy, including layerwise, distributed layerwise, and
  `diffusion_offload_config`.
- Pipeline parallelism.
- Data parallelism (`data_parallel_size` > 1): replicas serve different
  requests, so they would capture at different times while every capture is
  agreed across all ranks.
- Intel XPU with the DiT on more than one rank (tensor, sequence or expert
  parallelism): with torch 2.14.0+xpu and oneCCL 2022.1.2, an XPU graph never
  frees the buffers of the collectives it captured, so every recapture leaks
  device memory until the card runs out.

Changing the active LoRA adapter, its scale, or its buffers drops the captured
graphs, and the next step recaptures.

## Shapes, prompts, and reuse

Graphs are keyed by the shapes of the step's inputs and its non-tensor
arguments. Each runner keeps at most two captured graphs and evicts the least
recently used one when a third shape arrives. Each new shape pays one capture on
its first step. If a capture fails on any rank, every rank turns graphs off for
that runner and continues eager.

The prompt length is part of the shape for Z-Image, which trims the prompt
embeddings to the token count. Workloads with many distinct prompt lengths
therefore capture on almost every request.

Measured on one Intel Arc Pro B70 with Z-Image-Turbo, 1024x1024, 8 steps:

| Workload            | Eager median | Graph median | Captures               |
|---------------------|--------------|--------------|------------------------|
| 8 distinct prompts  | 4.43 s       | 5.18 s       | 1 per request          |
| One prompt repeated | 4.45 s       | 4.44 s       | 1 on the first request |

Graphs pay off when a step is launch-bound (many small kernels relative to the
work per kernel) and the same shapes repeat across requests. Benchmark your own
workload with and without the option before enabling it in production.

## Memory

Captured graphs keep their memory pools allocated after the denoise loop,
including during VAE decode. Expect extra peak memory per captured shape and
leave headroom. For example, Wan2.2-T2V-A14B with TP4, 480x832, 17 frames peaked
at 32.6 GB per card with graphs against 31.6 GB without. At 33 frames the graph
run ran out of memory in VAE decode where the eager run fit.

`diffusion_graph_release_after_denoise` drops the captured graphs at the end of
each denoise loop and returns their pools before decode, so decode peaks as in
eager. Every request then pays a capture again, so prefer it only when decode
does not fit otherwise:

```python
omni = Omni(
    model="Wan-AI/Wan2.2-T2V-A14B-Diffusers",
    diffusion_use_graph=True,
    diffusion_graph_release_after_denoise=True,
)
```

## Related options

`enable_cuda_graph_decode` captures the KV-cache decode steps of Qwen-Image-2.1
and is independent of this option. Its graph eligibility check rejects attention
quantization selected through either the global dtype or `quant.precision`,
including quantized schedule candidates, and runs decode eagerly instead.

When decode graphs are eligible, Qwen-Image-2.1 groups requests by positive
and, when true CFG is active, negative prompt token length to avoid padding
that would disable capture. Grouping ignores length when the tokenizer is
unavailable or decode graphs are disabled, including with distributed
layer-wise DiT offload.

When `diffusion_use_graph` is on, the
regional `torch.compile` path disables Inductor's own CUDA graphs so the two
graph layers do not stack.
