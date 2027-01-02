# MiniMax-H3-Image on Ascend

MiniMax-H3-Image enables Ascend VAE graphs and scoped deterministic execution
by default when the graph runtime is compatible. The default VAE retains
single-tile decoding and the native FP32 encoder; approximate batching and
reduced-precision encoding require explicit configuration. Host-master AdaLN
offload also defaults on for the unquantized image pipeline when the AdaLN
cache is enabled and DiT offload/HSDP is not selected. These defaults apply
only to the NPU image pipeline; other platforms and pipelines are unchanged.
Keep the native six denoising steps, canvas, prompts and output transport when
comparing latency. Graph capture and the first request are warmup costs.

## Four-device serving

Select four exclusively allocated devices in your deployment environment and
source the installed CANN environment before starting the server. The defaults
include the host-master AdaLN stager for resident Ulysses deployment:

```bash
HCCL_DETERMINISTIC=true TASK_QUEUE_ENABLE=1 vllm serve "${MODEL_PATH:?Set the model directory}" \
  --omni --served-model-name MiniMaxAI/MiniMax-H3-Image \
  --num-gpus 4 --tensor-parallel-size 1 --usp 4 \
  --text-encoder-tp-size 4
```

AdaLN offload preserves the existing projection-cache and staging ownership.
Host memory must hold the offloaded weights. This is distinct from approximate
cross-step activation reuse. The deterministic option enables PyTorch's
process-wide deterministic algorithms during each forward and restores the caller's
previous enabled/warn-only settings on return or exception. Set `HCCL_DETERMINISTIC=true` separately
before starting the worker processes.
To keep AdaLN weights resident, pass
`--cache-config '{"minimax_h3_adaln_offload":false}'`. Disabling AdaLN offload
does not disable the projection cache. Explicitly enabling it with quantization,
DiT offload or HSDP remains an error.

## VAE options

Pass these options through `--additional-config`:

| Option | Default | Behavior |
| --- | --- | --- |
| `npu_deterministic` | `true` | Enable deterministic PyTorch algorithms during each forward; restore caller settings afterward. |
| `npu_disable_internal_format` | `false` | Disable NPU internal formats even with VAE graphs off, for matched integration controls. Scoped to forward, including the DiT. |
| `npu_disable_jit_compile` | `false` | Disable NPU JIT compilation even with VAE graphs off, for matched integration controls. Scoped to forward, including the DiT. |
| `npu_vae_tile_graph` | `true` | Replay VAE tile kernels using NPU graphs. Set false for native VAE execution. |
| `npu_vae_tile_streams` | `1` | Independent decoder graph streams, from 1 to 8. |
| `npu_vae_tile_batch` | `1` | Decode tiles in batches of 1, 2, 4, 8, 16 or 32. |
| `npu_vae_encoder_precision` | `fp32` | Encoder graph autocast: `fp16` or `bf16`; `fp32` retains the native encoder. |
| `npu_vae_encoder_batch` | `1` | Encode tiles in batches of 1, 2, 4, 8 or 16; batching requires reduced encoder precision. |

`--enforce-eager` or disabling graph decode disables these VAE graph paths.
Decoder batching and multiple decoder streams cannot be enabled together.
`npu_vae_tile_streams=4` selects single-tile multi-stream decoding. Explicitly requesting both a batch
greater than one and multiple streams is an error. Explicitly requesting a larger FP32 encoder batch
is an error.
Single-tile graph replay retains the eager kernels. Tile batching and reduced
encoder precision are **approximate and opt-in**: outputs can differ
from the previous native VAE defaults. Validate final images for your workload,
including editing references. Component parity
alone is insufficient to establish final-image quality.

To use four decoder streams with the native FP32 encoder:

```json
{
  "npu_vae_tile_streams": 4,
  "npu_vae_encoder_precision": "fp32"
}
```

To opt into the approximate batch32 decoder and FP16 batch8 encoder:

```json
{
  "npu_vae_tile_batch": 32,
  "npu_vae_encoder_precision": "fp16",
  "npu_vae_encoder_batch": 8
}
```

The earlier batch32/FP16 performance observations apply to this explicit profile,
not the current single-tile/FP32 defaults. Broader quality and memory acceptance
is required before promoting the approximate profile to a default.

To restore the previous native VAE, resident AdaLN weights and caller-controlled
PyTorch determinism, append:

```bash
--cache-config '{"minimax_h3_adaln_offload":false}' \
--additional-config '{"npu_vae_tile_graph":false,"npu_deterministic":false}'
```

Graphs retain static buffers and private stream workspaces. Larger batches use
more memory; choose smaller batches if the model and graph pools do not fit.
Weight relocation invalidates cached graphs. Shape caches are bounded; shapes
outside their limits use the corresponding eager computation. A failed
multi-stream capture is fatal to that stage and requires a restart.

Use `TASK_QUEUE_ENABLE=1` (or `0`) with NPU graphs and leave
`ASCEND_LAUNCH_BLOCKING` unset or set to `0`. With incompatible settings or missing
NPUGraph APIs, implicit graph enablement logs a warning and keeps the native VAE.
Explicit `npu_vae_tile_graph=true` rejects these conditions during adapter setup,
before any capture or runtime-setting change. Eager/graph-disable overrides take
precedence. Set environment variables before starting the worker; changing them
after the NPU runtime has initialized is unsupported.

During each forward, the graph adapter disables NPU internal formats and JIT
compilation for the worker, including the DiT. It restores their previous effective
values on return or exception, including when determinism is opted out. Adapter
setup does not change these process-wide settings, so failed initialization and
inline engine teardown leave no adapter-owned global setting behind.

To isolate VAE graph replay, set `npu_disable_internal_format=true` and
`npu_disable_jit_compile=true` in **both** runs. This keeps the DiT weight
layout the same because the internal format flag also disables NZ conversion
at weight loading, before the graph adapter runs. Change only
`npu_vae_tile_graph` from `true` to `false`. Disabling replay still allows
Triton tile assembly for eligible inputs. Keep parallelism, AdaLN offload
and determinism identical. Measure complete
HTTP response receipt, with the same warmup and repetition policy, separately
from profiling. No cross-hardware performance or quality guarantee is implied.

## DiT modulation kernel

The DiT block fuses the gated residual, the following RMSNorm and the AdaLN affine
into one op. On Ascend 910C (A3) that op runs a dedicated kernel when the hidden size is
three 1792-column tiles, which is the MiniMax-H3 DiT hidden size of 5376; every other
hidden size, every other Ascend part and every other platform keep the whole-row kernel.
The kernel applies by default and needs no option.

The dedicated kernel takes the variance with the same whole-row reduction as the
whole-row kernel. On Ascend 910C with vLLM 0.34.0 both outputs were bit-identical to the
whole-row kernel at every measured shape, and the Ascend A3 test asserts it for 1, 777
and 3000 rows. It is enabled exactly where that parity was measured: bfloat16 inputs on a device
whose lower-cased name starts with `ascend910_9382`. Every other device name, an unreadable
device name and every other dtype keep the whole-row kernel until their parity is measured.
No cross-hardware guarantee is implied.

For one `[15120, 5376]` call on one 910C die, after 5 warm-up calls and 7 rounds of 50
calls, the whole-row kernel took 1.245 ms and the dedicated kernel 0.768 ms (minimum;
medians 1.246 ms and 0.768 ms). Measure complete HTTP response receipt separately from
profiling, as described above.

## Experimental spatial block sparse attention

For text-to-image generation on a **4096×4096 internal canvas** on one
Ascend A3, add the following options to a single-device launch. The
four-device example above uses sequence parallelism and stays on the
regular attention path.

```bash
--num-gpus 1 --tensor-parallel-size 1 --usp 1 --enforce-eager \
  --additional-config '{"npu_h3_image_spatial_keep":0.95}'
```

Eligibility depends on the canvas used for denoising. With the default
minimum area, a 2048×2048 request uses a 2048×2048 canvas and stays dense.
With `min_generation_area=16777216`, the same request uses a 4096×4096
canvas and can use spatial attention. After decoding, the pipeline resizes
the image to the requested 2048×2048.

`npu_h3_image_spatial_keep` accepts a number in `(0, 1]`. Without a spatial schedule,
omit it or set it to `1` for the original dense path. Smaller values keep fewer key blocks per image query
block. Even a high keep fraction can change faces, hands, object boundaries
and the composition at a fixed seed. Use dense attention when matching the
original output is required.

| Keep fraction | What to compare with the dense image |
| --- | --- |
| `0.99`, `0.95` | Start here. Zoom in on faces, hands, text and fine edges. |
| `0.875`, `0.75` | Check that subjects, poses and background objects stay consistent. |
| `0.625`, `0.5`, `0.375` | Inspect the whole composition as well as local detail. |
| `0.25`, `0.125` | Aggressive settings. Check for missing, repeated or distorted objects. |

These are trial settings. Choose the lowest latency that passes your own
visual checks across representative prompts and seeds. A similar CLIP score
can hide local artifacts. Keep eager mode in the dense control because it
also disables VAE graphs. The checkpoint, token refiner, step count and VAE
code are unchanged.

To keep early denoising steps dense, set `npu_h3_image_spatial_last_steps`
alongside the keep fraction in `--additional-config`. For a six-step checkpoint,
a value of `1` selects only the last step. The count must be an integer from
one through the checkpoint step count. Omitting it applies spatial attention
to all eligible steps. The count alone never enables sparse attention.
Measure both latency and image quality against the same dense configuration.

For independent step and layer selection, replace both scalar options with
`npu_h3_image_spatial_schedule`. For example, this
six-step schedule selects the middle 40 main DiT blocks at steps 2 and 3,
and all main blocks at the last two steps.

```json
{
  "npu_h3_image_spatial_schedule": [
    {"steps": "2-3", "layers": "5-44", "keep": 0.5},
    {"steps": [4, 5], "keep": 0.375}
  ]
}
```

Step and layer indices start at zero. Use lists of integers or comma-separated
indices and inclusive ranges. Omitting layers selects every main block.
Unlisted calls retain the original attention path. Overlapping rules and a
schedule combined with either scalar spatial option raise an error. This
example illustrates the syntax. Validate it on your own inputs before use.

Optionally set `npu_h3_image_spatial_neighbors` to `true` with either
configuration. Each image query keeps its own tile and up to eight surrounding
tiles, without wrapping across edges. The budget includes these keys plus the
text prefix and is raised to at least nine image blocks. This flag alone does
not enable BSA. It defaults to `false`.

The requested fraction is rounded to a whole number of 128-token blocks.
Text queries remain dense. Each image query block keeps the text prefix and
its own diagonal. For example, with one prefix block and 128 image blocks,
`0.95` selects 123 of 129 keys per image block, giving
`(129 + 128 * 123) / 129²` of the block pairs overall. A budget that rounds
up to the full sequence uses the dense path. Block counts alone do not
predict end-to-end latency or peak memory.

The implementation needs `torch_npu.npu_block_sparse_attention` with BF16 TND
support on an Ascend 910_93 or 910C. It only handles one complete, unsharded
request using ordinary FLASH_ATTN with 128-wide heads. Other canvas grids,
edits, quantization, attention strategies or schedules, an active
`cache_backend`, KV offload, reference KV handling and unsupported devices
use their regular paths. The separate AdaLN projection cache does not
control spatial selection. A missing operator leaves execution unchanged.
Errors from a launched operator propagate to the caller.

Check for the worker log message
`MiniMax-H3-Image uses approximate Ascend spatial block sparse attention.`
on first dispatch and confirm kernel calls in a trace. Compare warmed latency,
throughput, peak device memory, paired images and quality scores on the same
prompts and seeds before adopting a keep fraction.
