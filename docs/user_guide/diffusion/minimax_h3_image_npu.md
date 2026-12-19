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
| `npu_vae_tile_batch` | `1` | Decode tiles in batches of 1, 2, 4, 8, 16 or 32, with or without tile graphs. |
| `npu_vae_encoder_precision` | `fp32` | Encoder graph autocast: `fp16` or `bf16`; `fp32` retains the native encoder. |
| `npu_vae_encoder_batch` | `1` | Encode tiles in batches of 1, 2, 4, 8 or 16; batching requires reduced encoder precision. |

`--enforce-eager` or disabling graph decode disables these VAE graph paths.
Decoder tile batching is not one of them: it changes which tiles share a decoder
call, not how that call is submitted, so `npu_vae_tile_batch` above one also
applies to native execution. Multiple decoder streams still need capture.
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

### Decoder batching at 4096x4096 on Atlas A3

The released canvas splits into tiles of 256 pixels with a 64-pixel minimum
overlap, so a 4096x4096 image decodes 441 tiles. The observations below come
from one Atlas A3 module (one 910C, two dies), text-to-image at that canvas,
BF16 throughout, tiles spread over both dies, native execution. They were
collected by applying the same concatenate, decode and split batching to an
earlier build, because the native path described here did not exist on it, so
read them as a measurement of the technique on this decoder and canvas rather
than of this file.

In one profiled pair, the decode stage took 5.77 s per request single-tile and
0.663 s at a batch of 32, within a request latency of 27.52 s and 21.33 s. The
denoising stage, which batching does not touch, still moved by about 1.1 s
between those two runs, so treat roughly a second as this host's run-to-run
noise and the decode stage as the attributable part. Peak memory by torch
accounting did not move: the denoising transformer sets it and the batched
decoder stays under that mark. That accounting covers torch-allocated memory,
not workspaces a kernel may take outside the allocator.

The knob saturates early. A later comparison on the same host could not
separate a batch of 8 from a batch of 32: 22.409 s and 22.751 s per request,
against 27.572 s single-tile, with the 0.34 s between the two batched arms
inside the run-to-run spread noted above. That is the shape to expect when 441
small decoder calls are dominated by launch overhead, since one batch is enough
to amortize it and a wider one has nothing left to amortize. Prefer the
smallest batch that reaches the plateau: it holds a quarter of the intermediate
tensor per call compared with 32, for the same latency.

A batch of one reproduces single-tile decoding exactly. Over two images the
batched and the single-tile run agreed on every RGB byte and wrote identical
PNG files, which is the contract this path is meant to keep: batching changes
the decoder's batch dimension only, leaving tile size, overlap and the per-tile
layer stack untouched.

Larger batches are not bit-identical. The wider projection accumulates in a
different order in BF16, so the assembled image differs slightly from the
single-tile result: over the 50.3 million components of an image the largest
difference was 6/255, with means of 0.17 and 0.14 for the two images. Where
that difference sits matters more than its size. On both images the overlap
blending bands differed less than the tile interiors, 0.157 against 0.185 and
0.132 against 0.151, which is what a change in accumulation order looks like;
a tile-accounting or blending fault would concentrate the difference on the
seams instead.

Treat a batch above one as an approximate profile and validate final images
per deployment; a result measured on one device, parallelism or batch size
does not carry over to another.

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
inline engine teardown leave no adapter-owned global setting behind. A graph-off control must set `npu_disable_internal_format=true`
and `npu_disable_jit_compile=true` to match those runtime settings before
comparing VAE execution; toggling only the graph flag compares coupled runtime changes.
Historical graph-on/off measurements without this match do not isolate the
VAE's contribution.

For a same-layout control, set `npu_vae_tile_graph=false` and
`npu_disable_internal_format=true` and `npu_disable_jit_compile=true` while retaining the
same parallelism, AdaLN offload and deterministic settings. Measure complete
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
