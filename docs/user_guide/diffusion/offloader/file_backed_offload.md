# File-Backed Offloading for MiniMax-H3

File-backed offloading is an opt-in low-residency mode for MiniMax-H3 on a
single CUDA GPU. Weights are read from the checkpoint files as each phase needs
them, so the device keeps a small sliding window of DiT blocks instead of a
resident layer stack:

- one leading DiT block stays on the device, and the remaining blocks stream
  from the checkpoint through a two-block device buffer;
- the text encoder streams from the checkpoint during each of its forwards and
  is released afterwards;
- the video and audio VAEs are built for the encoding or decoding phase and
  released afterwards.

Streamed weights are staged from the checkpoint mapping through two block-sized
host staging slots, which are always pinned; there is no switch to disable the
pinning and no model-sized pinned host mirror. The host blocks cached during a
pass are ordinary pageable memory. The mode does not change the denoising math;
it trades latency and disk bandwidth for device memory.

## Requirements

| Area | Requirement |
| --- | --- |
| Device | One CUDA GPU. Tensor, sequence, and data parallelism are not supported because the mode requires `--num-gpus 1` and no HSDP. |
| Checkpoint | Native BF16 FL2VA checkpoint started with `--task-type fl2va`; the `ref2va` and combined partitions are rejected. Modular checkpoints, FastH3 or other fused adapters, a startup `--lora-path`, ControlNet, and quantization are rejected. Request-time `LoRARequest` adapters are not part of the startup checks. |
| Execution | `--enforce-eager`. Step execution and `--diffusion-streaming-output` are rejected. |
| Weight management | No other offload strategy flag, host weight runtime, weight transfer, or weight sharing. Use `--weight-backend legacy`; the unified backend lists this switch as unsupported. |
| Component loading | Not compatible with offline H3 component overrides. |
| Cache acceleration | Requests that would enable Cache-DiT are rejected; use `quality=lossless`. |
| AdaLN | The projection cache keeps working. Host staging stays off, and an explicit `minimax_h3_adaln_offload=true` is rejected. |
| Storage | Keep the checkpoint files on local disk. Every denoising forward needs every streamed block again, but a block the per-pass host cache retained is copied from RAM instead of being re-read, so only each block's first read in a pass touches disk. The cache is bounded by free host RAM. |

## Enable

Set the switch in `additional_config`. The value must be a JSON boolean:

```bash
vllm serve /data/MiniMax-H3 --omni \
  --task-type fl2va \
  --num-gpus 1 \
  --enforce-eager \
  --additional-config '{"minimax_h3_file_backed_offload":true}'
```

A Hugging Face model id also works; the checkpoint is downloaded to the cache
and read from there. Only the first model load pays the download.

A stage YAML selects the same behavior with
`additional_config: {"minimax_h3_file_backed_offload": true}`.

## What stays resident

The mode is a fixed preset over the [distributed layerwise offloading](distributed_layerwise_offload.md)
transport: rank-local transfer for the DiT and the text encoder, one resident
DiT block, and the checkpoint-mmap backing the pipeline declares for the text
encoder. The resident block is what keeps the selection on the checkpoint-mmap
path; a rank-local selection without resident layers degrades to ordinary
layerwise offloading.

During a denoise loop the device holds the resident block, the two streamed
slots, and the DiT parameters outside the streamed blocks. The two slots are the
minimum working set: while free device memory allows, the per-pass cache also
keeps additional streamed blocks resident instead of reusing a slot. The text
encoder streams during each of its forwards and does not stay resident, and the
VAEs exist only for the encoding or decoding phase. Activations and latents are
unaffected by this mode.

## Troubleshooting

| Error | Fix |
| --- | --- |
| `minimax_h3_file_backed_offload must be a boolean` | Pass `true` or `false`, not a quoted string or a number. |
| `requires a single CUDA GPU without HSDP` | Start with `--num-gpus 1`, no HSDP, and no NPU or other non-CUDA device. |
| `requires eager, non-streaming full-request execution` | Remove `--step-execution` and `--diffusion-streaming-output`, and pass `--enforce-eager`. |
| `cannot be combined with other weight management modes` | Remove the other offload flags, host weight runtime, weight transfer, and weight sharing settings. |
| `requires native BF16 FL2VA without LoRA or ControlNet` | Use the native FL2VA checkpoint with `--task-type fl2va`; remove the startup LoRA path, ControlNet, quantization, and modular checkpoint settings. |
| `requires the local transformer` | Keep the transformer in `model_loaded`; the mode streams the local DiT and cannot serve from an external transformer. |
| `AdaLN offload cannot be combined with DiT offload` | Remove `minimax_h3_adaln_offload=true`; the projection cache still works with file-backed offloading. |
| `offline H3 component loading does not support file-backed offload` | Remove the offline component overrides or turn file-backed offloading off. |
| `Cache-DiT cannot be combined with file-backed offload` | Request `quality=lossless`. |

If startup succeeds but requests are much slower than expected, check the
storage backing the checkpoint directory and reduce the amount of data each
request has to read.

## Validation status

The focused cases pass on an Ascend A5 host: `18 passed` in
`tests/diffusion/models/minimax_h3/test_file_backed_offload.py` and `73 passed`
in `tests/diffusion/weight_management/test_switch.py`. This is unit-level
evidence: the cases cover block staging and the shared-chain selection, not a
CUDA `vllm serve` run. The staging cases in the first file also ran on the A5
device; their CI markers target L4 CUDA and MI325, which this run does not
cover, and cases that need an accelerator skip when none is present. No matched
before/after memory or latency comparison is published for this mode, so
measure the footprint on your checkpoint and request shape before relying on it
for a specific deployment.

## See also

- [CPU offloading overview](../cpu_offload.md)
- [Distributed layerwise offloading](distributed_layerwise_offload.md)
- [Submodule offloading for MiniMax-H3](submodule_offload.md)
- [DLO design contract](../../../design/feature/offloader/distributed_layerwise_offload.md)
