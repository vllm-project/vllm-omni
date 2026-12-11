# Duplex optimization candidates measured on Ascend 910B1

Four items from the duplex optimization backlog were measured on one Ascend
910B1 (65 GB HBM, CANN 25.5, vLLM 0.34.0, `torch_npu` with 8 devices) to decide
which are worth porting. Each section states what the device can do and what the
measured ceiling is, so a port can be scoped against real numbers instead of
optimism.

None of the four exists in the 0.34 tree yet; all four are proposals.

## 1. Cube resize instead of CPU resize — worth porting

Today every camera frame is decoded and resized on the CPU: `Image.open` →
`convert("RGB")` → per-slice `resize((448, 448))` for each of the `max_slice_nums`
slices. The device reaches the same result through `F.interpolate`, which runs on
the Cube unit.

Measured over 30 iterations, one frame, four 448×448 slices:

| frame | CPU decode + 4-slice resize | NPU `interpolate` | CPU-side saving |
| --- | ---: | ---: | ---: |
| 640×480 | 29.127 ms | 0.139 ms | **29.0 ms/frame** |
| 1280×720 | 35.644 ms | 0.138 ms | **35.5 ms/frame** |

Decode alone (unavoidable on both paths) is 3.552 ms and 10.073 ms, so the
saving is almost entirely the resize, not the JPEG decode.

At C8 that is 230–280 ms of host time per frame round across eight sessions,
which is the same order as the entire current duplex TTFP.

Caveats for a port:

- `torch_npu` exposes no native image-resize op (`npu_bounding_box_decode`,
  `npu_hans_decode` and `npu_rotated_box_decode` are the only image-shaped
  entries); the path is `F.interpolate` on an already-transferred tensor, so the
  frame still has to reach the device as a tensor. The saving above assumes the
  transfer is already happening, which it is once the frame is headed for the
  vision tower.
- Slices must be batched into one interpolate call; per-slice calls would pay
  launch overhead per slice and erase the win.
- The resize must land on the same pixel grid the HF processor produces, or the
  vision tower sees a different image. That equivalence needs a pixel-level test
  before the CPU path is retired.

## 2. Thinker prefill W8A8 — real but small

`torch_npu` provides the quantized matmul surface: `npu_quant_matmul`,
`npu_weight_quant_batchmatmul` and `npu_dynamic_quant` are all present.

Measured at the batch width the proposal targets (80 rows), per layer:

| piece | bf16 |
| --- | ---: |
| qkv projection | 0.0363 ms |
| gate/up projection (the quantizable part) | 0.1054 ms |
| down projection | 0.1541 ms |
| layer linear total | 0.2958 ms |

gate/up is **35.6%** of a layer's linear work. Halving its weight traffic at
best saves 0.053 ms per layer, i.e. **0.948 ms across 18 quantized layers**.

The 18-layer bf16 gate/up total measured directly is 1.577 ms, which brackets
the same figure.

That bounds the whole item: a ~1 ms saving per prefill step, against a
per-step cost in the tens of milliseconds. It is real, it is measurable, and it
is not where duplex latency lives. Port it for throughput, not for TTFT, and
expect the accuracy question (per-token int8 activations on an 8B MoE) to cost
more review than the change is worth unless prefill dominates a workload.

## 3. Whisper paged KV + fused attention + graph replay — blocked on correctness

The proposal pages the audio encoder's KV history and replays fixed shapes.
`vllm_omni` on NPU does expose a paged attention backend, so the machinery
exists.

The blocker is numeric, not mechanical: the earlier duplex campaign recorded
**242 audio chunks with 0/242 bitwise-equal embeddings** against the dense path
(max absolute deviation 0.1914) and +1542 MiB of extra device reservation. That
is the exact failure mode a paged rewrite introduces, and it was never closed.
Until an embedding-equivalence check passes, this item cannot be adopted however
fast it is: audio embeddings feed the Talker directly, so a 0.19 deviation is
audible.

## 4. SigLIP single-frame grouped Q/K/V projection — not worth it

The proposal merges Q/K/V for a 1032-patch single frame and reorders the MLP
weights. On the measured side the gain was 0.31 ms per frame (24.05 → 23.74 ms),
i.e. **1.3%**, and the operator requires an FP32 bias, so a grouped graph holds
a copy that goes stale if the checkpoint is hot-updated.

Against the 29–35 ms that item 1 removes per frame, a 0.31 ms win with a
correctness hazard is not a candidate. `npu_quant_matmul` and bf16 matmul both
work on this device, so the *mechanism* is fine; the *payoff* is not there.

## Summary

| item | device support | measured ceiling | verdict |
| --- | --- | --- | --- |
| Cube resize | `F.interpolate` on Cube | 29–35 ms/frame CPU-side | **port** |
| Thinker W8A8 | quant matmul APIs present | 0.95 ms per prefill step | port only for throughput |
| Whisper paged KV | paged backend present | 32.55 → 6.68 ms component | **blocked** — 0/242 embeddings equal |
| SigLIP grouped QKV | bf16/quant matmul present | 0.31 ms/frame (1.3%) | reject — payoff vs hazard |

The ordering matters: the item with the mechanical-sounding name (W8A8) is worth
about a millisecond, and the one that looked like a micro-optimisation (moving
resize off the CPU) is worth tens of milliseconds per frame.
