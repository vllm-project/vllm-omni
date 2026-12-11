# Duplex optimization candidates measured on Ascend 910B1

Four items from the duplex optimization backlog were measured on one Ascend
910B1 (65 GB HBM, CANN 25.5, vLLM 0.34.0, `torch_npu` with 8 devices) to decide
which are worth porting. Each section states what the device can do and what the
measured ceiling is — including the transfer cost, which is what decides the
answer for three of the four.

None of the four exists in the 0.34 tree; all four are proposals. **None was
adopted**, and the measurements below are why. Two of the earlier write-ups of
this backlog over-stated a win by measuring device arithmetic without counting
the data movement; section 1 corrects that.

## 1. Cube resize instead of CPU resize — the win is real but small once transfer is counted

Today every camera frame is decoded and resized on the CPU: `Image.open` →
`convert("RGB")` → per-slice `resize((448, 448), BICUBIC)`. The device reaches
the same result through `F.interpolate` on the Cube unit.

The naive comparison — CPU resize against a device `interpolate` that ignores
the transfers — suggests 21–35 ms per frame. **That number is wrong** because it
never moves the pixels. Split by stage, one slice:

| stage | 640×480 | 1280×720 |
| --- | ---: | ---: |
| PIL BICUBIC resize | 5.969 ms | 12.924 ms |
| host → device | 1.207 ms | 3.464 ms |
| `interpolate` on Cube | **0.110 ms** | **0.155 ms** |
| device → host + PIL wrap | 0.715 ms | 0.721 ms |
| **device path total** | **2.032 ms** | **4.340 ms** |
| **net saving per slice** | **3.9 ms** | **8.6 ms** |

The Cube unit does the resize in 0.11–0.16 ms — 50x faster than PIL — but the
round trip costs 1.9–4.2 ms, which is what the payable number is.

Batching every slice into one transfer makes it **worse**, not better:

| frame | CPU, per slice | one batched device call |
| --- | ---: | ---: |
| 640×480, 4 slices | 15.873 ms | 29.025 ms (0.55x) |
| 1280×720, 6 slices | 33.602 ms | 47.924 ms (0.70x) |

The batched output tensor is larger than the inputs it replaces, so the device →
host copy grows faster than the launch amortisation saves.

Fidelity, measured against PIL BICUBIC with `antialias=True`: mean absolute
difference 0.17–0.23 grey levels, 0–0.17% of pixels off by more than 2. Without
`antialias` the two disagree by a mean of 3.9 (60% of pixels), because PIL's
BICUBIC is an antialiased Keys kernel — so any port must set the flag.

Verdict: **not adopted.** 3.9–8.6 ms per slice does not pay for relocating
preprocessing across the device boundary, and the per-frame aggregate is worse.
The useful conclusion is that the Cube unit is not the problem — the transfer
is, which is the same lesson the CPU-resize path already reflects.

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
is not where duplex latency lives.

Put against the served numbers this PR actually reports (duplex C1 RTF 0.148 at
3.96 s of audio, so ~586 ms of generation per request), 0.95 ms is **0.2%**:
C1 would move 0.1480 -> 0.1478 and C8 0.2360 -> 0.2358, both inside run-to-run
spread. Adopting it would add a per-token int8 activation path on an 8B MoE —
the accuracy review alone outgrows the change.

Verdict: **not adopted.** It is worth revisiting only for a prefill-dominated
workload (long prompts, few output tokens), not for duplex latency.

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
| Cube resize | `interpolate` 0.11 ms, transfers 1.9–4.2 ms | 3.9–8.6 ms per slice net; batching is negative | **reject** — transfer eats the win |
| Thinker W8A8 | quant matmul APIs present | 0.95 ms per prefill step = **0.2% of C1** | **reject** — below noise |
| Whisper paged KV | paged backend present | 32.55 → 6.68 ms component | **blocked** — 0/242 embeddings equal |
| SigLIP grouped QKV | bf16/quant matmul present | 0.31 ms/frame (1.3%) | reject — payoff vs hazard |

All four were measured on the device and none is worth adopting. The pattern
behind three of the rejections is the same one the existing CPU paths already
encode: on this device the arithmetic is nearly free and the data movement is
not, so an optimisation that adds a round trip has to beat its own transfer cost
before it can beat the CPU. W8A8 is the opposite case — no transfer, real
arithmetic saving — and it is still 0.2% of a request, because duplex latency
sits in per-frame scheduling and the vocoder, not in prefill FLOPs.

The honest summary of the backlog: after measuring all twelve items, the ones
that moved duplex RTF were **deployment topology** (one device per stage, 0.62 ->
0.38) and **vocoder step count** (5 -> 3, 0.38 -> 0.24). The kernel-level items
did not, and the two that were adopted alongside them (JPEG direct decode,
Talker graph reuse across batch widths) are both about removing work rather than
adding a faster unit.
