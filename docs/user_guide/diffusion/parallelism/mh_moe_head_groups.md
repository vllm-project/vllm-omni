# Cross-Card MoE Experts (MHMoE Head Groups) Guide

## Table of Content

- [Overview](#overview)
- [Quick Start](#quick-start)
- [Configuration Parameters](#configuration-parameters)
- [How It Works with Weight Offloading](#how-it-works-with-weight-offloading)
- [Best Practices](#best-practices)
- [Summary](#summary)

---

## Overview

Multi-head MoE models such as MAGI-2-preview keep a separate expert set for every MoE head. In the native path each device stores whole heads, so the number of devices that can share the expert weights is limited by the number of heads: with 12 heads and 8 devices, only 6 devices hold real expert weights and the other 2 devices idle during the MoE computation.

Cross-card MoE experts, enabled with `--mh-moe-num-head-groups`, split the heads into groups and let two devices share the experts of one group. Every device stores only its half of the group's experts and obtains the other half from its partner device with a weight allgather before each MoE layer. All devices then hold the complete expert set of their group and take part in the MoE computation.

The weight allgather runs on a separate communication stream. `--mh-moe-prefetch-overlap-layers` selects how much computation hides it:

- `0` (default): a MoE block issues its own gather when it starts, and only the attention of that block hides the transfer.
- `1`: every block issues the gather for the next block's MoE weights when it starts, so the whole block hides the transfer. A second gather buffer keeps one layer's weights available while the next layer's weights are being gathered.

The gathered weights are identical to the unsharded expert weights, so the output is the same as with the native path.

!!! note "Requirements"
    Cross-card MoE experts require tensor parallel size 1, data parallel size 1, CFG parallel size 1 and sequence parallel size greater than 1. They cannot be combined with HSDP. The head grid spans exactly one sequence-parallel group.

    Cross-card MoE experts are currently supported on NPU only; any other platform is rejected at startup. On CUDA and MUSA the reason is that the MoE layers pack the expert weights into a fused layout once after loading, which does not fit the per-card expert shards that the weight gather rebuilds every layer.

---

## Quick Start

### Basic Usage

```bash
vllm serve /path/to/MAGI-2-preview --omni --model-class-name Magi2Pipeline \
  --num-gpus 8 --tensor-parallel-size 1 --ulysses-degree 8 \
  --mh-moe-num-head-groups 4 \
  --mh-moe-prefetch-overlap-layers 1
```

For MAGI-2-preview on 8 devices, 4 head groups give 3 heads per group, 2 devices per group and 384 experts per device. The service log confirms the layout:

```text
Cross-card experts: resolved layout (head_group_size=4, cards_per_group=2, heads_per_group=3,
experts_per_group=768, experts_per_card=384, world_size=8)
Cross-card experts: GatherScheduler installed on 36 MoE blocks of Magi2PreviewTransformer (prefetch overlap layers=1)
Cross-card experts: 37 layer hooks on 40 DiT blocks
Cross-card experts: allocated shared gather slot 0 on npu:0 (6 parameters, 1.41 GiB)
```

---

## Configuration Parameters

| Parameter                          | Type   | Default   | Description                                                                                                                                                                                                                                                                                                               |
| ---------------------------------- | ------ | --------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `--mh-moe-num-head-groups`         | int    | 0         | Number of head groups for cross-card MoE experts. `0` disables the feature and uses the native path. The value must divide both the number of MoE heads and the number of devices                                                                                                                                         |
| `--mh-moe-prefetch-overlap-layers` | int    | 0         | Layers of compute used to hide one MoE weight gather while cross-card experts are active. `0`: the gather is issued at the start of the layer that uses it and is hidden by that layer's attention only. `1`: the gather is issued one block ahead and is hidden by the whole block. Other values are rejected at startup |

Both options are also fields of `OmniDiffusionConfig`, named `mh_moe_num_head_groups` and `mh_moe_prefetch_overlap_layers`.

!!! note
    `--mh-moe-prefetch-overlap-layers` has no effect when `--mh-moe-num-head-groups` is `0`.

---

## How It Works with Weight Offloading

Cross-card MoE experts can be combined with layerwise weight offloading. In that case the expert weights of the next block are streamed onto the device by the offloader while the current block runs, and the weight gather has to wait for that stream to finish.

The offloader exposes this through one interface, defined in `vllm_omni/diffusion/offloader/base.py`:

- A block hook that prefetches the weights of its `next_block` implements `BlockWeightPrefetchHook`: it provides the `next_block` attribute and a `prefetch_ready_event()` method that returns the completion event of its latest prefetch.
- `prefetch_ready_event(block, next_block)` returns that event for the hook on `block` that prefetches `next_block`, or `None` when no such hook exists.

The gather scheduler only uses this interface, so it does not depend on a particular offload backend:

| Situation                                                                          | Behavior                                                               |
| ---------------------------------------------------------------------------------- | ---------------------------------------------------------------------- |
| A hook on the current block is prefetching the next block's weights                | The gather waits for the prefetch event, then starts                   |
| Nothing is prefetching the next block's weights and they are already on the device | The gather starts right away                                           |
| The next block's weights are not on the device yet                                 | The gather is deferred to the start of the block that uses the weights |

Both layerwise offload backends (`--enable-layerwise-offload` and `--enable-distributed-layerwise-offload`) implement the interface. A new offload backend integrates with cross-card MoE experts by implementing the same interface on its block hooks; the gather scheduler needs no change.

---

## Best Practices

### When to Use

- Models with more MoE heads than can be spread evenly over the devices, where the native path leaves devices without expert weights.
- Deployments that want lower per-device expert memory: each device stores only its share of the group's experts.

### Choosing the Overlap Setting

- Use `1` when the expert weights stay resident on the device. The attention window of one block is usually shorter than the gather, so with `0` part of the gather is exposed and the MoE layer waits for it.
- With layerwise weight offloading the block takes longer because it also waits for the streamed weights, so `0` may already hide the gather.
- `1` allocates one additional gather buffer per device. For MAGI-2-preview each buffer is 1.41 GiB.

---

## Summary

Cross-card MoE experts share the experts of one head group between two devices, so every device holds only half of the group's experts. The weight allgather that completes the expert set can be hidden behind the whole preceding block with `--mh-moe-prefetch-overlap-layers 1`. The feature works with layerwise weight offloading through the `BlockWeightPrefetchHook` interface and produces the same output as the native path.
