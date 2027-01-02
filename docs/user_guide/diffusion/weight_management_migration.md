# Migrating MAGI-2 to unified weight management

The default `legacy` backend stages MAGI-2 auxiliary components separately.
With `--weight-backend unified`, the offload policy controls placement.
Select `text_encoder` and `vae` explicitly to stage them as whole modules.

## Released MAGI-2

[Prepare the five checkpoint directories](../../../recipes/SandAI/MAGI-2/README.md#prepare-the-checkpoint)
under `/models/MAGI-2`. For `sand-ai/MAGI-2`, use native BF16 weights.
Keep `magi2_reference_parallel_size` and `magi2_vae_encoder_parallel_size`
at 1. Deployments using FlashInfer MoE, quantization, HSDP or merged LoRA
need the legacy backend.

The text encoder TP size must be 1, 2, 4 or 8 and divide the product
of DiT TP and sequence parallel sizes. This example uses eight Ulysses
ranks, eight-way text TP and tiled VAE decoding across eight GPUs.

```bash
vllm serve /models/MAGI-2 --omni --model-class-name Magi2VideoPipeline \
  --num-gpus 8 --tensor-parallel-size 1 --ulysses-degree 8 \
  --text-encoder-tp-size 8 --dtype bfloat16 --enforce-eager --max-num-seqs 1 \
  --vae-patch-parallel-size 8 --vae-parallel-mode tile --vae-use-tiling \
  --init-timeout 2400 --stage-init-timeout 1800 \
  --weight-backend unified \
  --diffusion-offload-policy '{"components":{"dit":{"mode":"layer","weight_transfer":"allgather"},"text_encoder":{"mode":"module"},"vae":{"mode":"module"}}}'
```

With `allgather`, the planner groups replicas of each shard. Each rank
transfers its own expert banks locally. The `distributed-layerwise` preset
selects the same DiT transfers and leaves the text encoder and VAEs on
the device. For rank-local whole-block transfers, set `weight_transfer`
to `rank-local` in the command above.

To name the two groups explicitly, replace the JSON argument with the
following policy. Include both groups when using this form.

```json
{
  "components": {
    "transformer": {"mode": "layer", "weight_transfer": "allgather", "units": ["dense"]},
    "moe": {"mode": "layer", "weight_transfer": "rank-local", "units": ["banks"]},
    "text_encoder": {"mode": "module"},
    "vae": {"mode": "module"}
  }
}
```

The `dense` group includes attention and non-expert MLPs. Each rank streams
its own MoE banks. Hyperconnection weights stay resident. See the
[checkpoint layout](../../design/module/diffusion/weight_management.md#magi-2-base-checkpoint-ownership).

## MAGI-2 Preview

Use `Magi2Pipeline` and `--text-encoder-tp-size 1` for `sand-ai/MAGI-2-preview`.
Preview declares a single
`transformer` with repeated blocks. The released model's `dense` and `banks`
groups are unavailable.

For sequence parallelism alone (TP, CFG and DP sizes all 1), each SP
rank owns a different MoE head shard. A layer policy requesting AllGather
therefore uses rank-local transfers. Only ranks with replicas of the same
shard can gather a layer together.

For data parallelism, keep tensor, CFG and VAE
patch parallel sizes at 1. See the [Preview launch options](../../../recipes/SandAI/MAGI-2-preview/MAGI-2-preview-L20X.md#unified-weight-management).

## Check the effective policy

Review [legacy flag translation](cpu_offload.md#legacy-flag-translation)
and inspect the [startup events](startup_and_loading.md#unified-startup).
The old distributed `--dlo-resident-layers` count applies to released
MAGI-2 with rank-local transfers. Preview ignores this count and logs
`legacy_resident_ignored`. Use `resident_layers` on a rank-local DiT layer
policy to specify a resident prefix directly.

For either pipeline, `vae` selects `image_vae`, `video_decoder` and the
audio component (`audio_vae` on MAGI-2 or `audio_decoder` on Preview).
Check their `component_plan` entries before relying on auxiliary offload.
