# SparkStreamer-H3 Serving Recipe

SparkStreamer-H3 turns the 33B MiniMax-H3 audio-video DiT into a 4-step
chunk-causal streaming generator with RoLA block-sparse attention and MXFP8
quantization-aware training (QAT).

## Validation status

Both profiles are experimental. Only CPU contract tests have run. Real-checkpoint
video generation, audio output and audio-video alignment remain unverified.
GPU memory use is unmeasured for both four-GPU Ulysses and single-card
streaming. The AR profile sets `gpu_memory_fraction: 0.6` for KV allocation.
This setting does not establish that a given GPU can run the model.

## Checkpoints

- **Base backbone**: convert `MiniMaxAI/MiniMax-H3` to the Diffusers layout
  (transformer, Qwen3-VL text encoder, tokenizer, processor, video VAE, audio
  VAE).
- **Adapter checkpoint (Stage-7 chunk-causal AV)**:
  `alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8` (RoLA + SGF+ writer +
  MXFP8 QAT).
- **Single-card packed merged export**: the `merged/` subfolder of
  `alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8` merges the student into
  packed MXFP8 transformer shards for block streaming from host
  memory.

## Deploy Profiles

- `vllm_omni/deploy/sparkstreamer_h3.yaml`: full-rollout profile for Stage-7
  chunk-causal audio-video checkpoints (4-GPU Ulysses).
- `vllm_omni/deploy/sparkstreamer_h3_ar.yaml`: AR-Diffusion step-execution
  profile (`ARDiffusionEngine`, `step_execution: true`,
  `streaming_output: true`) for video-only chunk streaming checkpoints.

The AR profile does not support playback pacing. Omit both `streaming_pacing`
and `streaming_buffer_seconds` because the VAE can delay frames until the final flush.

## Configuration

All serving knobs are configured through `model_config` in the deploy YAML
(prefixed with `sparkstreamer_*`):

- `sparkstreamer_checkpoint_path`: path to a Stage 5–7 adapter checkpoint
  directory (mutually exclusive with `sparkstreamer_merged_transformer`).
- `sparkstreamer_merged_transformer`: path to a packed merged transformer
  directory (pair with `--quantization sparkstreamer_qat`).
- `sparkstreamer_rola_enabled`, `sparkstreamer_rola_provider` (`triton`),
  `sparkstreamer_rola_topk_ratio` (`0.1`), `sparkstreamer_rola_block_size`
  (`64`): RoLA block-sparse attention controls.
- `sparkstreamer_single_card`: enables the single-GPU streaming preset
  (`offload_blocks: 50`, `offload_mode: streaming`, `adaln_offload: true`,
  `vae_layerwise: true`, `encoder_layerwise: true`, `kv_offload: auto`).
- `sparkstreamer_vae_tiling`, `sparkstreamer_vae_tiles`,
  `sparkstreamer_video_vae_dtype`: video VAE decode memory and tiling controls.

## Launch

Stage-7 chunk-causal AV serving (4-GPU Ulysses):

```bash
vllm serve /path/to/MiniMax-H3-diffusers \
  --omni \
  --deploy-config vllm_omni/deploy/sparkstreamer_h3.yaml
```

Video-only AR step-execution serving:

```bash
vllm serve /path/to/MiniMax-H3-diffusers \
  --omni \
  --deploy-config vllm_omni/deploy/sparkstreamer_h3_ar.yaml
```

Set `model_config.sparkstreamer_checkpoint_path` (or
`model_config.sparkstreamer_merged_transformer` with
`--quantization sparkstreamer_qat`) in a copy of the deploy YAML before
launching.
