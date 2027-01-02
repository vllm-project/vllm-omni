# SparkStreamer-H3 Serving Recipe

SparkStreamer-H3 turns the 33B MiniMax-H3 audio-video DiT into a 4-step
chunk-causal streaming generator with RoLA block-sparse attention and MXFP8
quantization-aware training (QAT).

## Validation status

Both profiles are experimental. Only CPU contract tests have run. Real-checkpoint
video generation, audio output and audio-video alignment remain unverified.
GPU memory use is unmeasured for four-GPU Ulysses serving. The AR profile sets
`gpu_memory_fraction: 0.6` for KV allocation. This setting does not establish
that a given GPU can run the model.

## Checkpoints

- **Base backbone**: convert `MiniMaxAI/MiniMax-H3` to the Diffusers layout
  (transformer, Qwen3-VL text encoder, tokenizer, processor, video VAE, audio
  VAE).
- **Adapter checkpoint (Stage-7 chunk-causal AV)**:
  `alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8` (RoLA + SGF+ writer;
  `sparkstreamer_checkpoint_path` loads the live LoRA sidecar in unquantized
  BF16).
- **Packed merged export**: the `merged/` subfolder of
  `alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8` merges the student into
  packed MXFP8/NVFP4 transformer shards for `--quantization sparkstreamer_qat`.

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

- `sparkstreamer_checkpoint_path`: path to an SGF / SGF+ adapter checkpoint
  directory (BF16 live LoRA sidecar; mutually exclusive with
  `sparkstreamer_merged_transformer` and `--quantization sparkstreamer_qat`).
- `sparkstreamer_merged_transformer`: path to a packed merged transformer
  directory (root shards or a `transformer/` subfolder; pair with
  `--quantization sparkstreamer_qat`).
- `sparkstreamer_sgf_plus_writer`: optional standalone SGF+ writer correction
  directory for pre-merged weights.
- `sparkstreamer_rola_checkpoint_path`, `sparkstreamer_sgf_plus_split_rola`:
  optional standalone RoLA sidecar weights and split writer RoLA flag for
  pre-merged transformer weights.
- `sparkstreamer_rola_enabled`, `sparkstreamer_rola_provider` (`triton`),
  `sparkstreamer_rola_topk_ratio` (`0.1`), `sparkstreamer_rola_block_size`
  (`64`): RoLA block-sparse attention controls.
- `sparkstreamer_adaln_offload`: offloads AdaLN projections to host memory for
  pre-merged transformer weights.
- `sparkstreamer_vae_tiling`, `sparkstreamer_video_vae_dtype`: video VAE decode
  tiling and precision controls.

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
