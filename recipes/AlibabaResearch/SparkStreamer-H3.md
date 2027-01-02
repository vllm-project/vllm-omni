# SparkStreamer-H3 Serving Recipe

SparkStreamer-H3 turns the 33B MiniMax-H3 audio-video DiT into a 4-step
chunk-causal streaming generator with RoLA block-sparse attention and MXFP8
quantization-aware training (QAT).

## Validation status

- **Verified on real checkpoints (`2× NVIDIA A100-SXM4-80GB`, `tensor_parallel_size: 2`, `sparkstreamer_allow_tp: true`, `sparkstreamer_text_encoder_device: cpu`, `sparkstreamer_vae_tiling: true`)** with MiniMax-H3 33B base + released Stage-7 live adapter (`alibabagroup/SparkStreamer-H3-33B-158F-4Step-FP8`, `adapter.pt` + `h3_silence_153_158_170.safetensors`) at `768×1344 @ 24 fps`, `seed=42`:
    - **39 frames (3 chunks; chunks 0–1 dense, chunk 2 RoLA Triton block-sparse)**: init `127.81s`, generate `102.12s`, peak GPU memory `64,469 MiB` (TP0, FP32 GPU Video VAE + Audio VAE) / `53,463 MiB` (TP1). Verified muxed `h264+aac` output: `39` frames (`1.6250s`, `mean_abs_frame_diff=5.31`), `32 kHz` stereo audio (`52,000` samples, `1.6250s`, `rms=0.00552`, `peak=0.04207`, finite), AV duration diff `0.0000s`.
    - **158 frames (10 chunks; chunks 2–9 RoLA sparse, chunks 6–9 KV sliding-window eviction + AV `time_trim`)**: init `84.03s`, generate `198.16s`, peak GPU memory `72,977 MiB` (TP0, BF16 GPU Video VAE + FP32 Audio VAE) / `67,659 MiB` (TP1). Verified muxed `h264+aac` output: `158` frames (`6.5833s`, `mean_abs_frame_diff=4.45`), `32 kHz` stereo audio (`210,400` samples / `263` latents, `6.5750s`, `rms=0.00592`, `peak=0.13515`, finite), AV duration diff `0.0083s` (`0.20` frame).
- **Measured 80 GB memory boundaries for unsharded BF16 live LoRA (`62.48 GiB` transformer + `8.34 GiB` live LoRA sidecar = `70.82 GiB/GPU`)**:
    - `1× A100 80GB` (`tp=1, ulysses=1`, CPU encoder & CPU VAE, `22f`): OOM on chunk 0 KV commit (`81,073 MiB / 79.25 GiB`).
    - `4× A100 80GB` (`ulysses_degree: 4` per `sparkstreamer_h3.yaml`, CPU encoder & CPU VAE, `39f`): chunks 0–1 complete, OOM entering chunk 2 RoLA (`81,147 MiB / 79.25 GiB`, `74.34 GiB` PyTorch allocated + `~3.2 GiB` NCCL/CUDA context). Running `ulysses_degree: 4` with unsharded BF16 live LoRA therefore requires `>80 GB` GPUs (e.g. H200/B200) or packed QAT merged weights; on 80 GB GPUs use `tensor_parallel_size: 2` with `sparkstreamer_allow_tp: true`.
- **Unverified paths**: SM89+ FP8 `_scaled_mm`, SM100+ native `tl.dot_scaled`, packed `merged/` real-weight serving, and the video-only AR step-execution profile (`sparkstreamer_h3_ar.yaml`, where `gpu_memory_fraction: 0.6` does not guarantee fit on a given GPU).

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
