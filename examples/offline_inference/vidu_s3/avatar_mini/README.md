# Avatar Mini WebSocket benchmark on Ascend 910B2C

For the named single-card and eight-card profiles, start with the
[shared launcher](../../../vidu_s3/avatar_mini/README.md). The commands below
remain available for running individual kernel comparisons and reference profiles.

## Single card

Use one visible 910B2C, one diffusion worker, and `CP=1`. Backbone, Refiner,
LightVAE, and the conditioning models share the card. The first window
contains 13 frames; each subsequent window carries 12 frames at 24 FPS.

```bash
VIDU_CARD=0 VIDU_RUN_TIMEOUT=435s \
  bash examples/offline_inference/vidu_s3/avatar_mini/benchmark_single_card.sh \
  official-full /tmp/avatar-single-721 1 --warmup-frames 25 --request-timeout 340
```

The default `VIDU_SINGLE_PROFILE=balanced` maintains the original history
length without holding a second copy of the packed history for every layer.
Use `VIDU_SINGLE_PROFILE=baseline` for the CP1 reference. Use `portable` only
to reproduce the short history packing experiments: it ran out of memory on
the 241-frame example. `--profile-npu` records a single warmed request via the
worker profiler; keep that separate from release latency runs.
See [online serving](../../../online_serving/vidu_s3/avatar_mini/README.md).

## Eight cards

Run the benchmark with the local Avatar Mini checkpoint and the official
Vidu-S3 assets. `long` means 241 frames; `official-full` means 721 frames.
Both use 768 × 1376 at 24 FPS. The first request is cold and the following
requests reuse the loaded models.

```bash
HCCL_OP_EXPANSION_MODE=AIV python -u \
  examples/offline_inference/vidu_s3/avatar_mini/benchmark_stream.py \
  --model /path/to/Vidu-S3-Avatar-Mini --assets /path/to/Vidu-S3/assets \
  --case official-full --mode overlap --transport websocket --repeat 3 \
  --pack-history --reuse-caption --compact-modulation --native-norm --tiled-rope \
  --lossless-vae --image-conv2d --compact-decode-gather --async-rgb \
  --backbone-tiled-rope --implicit-vae-padding --fast-conditioning-transfer \
  --precompute-upscale --transposed-int8 --refiner-overlap-v-exchange \
  --implicit-feedback-padding --prefetch-latents --refiner-bsnd \
  --output /path/to/results
```

`--refiner-bsnd` stores video Q/K in sequence order after RoPE and supplies
the corresponding layout to the same Ascend fused attention operator. It
requires the overlap or single-card topology, native normalization and tiled RoPE. Up to
65,535 tokens use the BSND operator; larger inputs use the existing attention
path. Leave off `--refiner-bsnd` to reproduce the matched control.

`--implicit-feedback-padding` passes symmetric padding directly to the existing
single-frame encoder convolution. `--prefetch-latents` posts the next CPU
receive while the Refiner processes the current window. These options default
to off. `results.json` records client media arrival times and video/audio
metadata. Each request also saves the first playable prefix and the full MP4.

To compare the Refiner kernel changes in the workspace runtime, run:

```bash
bash examples/offline_inference/vidu_s3/avatar_mini/benchmark_refiner_websocket.sh \
  official-full both /tmp/vidu-refiner-kernels-721 3
```

The wrapper supports `control`, `joint`, `fc2`, and `both`. `joint`
(`--refiner-joint-qkv`) requires BSND attention and overlapping the video V
exchange. RoPE and the V exchange write directly into the video prefix of the
joint attention inputs. `fc2` (`--refiner-predequant-fc2`) keeps a BF16 cache
for the video MLP's second projection, built from the INT8 weights on CPU
before device transfer. The cache adds about 2 GiB per Refiner device; other
projections keep their existing INT8 path. Both flags default to off.

To also enable the verified codec and conditioning changes, append
`--fused-vae-norm --sharded-feedback --parallel-conditioning`. The first flag
keeps the reference VAE norm reduction and combines its BF16 epilogue.
Sharded feedback runs the first Wan encoder stage across the four Refiner
devices for a single 768×1376 frame, then rejoins before global attention.
Parallel conditioning puts audio preparation on the Backbone leader while the
Refiner leader prepares text. All three flags default to off.

The measured real-time configuration for the official 721-frame clip uses the
following command. Use `long` for the 241-frame parity check and a fresh output
directory for every run.

```bash
VIDU_RUN_TIMEOUT=236s bash examples/offline_inference/vidu_s3/avatar_mini/benchmark_refiner_websocket.sh \
  official-full both /tmp/vidu-avatar-721-qualified 4 \
  --fused-vae-norm --sharded-feedback --parallel-conditioning --sharded-dac \
  --deferred-rgb --refiner-cache-positions --parallel-portraits --trim-decode-halo \
  --overlap-decode-stages --split-media-gather --precompute-refiner-noise \
  --device-latent-bridge --packed-media-gather
```

The producer applies the original per-frame seeded noise after upscaling and
sends the FP32 latent via HCCL. The Refiner overlaps the two LightVAE decoder
stages, gathers only the unmodified BF16 tail for feedback, and sends RGB8
stripes to the output rank on a separate stream. The bottom stripe applies the
same watermark using one mask per request. Measure `session.done` and the gaps
between actual media messages; an RTF of 1 for 721 frames permits 30.041667 s.
The three warm requests qualified on the test host. Cold and 241-frame requests
are useful for parity and startup characterization; their end-to-end RTF can
exceed 1.
