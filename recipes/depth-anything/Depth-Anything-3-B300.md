# Depth Anything 3 multi-view depth and camera estimation — B300

## Summary

- Vendor: ByteDance / Depth Anything team
- Model: `depth-anything/DA3-SMALL`, `depth-anything/DA3-BASE`,
  `depth-anything/DA3-LARGE-1.1`, `depth-anything/DA3-GIANT-1.1` (and the
  earlier `DA3-LARGE`, `DA3-GIANT`)
- Task: Depth, confidence and camera intrinsics/extrinsics for frames sampled
  from a video, estimated jointly
- Mode: Online serving (`POST /v1/videos/depth`) and offline `Omni.generate`
- Hardware: 1x NVIDIA B300 288GB
- Maintainer: Community

## When to use this recipe

Serve Depth Anything 3 when you need the camera along with the depth: a
consistent set of depth maps, intrinsics and world-to-camera poses for a clip,
for example to lift a video into a 3D layout, to place virtual objects or
cameras in it, or to condition video generation on geometry. For depth alone on
every frame of a long video, use
[Video Depth Anything](Video-Depth-Anything-H200.md) instead: it has no view
limit and its depth is smoother over time.

## Supported model contract

| Item | Contract |
| ---- | -------- |
| Endpoint | `POST /v1/videos/depth` ([Video Depth API](../../docs/serving/video_depth_api.md)) |
| Input | One uploaded video (up to 512 MiB and 2048 frames, any container PyAV decodes) |
| Views | Frames `0, s, 2s, ...` for `frame_stride` `s`, at most 128 per request at `input_size` up to 504 (fewer above: 31 at 1022). Without `frame_stride`, the smallest stride that fits the clip |
| Options | `input_size` (network long side, multiple of 14, default 504, the reference `process_res`), `max_res` (bound on the returned long side, default 1280, `-1` keeps the input size), `frame_stride`, `return_depth` |
| Output | Per view: depth `[H, W]` at the (possibly downscaled) input size as an H.264 depth video; a 3×3 intrinsics matrix in pixels of that size and a 3×4 world-to-camera matrix (OpenCV axes), anchored to the first returned frame. With `return_depth=true` also raw float16 depth and confidence (NPZ) |
| Depth type | z-depth growing with distance, in an arbitrary scale shared by all views of the request and by the camera translations (`metric: false`, `inverse: false`) |
| Checkpoints | The six any-view repositories above, each served from the Hub or from a local directory holding its `config.json` and `model.safetensors`. The size comes from `model_name` in `config.json`. `DA3-GIANT` and `DA3-GIANT-1.1` currently ship the same weights file |
| Licenses | Code Apache-2.0. `DA3-SMALL` and `DA3-BASE` weights Apache-2.0; `DA3-LARGE`, `DA3-GIANT` and `DA3-GIANT-1.1` weights CC BY-NC 4.0. For `DA3-LARGE-1.1` the Hugging Face model card says Apache-2.0 while the upstream README lists CC BY-NC 4.0: the two disagree, so check with the authors before commercial use |
| Not covered | `DA3METRIC-LARGE`, `DA3MONO-LARGE` and `DA3NESTED-GIANT-LARGE(-1.1)` (other heads, nested networks); pose-conditioned input (the camera encoder); the ray-based pose head (`use_ray_pose`); the Gaussian-splat head of the giant model; the reference's export formats. The checkpoint tensors of these parts are skipped at load |

## References

- Upstream: <https://github.com/ByteDance-Seed/Depth-Anything-3>, <https://huggingface.co/depth-anything>
- Paper: Depth Anything 3: Recovering the Visual Space from Any Views
- Reference implementation used for parity and performance: `ByteDance-Seed/Depth-Anything-3@3d835ec`
- Related example under `examples/`: none; the endpoint is used with `curl` as shown below

## Hardware

- Accelerator model and per-device memory: NVIDIA B300, 288 GB
- Number of devices: 1
- Device interconnect: not used
- Host memory: not a constraint; the float16 outputs of one request are held in host memory
- Qualification scope: single-request online serving of the four model sizes, and one offline run

## Software environment

- OS: Ubuntu 24.04.4 LTS
- Python: 3.12.3
- Driver / runtime: NVIDIA 595.112.07, CUDA 13.0 runtime, PyTorch 2.14.0
- vLLM version: 0.34.0
- vLLM-Omni version or commit: `7680212cd` plus this change

## Command

```bash
vllm serve depth-anything/DA3-LARGE-1.1 --omni --port 8091
```

Swap in any of the other repositories to serve that size. Weights stay in
FP32. The encoder runs under FP16 autocast and the depth head and camera
decoder in FP32; add `--dtype float32` for full FP32 (six to seven times
slower on this GPU).

## Verification

The clip is `assets/examples/robot_unitree.mp4` of the reference repository
(1024x576, 175 frames in the header, 49.4 fps).

```bash
curl -s http://localhost:8091/v1/videos/depth \
  -F "video=@robot_unitree.mp4" -F "frame_stride=25" -F "return_depth=true" \
  | tee result.json | jq '{width, height, num_frames, fps, metric, inverse, frame_indices, first: .cameras.extrinsics[0]}'
jq -r .video result.json | base64 -d > depth.mp4
```

Expected: `1024x576`, 7 frames at 1.98 fps, `metric: false`,
`inverse: false`, `frame_indices` `[0, 25, 50, 75, 100, 125, 150]` and the
first camera `[[1,0,0,0],[0,1,0,0],[0,0,1,0]]`. Without `frame_stride` the
same clip is sampled every second frame: 87 frames at 24.72 fps.

## Notes

All numbers below are for two clips: `robot_unitree.mp4` (see Verification;
174 decodable frames, sampled every second frame by default: 87 views of
504x280) and a 124-frame 480x832 clip with a static camera (124 views of
294x504).

- Speed (FP16 autocast, warm server, end to end over HTTP on the same host,
  including upload, decoding, the forward pass, the H.264 encode and, with
  `return_depth=true`, resizing and packing depth and confidence; median of 5
  and 3 requests):

  | Model | Clip | Views | Depth video and cameras | With raw depth and confidence |
  | ----- | ---- | ----- | ----------------------- | ----------------------------- |
  | Small | 1024x576 | 87 | 1.9 s | 5.3 s (117 MiB response) |
  | Small | 480x832 | 124 | 1.6 s | 4.7 s (106 MiB) |
  | Base | 1024x576 | 87 | 1.9 s | 5.1 s (114 MiB) |
  | Base | 480x832 | 124 | 1.8 s | 4.7 s (108 MiB) |
  | Large-1.1 | 1024x576 | 87 | 2.2 s | 5.3 s (107 MiB) |
  | Large-1.1 | 480x832 | 124 | 2.3 s | 5.2 s (96 MiB) |
  | Giant-1.1 | 1024x576 | 87 | 2.9 s | 6.2 s (105 MiB) |
  | Giant-1.1 | 480x832 | 124 | 3.9 s | 6.7 s (95 MiB) |

  A request for 7 or 8 views with raw maps took 0.3 to 0.8 s for every size.
  The first request after startup took 9 to 27 s.
- Against the reference (same input tensors, same autocast precision, one
  process per side, 7 timed forwards after 2 warm-up ones): one forward of
  this port takes 83% to 95% of the reference's time and 1% to 6% less peak
  memory, because the auxiliary ray branch is not built; the outputs of the
  two are byte-identical.

  | Model | Views | This port | Reference | Peak memory (port / reference) |
  | ----- | ----- | --------- | --------- | ------------------------------ |
  | Small | 87 of 504x280 | 0.116 s | 0.141 s | 2.4 / 2.4 GiB |
  | Small | 124 of 294x504 | 0.224 s | 0.257 s | 3.3 / 3.4 GiB |
  | Base | 87 of 504x280 | 0.223 s | 0.262 s | 4.4 / 4.6 GiB |
  | Base | 124 of 294x504 | 0.426 s | 0.487 s | 6.1 / 6.3 GiB |
  | Large-1.1 | 87 of 504x280 | 0.561 s | 0.643 s | 7.0 / 7.4 GiB |
  | Large-1.1 | 124 of 294x504 | 1.083 s | 1.210 s | 9.1 / 9.6 GiB |
  | Giant-1.1 | 87 of 504x280 | 1.384 s | 1.469 s | 12.1 / 12.8 GiB |
  | Giant-1.1 | 124 of 294x504 | 2.721 s | 2.851 s | 15.6 / 16.0 GiB |

  Medians under FP16 autocast; the spread of the 7 forwards is below 1% except
  for Small (up to 6%). BF16 autocast gives the same times within 1%.
- Memory usage: peak GPU memory allocated by PyTorch during one forward
  (including the weights: 0.1 GiB Small, 0.4 GiB Base, 1.3 GiB Large, 4.5 GiB
  Giant) and its median time, at `input_size` 504 under FP16 autocast, on
  synthetic inputs. Memory grows linearly and time quadratically with
  views × patches:

  | Model | Views | 16:9 (504x280) | 1:1 (504x504) |
  | ----- | ----- | -------------- | ------------- |
  | Large-1.1 | 31 | 4.3 GiB, 0.13 s | 6.7 GiB, 0.30 s |
  | Large-1.1 | 62 | 5.8 GiB, 0.34 s | 9.4 GiB, 0.86 s |
  | Large-1.1 | 124 | 8.8 GiB, 1.0 s | 14.7 GiB, 2.8 s |
  | Large-1.1 | 248 | 15.6 GiB, 3.4 s | 27.0 GiB, 9.9 s |
  | Large-1.1 | 496 | 29.9 GiB, 12.1 s | 52.7 GiB, 37.3 s |
  | Giant-1.1 | 31 | 8.2 GiB, 0.31 s | 11.1 GiB, 0.71 s |
  | Giant-1.1 | 62 | 10.4 GiB, 0.82 s | 15.0 GiB, 2.1 s |
  | Giant-1.1 | 124 | 15.1 GiB, 2.5 s | 23.5 GiB, 7.1 s |
  | Giant-1.1 | 248 | 25.6 GiB, 8.5 s | 42.5 GiB, 25.6 s |
  | Giant-1.1 | 496 | 46.7 GiB, 31.2 s | not measured |

  The 128-view request limit follows from this table. At the limit the peak
  is, for 16:9 video and for square frames (the worst case): Small 3.2 and
  5.7 GiB, Base 6.0 and 10.5 GiB, Large 9.0 and 15.1 GiB, Giant 15.4 and
  24.1 GiB. These are allocated bytes on a 275 GiB GPU, where PyTorch reserved
  21.6 GiB for Large and 32.5 GiB for Giant on square frames; no smaller GPU
  was tested. Above `input_size` 504 the limit
  shrinks with the patch count (32 views at 1008) and the peak stays there:
  15.2 GiB for Large on 32 square 1008x1008 views. PyTorch's allocator
  reserves more than it allocates: over the server runs above `nvidia-smi`
  showed at most 6.6 GiB (Small), 12.0 GiB (Base), 18.0 GiB (Large) and
  26.9 GiB (Giant).
- Key flags: none are required. `--dtype float32` runs the encoder in FP32
  too: memory stays within 6% and the forward pass takes six to seven times as
  long (124 views of 504x280: Large 6.1 s against 1.0 s, Giant 16.8 s against
  2.5 s).
- Accuracy: on identical preprocessed inputs, and with both implementations in
  one process so that they use the same attention kernel, the network is
  bit-identical to the reference (`max |difference| = 0` for depth,
  confidence, extrinsics and intrinsics) in FP32 and under BF16 and FP16
  autocast, for all six repositories on 31 to 124 views of the two clips.
  The attention kernel matters under autocast: vLLM disables PyTorch's cuDNN
  scaled-dot-product-attention backend when it is imported, and the reference
  run on its own leaves it enabled. In FP32 the reference gives identical
  outputs either way. Under BF16 or FP16 autocast it does not (four served
  sizes, both clips, 7 to 124 views, 48 runs): the two kernels round
  differently, by 8e-5 to 1.6e-3 in depth (relative L2) while both pick the
  same reference view, and in 18 of the 48 runs the reference view changed
  too (see below), with depth then differing by 0.6% to 2.9% and the focal
  length by up to 4.7%. Expect differences of that size between a served
  response and a reference run that does not import vLLM. The preprocessing is
  byte-identical to the reference `InputProcessor` for those frames. Over
  HTTP, the responses of the four served sizes equal the reference run under
  FP16 autocast on the same decoded frames up to float16 storage: intrinsics
  and extrinsics identical (the first view is set to exactly `[I | 0]`, which
  the reference reaches within 1e-7), depth and confidence equal to the
  float16-rounded reference, that is within 4.9e-4 relative. The reference ran
  with the same attention kernel as the server for this comparison.
  Above `input_size` 504 the depth head decodes fewer views at a time than the
  reference's eight, which keeps its memory flat. Cameras stay identical and
  depth then differs by TF32 convolution rounding (mean relative 2e-5 to 6e-5,
  largest 4e-3, at 1008 with Large-1.1). With TF32 disabled, decoding eight
  views at a time, as the reference does, departs from every other chunk size
  at that resolution by up to 35% in single pixels, while the port's chunk
  sizes agree with single-view decoding within 3e-5; against the reference
  itself, depth then differs by up to 54% in single pixels.
- Precision: the reference autocasts to BF16 where the GPU supports it. With
  the reference view held fixed, relative L2 error of depth against FP32 on
  the two clips:

  | Model | FP16 autocast | BF16 autocast |
  | ----- | ------------- | ------------- |
  | Small | 1.1e-4, 3.8e-4 | 8.8e-4, 3.0e-3 |
  | Base | 1.5e-4, 3.2e-4 | 7.8e-4, 1.6e-3 |
  | Large-1.1 | 9.9e-5, 2.7e-4 | 8.6e-4, 2.1e-3 |
  | Giant-1.1 | 9.3e-5, 4.3e-4 | 1.1e-3, 4.5e-3 |

  BF16 drifts 5 to 12 times more, so the pipeline computes in FP16 for any
  `--dtype` except `float32`.
- Reference view: the encoder picks one view as the origin of its coordinate
  system from near-tied statistics of the views' class tokens, and rounding
  noise changes the pick. On those eight runs BF16 autocast picked another
  view than FP32 seven times and FP16 five times. A different reference view
  moved depth by 0.3% to 5% and the focal length by up to 4.7%, because the
  estimate itself depends on it. Poses are re-anchored to the first returned
  frame either way. Expect differences of this size against a reference run
  made at another precision or with another attention kernel, and between
  requests that send different sets of frames.
- Focal lengths: on the 16:9 clip `fy / fx` was 0.98 to 1.00 for every size.
  On the 480x832 clip it was 1.13 to 1.16 for Small, Base, Large and Giant
  (0.98 for Large-1.1), while the reference's ray-based pose head, which is
  not served, gave 1.01 to 1.04: for those four the focal length along the
  longer side agreed with the ray head within 3% and the one along the shorter
  side was 7% to 10% lower. Use the longer side's focal length for both axes if you need square
  pixels.
- Offline: `Omni.generate` with Large-1.1 on the 1024x576 clip and
  `frame_stride=5` returned the same payload as the server builds its response
  from: float16 depth and confidence for 35 views and their cameras, the first
  one `[I | 0]`.
- Startup logs two `Error parsing config ... Should have a model_type key`
  lines: vLLM's generic config probe does not know the repository's
  `config.json`. They are harmless.
- Known limitations: one video per request; at most 128 views per request, so
  longer clips are sampled (`frame_stride`) or must be split, and separate
  requests do not share a scale or a coordinate system; the whole output is
  returned at once, so `return_depth=true` produces large responses.
  `DA3-LARGE` and `DA3-GIANT` were served and compared with the reference but
  are not in the latency, performance and capacity tables above.

## Supported features

| Feature | Status |
| ------- | ------ |
| Online serving, `POST /v1/videos/depth` | Supported; all six repositories were served on this hardware, Small also with `--dtype float32` |
| Offline `Omni.generate` | Supported; run once with Large-1.1 ([offline inference](../../docs/serving/video_depth_api.md#offline-inference)) |
| Precision | FP16 autocast for the encoder by default, FP32 with `--dtype float32`; weights are always FP32 |
| Several videos per request, batching across requests | Not supported: one video per request, all sampled frames in one forward |
| Step caches, CFG and sequence parallelism, LoRA, quantization, CPU offload ([diffusion features](../../docs/user_guide/diffusion_features.md)) | Not applicable: a single forward estimator without a denoising loop; none was tested |
