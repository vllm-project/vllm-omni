# SAM 3D Body 3D human body estimation — B300

## Summary

- Vendor: Meta
- Model: `facebook/sam-3d-body-dinov3` (SAM 3D Body, DINOv3-H+ backbone)
- Task: A 3D human body (70 keypoints, MHR rig parameters, mesh, camera-frame position) for every person box of a video
- Mode: Online serving (`POST /v1/videos/bodies`) and offline `Omni.generate`
- Hardware: 1x NVIDIA B300
- Maintainer: Community

## When to use this recipe

Serve SAM 3D Body to lift tracked people out of a video in 3D: where each
person stands relative to the camera, how they are posed, and their mesh.
Together with a tracker such as SAM 3 (boxes and masks) and a camera or depth
model (intrinsics and camera poses) this rebuilds the blocking of a shot:
positions and poses of the actors, frame by frame.

## Supported model contract

| Item | Contract |
| ---- | -------- |
| Endpoint | `POST /v1/videos/bodies` ([Video Bodies API](../../docs/serving/video_bodies_api.md)) |
| Input | One uploaded video or still image (up to 512 MiB and 2048 frames, anything PyAV decodes) and `frames`: per frame, the people as `{id, box, mask?}`, in the layout of a `/v1/videos/segmentations` response |
| Options | `intrinsics` (one 3x3 matrix or one per frame; default focal length = image diagonal), `use_masks` (default true), `return_vertices` (default false) |
| Output | Per person and frame: 70 3D keypoints in meters relative to the body root, the root's camera-frame translation, 2D keypoints in input pixels, MHR rotation, pose, shape and scale parameters; optionally float16 meshes (18439 vertices) as NPZ |
| Limits | 4096 person instances per request, 1024 with meshes; only listed frames are processed; boxes are used as given |
| Checkpoints | `jetjodh/sam-3d-body-dinov3` (an ungated copy of `facebook/sam-3d-body-dinov3`) or the official repository, from the Hub or a local directory with `model.ckpt`, `model_config.yaml` and `assets/mhr_model.pt` |
| Licenses | Checkpoints and the network code derived from the reference implementation: SAM License (not open source: a non-transferable grant, redistribution only under the same agreement with a copy of it, trade-control and use restrictions, an indemnity and termination terms). DINOv3 architecture code from Transformers and the MHR rig asset: Apache-2.0. See the [API page](../../docs/serving/video_bodies_api.md#licenses) |
| Not covered | The hand decoder (the reference's full body + hands inference), the ViT-H checkpoint `facebook/sam-3d-body-vith`, the reference's detector, segmentor and field-of-view estimator, keypoint prompts, face expression, rendering |

## References

- Upstream: <https://github.com/facebookresearch/sam-3d-body>, <https://huggingface.co/facebook/sam-3d-body-dinov3>
- Body rig: <https://github.com/facebookresearch/MHR>
- Reference implementation used for parity: `facebookresearch/sam-3d-body@b5c765a0`, `inference_type="body"`

## Hardware

- Accelerator model and per-device memory: NVIDIA B300 SXM6, 275040 MiB reported by the driver
- Number of devices: 1
- Device interconnect: not used
- Qualification scope: single-request online serving; two concurrent requests checked for independence

## Software environment

- OS: Ubuntu 24.04.4 LTS
- Python: 3.12.3
- Driver / runtime: NVIDIA 595.112.07, CUDA 13.0, PyTorch 2.14.0, Transformers 5.22.2
- vLLM version: 0.34.0
- vLLM-Omni version or commit: `7680212cd` plus this change

## Command

```bash
vllm serve jetjodh/sam-3d-body-dinov3 --revision 1f026b2cc9076fd460243dae553cff9b0dcd199d --omni --port 8092
```

`jetjodh/sam-3d-body-dinov3` (revision `1f026b2c`) is an ungated copy of
`facebook/sam-3d-body-dinov3` by an unaffiliated account; keep `--revision`
pinned, because the server loads its rig with `torch.jit.load` and later
revisions have not been checked. At that revision its `model.ckpt`, `model_config.yaml`,
`assets/mhr_model.pt` and `LICENSE` have the same sizes and git blob ids as
the official files at revision `11aaa346`, and the server downloads it
without an access token. The recipe was qualified with this repository, from
the Hub and from a local snapshot of it. The official repository is gated:
accept its terms on Hugging Face, export `HF_TOKEN` and serve
`facebook/sam-3d-body-dinov3` instead; that id was not exercised for lack of an
access token. Other Hub ids are not recognized as SAM 3D Body checkpoints.

The backbone runs in BF16, as the checkpoint stores it and as the reference
runs it; the decoder, the heads and the body rig run in FP32. `--dtype float32`
runs the backbone in FP32 as well and was served with the boxes-only and the
boxes-and-masks request; other `--dtype` values are rejected at startup.

## Verification

```bash
curl -s http://localhost:8092/v1/videos/bodies \
  -F "video=@walk.mp4" \
  -F 'frames=[{"frame_index": 0, "instances": [{"id": 1, "box": [185, 371, 289, 647]}]}]' \
  | jq '.frames[0].bodies[0] | {id, focal_length, camera_translation, hips: [.keypoints_3d[9], .keypoints_3d[10]]}'
```

Expected for a standing adult: `camera_translation[2]` (distance) of a few
meters and hips about 0.9 m above the root (`y` near -0.9; y points down).
On the 480x832 qualification clip, this box gave a distance of 6.04 m and
hips at `y` = -0.91.

Chained after SAM 3 video tracking, with the `frames` of its response in
`tracks.json`:

```bash
jq .frames tracks.json > frames.json
curl -s http://localhost:8092/v1/videos/bodies \
  -F "video=@walk.mp4" -F "frames=@frames.json;type=application/json" \
  | jq '[.frames[] | {frame_index, people: [.bodies[] | {id, z: .camera_translation[2]}]}] | .[:3]'
```

## Notes

All numbers are from one 124-frame 480x832 clip of two people, tracked by
SAM 3 served by vLLM-Omni (prompt `person`): 211 person instances with boxes
and masks, the tracker's `frames` passed on unchanged.

- Speed (BF16 backbone, warm server, median of 5, end to end over HTTP
  including upload, decoding and JSON):

  | Request | Bodies | Time |
  | ------- | ------ | ---- |
  | Boxes only | 211 | 1.9 s |
  | Boxes and masks | 211 | 1.9 to 2.0 s |
  | Boxes, masks, per-frame intrinsics, `return_vertices=true` (27.7 MB response) | 211 | 2.6 to 2.7 s |
  | One still image, two people | 2 | 0.12 s |

- Startup and first request: the server warms the network up with batches of
  1 and 64 crops before it accepts requests, which took from a few seconds
  to half a minute of a startup of one and a half to two and a half minutes.
  The first request after startup took 2.6 to 3.5 s, because a forward with
  a batch size not seen before is slower the first time. `--enforce-eager`
  skips the warm-up.
- Batching: person crops of all frames and people are batched, 64 per forward.
  One forward takes 70 to 90 ms for 1 crop and about 105 ms for 8, 245 ms
  for 32, 445 ms for 64 (7 ms per body) and 840 ms for 128 (6.6 ms per body).
  Requests are handled one after another.
- Against the reference implementation (same GPU, same 211 crops with masks,
  BF16, warm, median of 5):

  | | Batching | Network per body | End to end per body | Peak allocated |
  | --- | --- | --- | --- | --- |
  | Reference | people of one frame (1 or 2) | 72 to 73 ms | 126 to 130 ms | 3.5 GiB |
  | This port | 1 | 70 to 90 ms | — | 2.6 GiB |
  | This port | people of one frame (1 or 2) | 44 to 47 ms | — | 2.6 GiB |
  | This port | 64 (production) | about 7 ms | 7.4 to 8.0 ms | 6.0 GiB |

  End to end is from decoded frames to results as arrays: the reference's
  `process_one_image` per frame, this port's whole-clip call. The ranges
  cover two runs of both sides, one of them with the reference and the port
  measured back to back under the same node load.
- Memory usage: 2.5 GiB of weights and rig. A 64-crop forward peaks at 6.0 GiB
  allocated (9.5 GiB for 128); the server process held 10 GiB of GPU memory
  after startup and after the requests above.
- Accuracy: against the reference's `inference_type="body"` given the same
  boxes, masks and intrinsics, over all 211 bodies, the server's responses
  are within 0.02 mm in 3D keypoints and in camera translation and within
  0.01 px in 2D keypoints with boxes only, and within 0.05 mm and 0.02 px
  with masks. Repeating a request moves 3D keypoints by up to about
  0.002 mm and camera translation by up to about 0.01 mm.
- Batch invariance: a crop reconstructed alone and inside a batch of 8, 64 or
  128 crops differs by less than 0.01 mm in 3D keypoints. With masks, 64-crop
  batches differ from single crops by 0.02 mm (8 and 128 by less than
  0.01 mm): cuDNN picks another algorithm for one convolution of the mask
  encoder at that batch size. Two concurrent requests returned the same
  bodies as the same requests in sequence, to less than 0.01 mm.
- This agreement needs PyTorch's default attention kernels. vLLM disables the
  cuDNN attention kernel process-wide; the pipeline enables it for its own
  forward, as the reference runs with it. With vLLM's setting, the BF16
  backbone rounds differently and the outputs drift from the reference by
  0.25 mm on average and up to 11 mm in 3D keypoints (up to 17 mm in camera
  translation).
- Precision: the reference's BF16 backbone is itself an approximation. With
  `--dtype float32` the outputs move by 0.4 mm on average in 3D keypoints,
  with outliers up to 33 mm (22 mm in camera translation); a 64-crop forward
  then takes 2.4 s instead of 0.45 s and peaks at 9.7 GiB allocated.
- Meshes are returned in float16: at most 0.5 mm and on average 0.08 mm from
  the reference's vertices, which is the rounding to float16.
- Boxes: the crop follows the request's box. 39 of the 211 tracker boxes
  were stretched by stray mask pixels, 11 of them to more than twice the area
  of the person's own box. Replacing them by the box of the mask's largest
  connected component, which a client can do, moved the body by 13 mm in the
  median and 60 mm at most (25 mm and 94 mm without masks); see the API page.
- Known limitations: one video per request; no tracking or temporal smoothing
  (distance jitters from frame to frame and should be smoothed by the client);
  distance depends on the focal length supplied and on a learned prior for
  body height; people cut off by the frame are completed by guesswork.

## Supported features

| Feature | Status |
| ------- | ------ |
| [Video Bodies API](../../docs/serving/video_bodies_api.md) | Supported: boxes, masks, intrinsics and meshes, for a video or a still image |
| Offline `Omni.generate` | Supported: the video as a file path, a `[T, H, W, 3]` uint8 array or a list of frames ([API page](../../docs/serving/video_bodies_api.md#offline-inference)) |
| Batching | Within a request, 64 person crops per forward; requests are not batched together |
| Checkpoint source | The Hub id `jetjodh/sam-3d-body-dinov3` at revision `1f026b2c`: served, downloaded by the server without a token, also with `--revision` pinned. A local directory with `model.ckpt`, `model_config.yaml` and `assets/mhr_model.pt`: served. The Hub id `facebook/sam-3d-body-dinov3`: implemented, not exercised (gated, no access token). No other Hub id is recognized |
| Precision | `--dtype bfloat16` (default): served and measured. `--dtype float32`: served with the boxes-only and the boxes-and-masks request, and measured in-process |
| `torch.compile` | Not used; `--enforce-eager` only skips the startup warm-up |
| [Cache-DiT](../../docs/design/feature/cache_dit.md), [TeaCache](../../docs/design/feature/teacache.md), step execution | Not applicable (single forward, no denoising loop) |
| [LoRA](../../docs/design/feature/lora.md) | Not supported |
| [Quantization](../../docs/design/feature/quantization.md), CPU offload, multi-GPU parallelism | Not qualified |
| Hand decoder (`inference_type="full"`), ViT-H checkpoint | Not supported |
