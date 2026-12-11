# Video Depth API

`POST /v1/videos/depth` estimates depth maps for the frames of a video. It
returns the depth as a rendered H.264 video and, on request, as raw per-pixel
values; multi-view models also return a camera for every depth map. It is a
vLLM-Omni extension (OpenAI has no depth endpoint) and is available only when
the served model declares video depth support; other models answer 400.

Supported models (see [Supported Models](../models/supported_models.md)):

| Model family | Hub repositories | Returns |
| ------------ | ---------------- | ------- |
| Video Depth Anything | `depth-anything/Video-Depth-Anything-{Small,Base,Large}` (relative), `depth-anything/Metric-Video-Depth-Anything-{Small,Base,Large}` (metric) | Temporally consistent depth for every frame, for videos of any length. [Recipe](gh-file:recipes/depth-anything/Video-Depth-Anything-H200.md) |
| Depth Anything 3 | `depth-anything/DA3-{SMALL,BASE,LARGE,LARGE-1.1,GIANT,GIANT-1.1}` | Depth, confidence and camera intrinsics/extrinsics for up to 128 frames sampled from the video, estimated jointly. [Recipe](gh-file:recipes/depth-anything/Depth-Anything-3-B300.md) |

## Quick Start

```bash
vllm serve depth-anything/Video-Depth-Anything-Small --omni --port 8091
```

Get a grayscale depth video (bright is the largest value: near for relative
Video Depth Anything models, far for metric ones and for Depth Anything 3):

```bash
curl -s http://localhost:8091/v1/videos/depth -F "video=@walk.mp4" \
  | jq -r .video | base64 -d > walk_depth.mp4
```

Get a colored video and the raw depth:

```python
import base64
import io

import numpy as np
import requests

with open("walk.mp4", "rb") as f:
    response = requests.post(
        "http://localhost:8091/v1/videos/depth",
        files={"video": f},
        data={"colormap": "inferno", "return_depth": "true"},
    )
result = response.json()
with open("walk_depth.mp4", "wb") as f:
    f.write(base64.b64decode(result["video"]))
depth = np.load(io.BytesIO(base64.b64decode(result["depth"])))["depth"]  # [T, H, W] float16
```

With Depth Anything 3, the same request also returns cameras:

```bash
vllm serve depth-anything/DA3-LARGE-1.1 --omni --port 8091
```

```python
arrays = np.load(io.BytesIO(base64.b64decode(result["depth"])))
depth, conf = arrays["depth"], arrays["conf"]
intrinsics = np.array(result["cameras"]["intrinsics"])
extrinsics = np.array(result["cameras"]["extrinsics"])
frame_indices = result["frame_indices"]
```

`depth` and `conf` are `[T, H, W]` float16 arrays, `intrinsics` is `[T, 3, 3]`,
`extrinsics` is `[T, 3, 4]` (world-to-camera), and `frame_indices` names the
input frame of every returned map.

## Request

Multipart form fields:

| Field | Type | Default | Description |
| ----- | ---- | ------- | ----------- |
| `video` | file | — | Input video upload (required, at most 512 MiB). The endpoint does not fetch remote URLs. |
| `input_size` | int | model | Network input size, a multiple of 14 from 14 to 1022. Video Depth Anything: the shorter side, default `518`. Depth Anything 3: the longer side, default `504`. Larger values keep finer detail and cost more memory and time. |
| `max_res` | int | `1280` | Bounds the longer side of the returned maps: a larger input comes back downscaled. Video Depth Anything downscales such frames before the network; Depth Anything 3 always feeds the network from the original frames. `-1` keeps the input resolution. |
| `frame_stride` | int | model | Depth Anything 3 only: estimate frames `0, s, 2s, ...` of the input. Default: the smallest stride that keeps the clip within the view limit. Video Depth Anything processes every frame and answers 400 when this is set. |
| `colormap` | string | `grayscale` | Rendering of the depth video: `grayscale` or `inferno`. |
| `return_depth` | bool | `false` | Also return the raw maps as a base64 NPZ archive. |
| `model` | string | served model | Must match the served model when given. |

A video may have at most 2048 frames (about 68 s at 30 fps). Requests beyond a
model's limits answer 400.

- Video Depth Anything processes every frame in decode order. The output may
  hold at most 2048 × 1280 × 1280 depth pixels (frames × height × width, after
  `max_res`): every video within the frame limit fits at the default `max_res`;
  with `max_res=-1`, a 1080p video stops at about 1600 frames and a 4K one at
  about 400. Lower `max_res` or split the video into clips.
- Depth Anything 3 processes at most 128 views (sampled frames) per request at
  `input_size` up to 504; above that the limit shrinks with the square of
  `input_size` (31 views at 1022), because memory and time follow the number of
  image patches. Without `frame_stride` the stride is chosen so the whole clip
  fits: 1 up to 128 frames, 2 up to 256, 16 for 2048. An explicit
  `frame_stride` that leaves more views than the limit answers 400: raise it or
  split the video. The output may hold at most 128 × 3840 × 2160 depth pixels,
  so any clip up to 4K fits at `max_res=-1`.

## Response

```json
{
  "created": 1796159081,
  "model": "depth-anything/DA3-LARGE-1.1",
  "width": 1024,
  "height": 576,
  "num_frames": 87,
  "fps": 24.72,
  "frame_indices": [0, 2, 4, "..."],
  "metric": false,
  "inverse": false,
  "depth_min": 0.47,
  "depth_max": 1.5,
  "video": "<base64 MP4>",
  "depth": null,
  "cameras": {
    "convention": "opencv_world_to_camera",
    "intrinsics": [[[924.9, 0.0, 512.0], [0.0, 915.1, 288.0], [0.0, 0.0, 1.0]], "..."],
    "extrinsics": [[[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0]], "..."]
  }
}
```

- `width`, `height` are the size of the returned maps: the input size, or its
  downscaled size when the longer side exceeds `max_res`. The network runs at
  `input_size`; its output is resized bilinearly to this size.
- `num_frames` is the number of returned maps and `frame_indices` the input
  frame of each. `fps` is the rate of the returned maps: the input rate divided
  by the frame stride (`null` when the container reports no rate).
- `metric` and `inverse` tell how to read the values:

  | Model | `metric` | `inverse` | Values |
  | ----- | -------- | --------- | ------ |
  | Video Depth Anything (relative) | `false` | `true` | Affine-invariant inverse depth (disparity): larger is nearer. The scale is consistent across the video but has no unit. |
  | Metric Video Depth Anything | `true` | `false` | Depth in meters: larger is farther. |
  | Depth Anything 3 | `false` | `false` | Depth along the optical axis (z-depth), growing with distance, in an arbitrary unit shared by all maps of the request and by the camera translations. |

- `video` is an H.264 MP4 of the returned maps at `fps` (24 fps when the
  container reports none). Values are normalized once over the whole video,
  from `depth_min` to `depth_max`, so brightness is comparable across frames.
  Videos with an odd width or height gain one black row or column.
- With `return_depth=true`, `depth` is a base64 NPZ archive whose `depth` entry
  is a `[num_frames, height, width]` float16 array. Depth Anything 3 adds a
  `conf` entry of the same shape and type: the model's confidence in each depth
  value, from 1 (lowest) upward. Confidence is upsampled and returned only for
  such requests.
- `cameras` is `null` for models that do not estimate cameras.

## Cameras

Depth Anything 3 returns one pinhole camera per depth map.

- `intrinsics[i]` is the 3×3 matrix `[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]` in
  pixels of the returned maps. The model predicts the two fields of view; the
  principal point is always the center, `cx = width / 2`, `cy = height / 2`.
- `extrinsics[i]` is the 3×4 world-to-camera matrix `[R | t]` in OpenCV axes
  (x right, y down, z forward): a world point `X` has camera coordinates
  `R X + t`.
- The world frame is the camera of the first returned frame, so
  `extrinsics[0]` is `[I | 0]`. The model itself places the world at a reference
  view it selects; the endpoint re-anchors the poses with a rigid transform and
  does not rescale them.
- The camera center in world coordinates is `C = -Rᵀ t`, and `Rᵀ` rotates camera
  axes into the world.
- Pixel `(u, v)` (column, row, counted from 0, with its center at `u + 0.5`,
  `v + 0.5`) with depth `d` back-projects to the camera point
  `d · ((u + 0.5 - cx) / fx, (v + 0.5 - cy) / fy, 1)` and to the world point
  `Rᵀ (that point - t)`.

```python
T, H, W = depth.shape
v, u = np.mgrid[:H, :W] + 0.5
points = []
for d, K, E in zip(depth.astype(np.float32), intrinsics, extrinsics):
    camera = np.stack([(u - K[0, 2]) / K[0, 0] * d, (v - K[1, 2]) / K[1, 1] * d, d], axis=-1)
    points.append((camera - E[:, 3]) @ E[:, :3])
points = np.stack(points)
```

`(camera - E[:, 3]) @ E[:, :3]` is the row-vector form of `Rᵀ (X - t)`, and
`points` is `[T, H, W, 3]` in the first frame's camera coordinates.

Depth, confidence and cameras are estimated in one joint pass over all sampled
frames, so they share one coordinate system and one scale. That scale is
arbitrary and changes from request to request: to combine two requests, include
a common frame and align them on it. Frames between two sampled frames are not
estimated. Their camera can be interpolated from the neighbors (interpolate the
rotation spherically and the camera center `C` linearly, not `t`); their depth
cannot be interpolated where the scene moves, so use a smaller `frame_stride`
on a shorter clip instead.

!!! note
    The two focal lengths come from two independently predicted fields of view
    and may disagree. On a 16:9 clip they agreed within 2% for every model
    size. On a 480x832 portrait clip `fy / fx` was 1.13 to 1.16 for Small,
    Base, Large and Giant (0.98 for Large-1.1), while the reference
    implementation's ray-based pose head, which this endpoint does not run,
    gave 1.01 to 1.04: the focal length along the longer image side agreed
    with it within 3%, the one along the shorter side was 7% to 10% lower. If
    you need square pixels, use the longer side's focal length for both axes.

## How videos are processed

**Video Depth Anything** sees 32 frames at a time. Consecutive windows advance
by 22 frames, and each later window also re-reads keyframes of the previous one.
For relative models, each window is aligned to the previous one with a
least-squares scale and shift over the shared keyframes; for every model, the 8
overlapping frames are cross-faded. Windows are stitched as they finish: every
frame outside the 8 still to be cross-faded is final and kept as float16 at
once. GPU memory therefore does not grow with the video length, and host memory
grows only with the float16 output (about twice its size at the peak, while the
frames are gathered into one array).

**Depth Anything 3** runs all sampled frames through the network together: in
part of its layers every image patch of every view attends to all others. Each
frame is resized as the reference implementation does (`upper_bound_resize`:
longer side to `input_size`, then each side to the nearest multiple of 14) from
the original frame, whatever `max_res` is. GPU memory grows linearly and time
quadratically with the number of views, which is why the request is capped (see
the [recipe](gh-file:recipes/depth-anything/Depth-Anything-3-B300.md) for
measurements). The result depends on which frames are sent together: the same
frame estimated within another set of views gets a different depth and pose.
The model anchors its estimate to one view that it picks itself; the pick
changes with the set of frames and even with rounding (FP32 or FP16, or which
attention kernel PyTorch uses), and another pick moved depth by 0.3% to 5% in
the recipe's measurements.

Not supported for Depth Anything 3: the metric, monocular and nested
checkpoints (`DA3METRIC-LARGE`, `DA3MONO-LARGE`, `DA3NESTED-GIANT-LARGE`),
which use other heads; pose-conditioned input (known cameras); the ray-based
pose head (`use_ray_pose`); the Gaussian-splat head of the giant model; and the
reference implementation's export formats (GLB, PLY, COLMAP, ...).

## Offline Inference

The same pipelines run through `Omni.generate` with the video in
`multi_modal_data["video"]` (a file path, a `[T, H, W, 3]` uint8 RGB array or a
list of uint8 RGB arrays or PIL images) and the options in
`OmniDiffusionSamplingParams.extra_args`: `input_size` and `max_res` and, for
Depth Anything 3, `frame_stride` and `return_confidence`. The result's
`multimodal_output["video_depth"]` holds `depth` (a `[T, H, W]` float16 array),
`fps`, `width`, `height`, `num_frames`, `frame_indices`, `metric` and `inverse`;
Depth Anything 3 adds `cameras` (`convention`, and `intrinsics` and `extrinsics`
as float64 arrays) and `conf` (float16, like `depth`). `return_confidence`
defaults to `true`; the endpoint sets it from `return_depth`, so a request that
does not ask for raw maps skips the confidence volume.

```python
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

omni = Omni(model="depth-anything/DA3-LARGE-1.1")
prompt = {"prompt": "", "multi_modal_data": {"video": "walk.mp4"}}
outputs = list(omni.generate(prompt, OmniDiffusionSamplingParams(extra_args={"frame_stride": 5})))
payload = outputs[0].multimodal_output["video_depth"]
depth, conf, cameras = payload["depth"], payload["conf"], payload["cameras"]
```
