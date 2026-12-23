# Video Bodies API

`POST /v1/videos/bodies` reconstructs a 3D human body for every person box of a
video: 70 3D keypoints, their 2D projection, the body's position in the camera
frame, the parameters of Meta's MHR body rig and, on request, the posed mesh.
The people are named by the caller, per frame, as boxes (optionally with
masks); the endpoint does not detect them. It is a vLLM-Omni extension (OpenAI
has no such endpoint) and is available only when the served model declares
support for it; other models answer 400.

Supported models: [SAM 3D Body](../models/supported_models.md)
(`facebook/sam-3d-body-dinov3`). See the
[SAM 3D Body recipe](gh-file:recipes/facebook/SAM-3D-Body-B300.md).

!!! warning "Licenses"
    SAM 3D Body is not Apache-2.0. Its checkpoints and the network code that
    vLLM-Omni derives from Meta's reference implementation are under the
    [SAM License](https://github.com/facebookresearch/sam-3d-body/blob/main/LICENSE),
    which is not an open-source license: its grant is non-transferable,
    redistribution is allowed only under the same agreement, and it adds
    trade-control and use restrictions, an indemnity and termination terms.
    See [Licenses](#licenses) before you deploy it.

## Quick Start

```bash
vllm serve jetjodh/sam-3d-body-dinov3 --revision 1f026b2cc9076fd460243dae553cff9b0dcd199d --omni --port 8092
```

`jetjodh/sam-3d-body-dinov3` is an ungated copy of the official
`facebook/sam-3d-body-dinov3`, published by an unaffiliated account: at
revision `1f026b2c` its `model.ckpt`, `model_config.yaml`,
`assets/mhr_model.pt` and `LICENSE` have the same sizes and git blob ids as
those of the official repository at revision `11aaa346`, and it downloads
without an access token. Keep `--revision` pinned to that revision: the server
loads the repository's rig with `torch.jit.load`, and later revisions of the
copy have not been checked. The files remain under the SAM License (see
[Licenses](#licenses)). The official repository is gated: to use it instead,
accept its terms on the model page, export `HF_TOKEN` and serve
`facebook/sam-3d-body-dinov3`; that id was not exercised for lack of an access
token. A local directory holding the three files also works,
`vllm serve /path/to/snapshot --omni`. Other Hub ids are not recognized as SAM
3D Body checkpoints.

The checkpoint's body rig, `assets/mhr_model.pt`, is a TorchScript archive
that the server loads with `torch.jit.load`. Serve checkpoints only from
sources you trust.

Reconstruct one person on the first frame of a clip:

```bash
curl -s http://localhost:8092/v1/videos/bodies \
  -F "video=@walk.mp4" \
  -F 'frames=[{"frame_index": 0, "instances": [{"id": 1, "box": [185, 371, 289, 647]}]}]' \
  | jq '.frames[0].bodies[0] | {id, camera_translation, nose: .keypoints_3d[0]}'
```

Track people with [SAM 3](video_segmentation_api.md) and reconstruct all of
them on every frame. The `frames` array of the segmentation response is passed
on unchanged:

```python
import json

import requests

with open("walk.mp4", "rb") as f:
    tracks = requests.post(
        "http://localhost:8091/v1/videos/segmentations",  # a server running facebook/sam3
        files={"video": f},
        data={"prompt": "person"},
    ).json()

with open("walk.mp4", "rb") as f:
    bodies = requests.post(
        "http://localhost:8092/v1/videos/bodies",
        files={
            "video": f,
            "frames": ("frames.json", json.dumps(tracks["frames"]), "application/json"),
        },
    ).json()

for frame in bodies["frames"]:
    for body in frame["bodies"]:
        print(frame["frame_index"], body["id"], body["camera_translation"])
```

## Request

Multipart form fields:

| Field | Type | Default | Description |
| ----- | ---- | ------- | ----------- |
| `video` | file | — | Input video upload (required, at most 512 MiB). A still image is a one-frame video. The endpoint does not fetch remote URLs. |
| `frames` | JSON | — | The people to reconstruct (required), see below. Inline form fields are limited to 1 MiB; send larger JSON as a file part (`-F "frames=@frames.json"`, at most 32 MiB). |
| `intrinsics` | JSON | image diagonal | Camera intrinsics in pixels of the uploaded video, inline or as a file part; see [Camera intrinsics](#camera-intrinsics). |
| `use_masks` | bool | `true` | Give the instances' masks to the network. With `false`, masks are ignored. |
| `return_vertices` | bool | `false` | Also return the meshes as a base64 NPZ archive. |
| `model` | string | served model | Must match the served model when given. |

`frames` lists the frames to process and the people on each of them:

```json
[
  {
    "frame_index": 0,
    "instances": [
      {"id": 1, "box": [185.0, 371.0, 289.0, 647.0], "mask": {"size": [832, 480], "counts": [154413, 6, 5, 4, 814, 20, "..."]}}
    ]
  }
]
```

- `frame_index` counts decoded frames from 0. Only listed frames are
  processed; frames may be listed with no instances and come back empty.
- `id` names the person in the response: a 32-bit integer, distinct within a
  frame. Each instance is reconstructed on its own, so ids carry no state
  across frames.
- `box` is `[x0, y0, x1, y1]` in pixels of the uploaded video, with
  `x0 <= x1` and `y0 <= y1`. See [Boxes](#boxes).
- `mask` is optional: COCO uncompressed RLE (column-major run lengths that
  start with a background run) at the video's resolution, the format of the
  [Video Segmentation API](video_segmentation_api.md). Other keys, such as
  `score`, are ignored.

A video may have at most 2048 frames, and a request at most 4096 person
instances over all frames (1024 with `return_vertices=true`). Larger requests
answer 400: split the video or the frame list. The limits are checked before
any frame is reconstructed, also for containers that do not report their frame
count.

### Boxes

Boxes are used as given: the crop the network sees is centered on the box,
1.25 times its larger side (after the box is brought to a 3:4 aspect ratio),
exactly as in the reference implementation. Coordinates are read as corners,
so the box of a mask that spans pixels `x0` to `x1` inclusively, as SAM 3
reports it, is taken to be `x1 - x0` wide. A box of a one-pixel mask has no
extent; the crop side is never smaller than 16 pixels.

The result depends on the box. A box much larger than the person, or one
that covers two people, degrades it. Trackers derive the box from the whole
mask, so stray mask pixels away from the person stretch the box, and passing
the mask does not correct the crop. On a test clip tracked by SAM 3, 39 of
211 boxes were stretched this way, 11 of them to more than twice the area of
the person's own box; the bodies reconstructed from them lay up to 6 cm (9 cm
without masks) from those reconstructed from the box of the mask's largest
connected component. If your tracker stretches boxes further than that,
compute the box from the mask's largest connected component before sending
it.

### Masks

With `use_masks=true`, an instance's mask is warped like its crop and given to
the network as a prompt, as the reference implementation does. It tells the
person apart from others inside the same box. It does not change the crop.

### Camera intrinsics

`intrinsics` is a pinhole matrix `[[fx, 0, cx], [0, fy, cy], [0, 0, 1]]` in
pixels of the uploaded video, given as

- one matrix for all frames,
- a list with one matrix per video frame, indexed by frame index, or
- an object that maps frame indices to matrices, `{"0": [[...]], "4": [[...]]}`.

Every listed frame needs exactly one matrix. Focal lengths must lie between 1
and 10^7 pixels and the principal point within 10^7 pixels. The network takes
the focal length from `fx` and expects `fy` to be equal to it.

Without `intrinsics`, the reference implementation's default is used: a focal
length equal to the image diagonal in pixels, and the principal point at the
image center. The estimated distance scales with the focal length
(on a test clip, bodies reconstructed with an estimated focal length of 629 px
instead of the default 960 px came out 0.93 to 0.99 times that ratio nearer,
with root-relative body keypoints 32 mm apart on average). For bodies at their true distance, pass the intrinsics of the
camera: from calibration, or from a model that estimates them, such as a
camera or depth model that reports intrinsics. If such a model worked on a
resized frame, scale `fx` and `cx` by the width ratio and `fy` and `cy` by the
height ratio first.

## Response

```json
{
  "created": 1796155377,
  "model": "jetjodh/sam-3d-body-dinov3",
  "width": 480,
  "height": 832,
  "num_frames": 124,
  "fps": 24.0,
  "keypoint_names": ["nose", "left-eye", "..."],
  "skeleton": [[13, 11], [11, 9], "..."],
  "convention": "Lengths in meters, camera axes x right, y down, z forward (OpenCV). ...",
  "frames": [
    {
      "frame_index": 0,
      "bodies": [
        {
          "id": 1,
          "box": [185.0, 371.0, 289.0, 647.0],
          "focal_length": 960.5332,
          "camera_translation": [-0.0063, 1.4226, 6.0457],
          "keypoints_3d": [[-0.0559, -1.5269, -0.252], "..."],
          "keypoints_2d": [[229.68, 398.72], "..."],
          "global_rotation": [0.0364, -0.1, 0.021],
          "body_pose": [-0.026, -0.0213, "..."],
          "hand_pose": [-0.0358, 0.2527, "..."],
          "shape": [-0.6413, 1.0219, "..."],
          "scale": [-0.0021, -0.0037, "..."]
        }
      ]
    }
  ],
  "vertices": null
}
```

- `width`, `height`, `num_frames` and `fps` describe the uploaded video (a
  still image is one frame; its `fps` is the decoder's default).
- `frames` has one entry per listed frame, in frame order, with one body per
  instance.
- `box` is the request's box as the network read it (in float32).
- `keypoint_names` names the 70 keypoints in output order: 21 body and foot
  keypoints (COCO-style, from `nose` to `right-heel`), 21 for each hand ending
  in the wrist, and 7 more on the arms and the neck. `skeleton` lists pairs of
  keypoint indices to connect when drawing.
- Numbers are float32 values printed with the fewest digits that round-trip
  (the example above is shortened).
- A body is either complete and finite or the request fails: if the network
  yields a non-finite value for an instance, the request answers 400 and
  names the frame and the id.

### Coordinates

All lengths are in meters. Axes are the camera's, in the OpenCV convention:
x to the right, y down, z forward.

- `keypoints_3d` (and the mesh vertices) are relative to the body's root, the
  origin of the rig: a point near the floor between the feet when standing, so
  the hips are at about `y = -0.9`.
- `camera_translation` is the position of that root in the camera frame.
  `keypoints_3d + camera_translation` are camera coordinates.
- `keypoints_2d` are pixels of the uploaded video:
  `[u, v, 1] = K @ (p / p.z)` for `p = keypoints_3d + camera_translation`,
  that is `u = fx * p.x / p.z + cx` and `v = fy * p.y / p.z + cy`.
- `focal_length` is the `fx` the body was reconstructed with.

To place bodies in a world frame, apply the camera-to-world pose of each
frame's camera (from a camera or SLAM model) to
`keypoints_3d + camera_translation`.

### Rig parameters

The parameter vectors are those of the reference implementation and of Meta's
[MHR](https://github.com/facebookresearch/MHR) body rig. Angles are in radians.

| Field | Size | Meaning |
| ----- | ---- | ------- |
| `global_rotation` | 3 | Root orientation, Euler angles in ZYX order |
| `body_pose` | 133 | Body joint parameters: Euler angles and a few translations. The 54 hand entries (indices 62 to 115) and the jaw (the last 3) are zero |
| `hand_pose` | 108 | Left then right hand, 54 coefficients each, in the rig's continuous hand pose space |
| `shape` | 45 | Identity blend shape coefficients |
| `scale` | 28 | Skeleton scale coefficients |

Face expression is not estimated.

### Meshes

With `return_vertices=true`, `vertices` is a base64 NPZ archive:

| Entry | Shape and type | Content |
| ----- | -------------- | ------- |
| `vertices` | `[num_bodies, 18439, 3]` float16 | Mesh vertices relative to each body's root, like `keypoints_3d` |
| `faces` | `[36874, 3]` int32 | Triangles, shared by all bodies |
| `frame_index`, `id` | `[num_bodies]` int32 | The frame and instance each mesh belongs to, in response order |

```python
import base64
import io

import numpy as np

meshes = np.load(io.BytesIO(base64.b64decode(bodies["vertices"])))
first = meshes["vertices"][0].astype(np.float32)  # add the body's camera_translation for camera coordinates
```

Float16 moves a vertex coordinate by at most 0.5 mm. A mesh adds about 124 kB
to the response; a body without its mesh takes about 7.6 kB.

## Latency and limits of one server

Measured on one NVIDIA B300 with the BF16 backbone, on a 124-frame 480x832 clip
with two tracked people (211 bodies), over HTTP on the same host, including
upload, decoding and JSON:

| Request | Bodies | Response | Time |
| ------- | ------ | -------- | ---- |
| Boxes only | 211 | 1.6 MB | 1.9 s |
| Boxes and masks | 211 | 1.6 MB | 1.9 to 2.0 s |
| Boxes, masks, intrinsics and `return_vertices=true` | 211 | 27.7 MB | 2.6 to 2.7 s |
| One still image, two people | 2 | 17 kB | 0.12 s |

Times are medians of five requests. They differed by a few hundredths of a
second between runs; with another job on the same GPU the request with
meshes took 3.0 s.

- **Batching.** Person crops are batched across frames and people, 64 per
  forward: about 7 ms per body in full batches. A forward of a single crop
  takes 70 to 90 ms.
- **One request at a time.** The model handles requests one after another;
  a request that arrives while another is running waits for it. Of two
  requests of 1.9 to 2.0 s sent together, one finished after about 2 s and
  the other after 3.7 to 3.9 s.
- **Startup.** Before it accepts requests, the server runs the network on
  batches of 1 and 64 crops, because the first forwards are slow: TorchScript
  optimizes the body rig on its first calls and cuDNN selects its kernels.
  This warm-up took from a few seconds to half a minute, of a startup of one
  and a half to two and a half minutes. The first request after startup was
  still slower than later ones (2.6 to 3.5 s instead of 1.9 s): a forward
  with a batch size that was not seen before, here the last one of 19 crops,
  is slower the first time. With
  `--enforce-eager` the warm-up is skipped and the first requests pay for it
  instead.
- **GPU memory.** Weights and rig take 2.5 GiB. A 64-crop forward peaks at
  6.0 GiB allocated; the server process held 10 GiB of GPU memory after
  startup and after the requests above.
- **Large requests delay others.** The request's JSON is decoded and the
  response rendered in worker threads, but both hold the interpreter lock.
  Other requests to the same server were delayed by about 0.1 s while 4096
  instances with masks (7 MiB of JSON) were decoded, by about half a second
  for a `frames` part at the size limit, and by 0.5 to 0.8 s while the
  response for 4096 bodies was rendered.

## What to expect

- **One person per box, one frame at a time.** Nothing is tracked or smoothed
  across frames. Pose and image position are stable from frame to frame; the
  distance along the viewing ray is the weakest output. On a test clip, the
  hip midpoint of two fully visible people walking 2.4 to 6.2 m from the
  camera deviated from the midpoint of its positions on the neighbouring
  frames by 7 and 20 mm in the median and by up to 30 and 102 mm; while they
  left the frame it jumped by up to 1.2 m. Smooth
  `camera_translation` over time before using it for a trajectory.
- **Height is a prior.** Without a reference in the scene, a single image
  fixes neither a person's size nor distance. The model predicts plausible
  adult proportions and derives the distance from them and the focal length.
  A child or a very tall person is placed too far or too near.
- **Truncated bodies.** People cut off by the frame or by an occluder are
  completed from the visible part. Their pose is a guess for the unseen limbs
  and their distance is less reliable than for fully visible people.
- **Boxes matter.** See [Boxes](#boxes).

## Not supported

- The reference's full inference with the hand decoder (`inference_type="full"`),
  which refines hands and wrists from separate hand crops. This endpoint runs
  the body-only inference; hands come from the body decoder and are coarser.
- The ViT-H checkpoint, `facebook/sam-3d-body-vith`.
- The reference's optional person detector, segmentor and field-of-view
  estimator: supply boxes, masks and intrinsics from other models.
- Keypoint prompts, face expression, and rendering or other visualization.

## Licenses

| Component | License |
| --------- | ------- |
| Checkpoints `facebook/sam-3d-body-dinov3` and its copy `jetjodh/sam-3d-body-dinov3` (all weights, including the DINOv3 backbone's; the copy ships the same `LICENSE`) | [SAM License](https://huggingface.co/facebook/sam-3d-body-dinov3/blob/main/LICENSE) |
| Network code derived from [facebookresearch/sam-3d-body](https://github.com/facebookresearch/sam-3d-body) (`vllm_omni/diffusion/models/sam3d_body/sam_licensed/`: decoder, heads, prompt and camera encoders, pose conversions, crop preprocessing, keypoint names) | SAM License; a copy is in that directory |
| DINOv3 backbone architecture | Hugging Face Transformers' implementation, Apache-2.0 |
| MHR body rig: the `assets/mhr_model.pt` file in the checkpoint repository | Apache-2.0 (byte-identical to `assets/mhr_model.pt` in the `assets.zip` of [MHR](https://github.com/facebookresearch/MHR) release v1.2.2) |
| Pipeline, API and everything else in vLLM-Omni | Apache-2.0 |

The SAM License is not an open-source license. Among its terms, by section of
the LICENSE file:

- **1.a**: the license granted is "non-exclusive, worldwide, non-transferable
  and royalty-free" and "limited".
- **1.b.i**: if you distribute the SAM Materials or derivative works of them,
  or make them available to a third party, "you may only do so under the terms
  of this Agreement and you shall provide a copy of this Agreement with any
  such SAM Materials".
- **1.b.ii**: "If you submit for publication the results of research you
  perform on, using, or otherwise in connection with SAM Materials, you must
  acknowledge the use of SAM Materials in your publication."
- **1.b.iii**: your use "must comply with applicable laws and regulations,
  including Trade Control Laws and applicable privacy and data protection
  laws".
- **1.b.iv**: your use "will not involve or encourage others to reverse
  engineer, decompile or discover the underlying components of the SAM
  Materials".
- **1.b.v**: "You are not the target of Trade Controls and your use of SAM
  Materials must comply with Trade Controls. You agree not to use, or permit
  others to use, SAM Materials for any activities subject to the International
  Traffic in Arms Regulations (ITAR) or end uses prohibited by Trade Controls,
  including those related to military or warfare purposes, nuclear industries
  or applications, espionage, or the development or use of guns or illegal
  weapons."
- **5.b**: if you institute "litigation or other proceedings against Meta or
  any entity" alleging that the SAM Materials, outputs or results infringe
  rights "owned or licensable by you", then "any licenses granted to you under
  this Agreement shall terminate as of the date such litigation or claim is
  filed or instituted"; and "You will indemnify and hold harmless Meta from and
  against any claim by any third party arising out of or related to your use or
  distribution of the SAM Materials."
- **6**: "Meta may terminate this Agreement if you are in breach of any term or
  condition of this Agreement. Upon termination of this Agreement, you shall
  delete and cease use of the SAM Materials."
- **8**: "Meta may modify this Agreement from time to time"; "All such changes
  will be effective immediately. Your continued use of the SAM Materials after
  any modification to this Agreement constitutes your agreement to such
  modification."

This list is not complete and is not legal advice. Read the license before
using, modifying or redistributing the checkpoints or the derived code.

## Offline Inference

The same pipeline runs through `Omni.generate` with the video in
`multi_modal_data["video"]` (a file path, a `[T, H, W, 3]` uint8 RGB array or a
list of uint8 RGB arrays or PIL images) and the request in
`OmniDiffusionSamplingParams.extra_args`: `frames` (required, the structure
above), `intrinsics`, `use_masks` and `return_vertices`. The result's
`multimodal_output["video_bodies"]` holds `width`, `height`, `num_frames`,
`fps`, the listed frame indices in `frames`, and one row per body in the float32
arrays `box`, `focal_length`, `camera_translation`, `keypoints_3d`,
`keypoints_2d`, `global_rotation`, `body_pose`, `hand_pose`, `shape` and
`scale`, with the body's `frame_index` and `id` in int32 arrays. With
`return_vertices`, it also holds float16 `vertices` and int32 `faces`. `fps`
is `None` when the video is given as frames.

```python
from vllm_omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

omni = Omni(model="jetjodh/sam-3d-body-dinov3", revision="1f026b2cc9076fd460243dae553cff9b0dcd199d")
frames = [{"frame_index": 0, "instances": [{"id": 1, "box": [185, 371, 289, 647]}]}]
output = omni.generate(
    {"prompt": "", "multi_modal_data": {"video": "walk.mp4"}},
    OmniDiffusionSamplingParams(extra_args={"frames": frames}),
)[0]
bodies = output.multimodal_output["video_bodies"]
print(bodies["camera_translation"])
omni.close()
```

This call was run with a file path, with a `[T, H, W, 3]` array and with a
list of arrays; PIL frames are covered by unit tests only.
