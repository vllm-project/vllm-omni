# MiniMax-H3 Fun ControlNet Union workflow

The [WF-06 workflow](../example_workflows/vLLM-Omni%20MiniMax-H3%20Fun%20ControlNet%20Union.json)
uses one remote generation chain for **Canny, Depth, HED, MLSD, Pose, and Inpaint**.
The default path extracts Canny edges from a video. The included SDPose subgraph
extracts whole-body pose from the source video. Prepared control videos provide
the Depth, HED and MLSD inputs without requiring community nodes in the template.

```mermaid
flowchart LR
    Source[Aligned source video] --> Canny[Canny]
    Source --> Pose[SDPose subgraph]
    Canny --> Video[Create Video at 24 FPS]
    Pose --> PoseVideo[Create Video at 24 FPS]
    Video --> Control[MiniMax-H3 Control]
    PoseVideo -. select pose .-> Control
    Prepared[Prepared Depth / HED / MLSD video] -. select mode .-> Control
    Mask[Source and static or dynamic mask] -. inpaint or masked control .-> Control
    Control --> Generate[Generate Video: remote H3 + Union]
    Generate --> Save[Save Video: generated video and audio]
```

## Requirements

- ComfyUI with `Canny`, `LoadVideo`, `GetVideoComponents`, `CreateVideo`, and the
  SDPose/RT-DETR nodes. The initial implementation uses ComfyUI commit
  `02d39c8cd7828566f48ccf783c1c75b8336044f5` and frontend `1.52.7`.
- This extension, including `MiniMax-H3 Control` and the `Generate Video.control`
  input from CTRL-02.
- A reachable vLLM-Omni service with CTRL-01, MiniMax-H3 **FL2VA** base components,
  and the original
  [Union checkpoint](https://huggingface.co/alibaba-pai/MiniMax-H3-Fun-Controlnet-Union).
  Follow the [server recipe](../../../recipes/MiniMaxAI/MiniMax-H3.md#fun-controlnet-union-ctrl-01).
- FFmpeg with the `libx264` encoder for preparing video timing and dimensions.
- For Pose extraction, install the two weights below on the **ComfyUI host**.
  Canny and prepared-video modes do not load them.

| ComfyUI model directory | File |
| --- | --- |
| `models/checkpoints/` | [sdpose_wholebody_fp16.safetensors](https://huggingface.co/Comfy-Org/SDPose/resolve/main/checkpoints/sdpose_wholebody_fp16.safetensors) |
| `models/diffusion_models/` | [rt_detr_v4-x-hgnet_fp16.safetensors](https://huggingface.co/Comfy-Org/SDPose/resolve/main/diffusion_models/rt_detr_v4-x-hgnet_fp16.safetensors) |

H3 generation runs on the server. Preprocessing runs on the ComfyUI host;
SDPose benefits from a GPU. The template defaults to Base40 with video/audio
flow shifts 12/3. The single-GPU Turbo regression below uses a separate, explicit
LoRA and sampling configuration.

On a shared server, select a result directory writable by the account running
vLLM-Omni before starting the service:

```bash
export VLLM_OMNI_SERVER_STORAGE__PATH="$HOME/.cache/vllm-omni/storage"
mkdir -p "$VLLM_OMNI_SERVER_STORAGE__PATH"
```

The default `/tmp/storage` may belong to another account. If it is unwritable,
inference can finish but saving the generated video fails with HTTP 500.

## Prepare the default source

The starter uses the public dancer video from the
[official ComfyUI template](https://github.com/Comfy-Org/workflow_templates/blob/aaac56dd5cc5497533d92cbe50edc35ea660e587/templates/video_minimax_h3_fun_controlnet_union.json).
It is a starter for Canny and Pose; CTRL-01's forest/bridge examples use different
source material and prompts.

Run on the ComfyUI host, replacing the directory:

```bash
export COMFYUI_ROOT=/path/to/ComfyUI
curl --fail --location \
  https://raw.githubusercontent.com/Comfy-Org/workflow_templates/aaac56dd5cc5497533d92cbe50edc35ea660e587/input/dancer_field_pose.mp4 \
  --output "$COMFYUI_ROOT/input/wf06-dancer-original.mp4"

ffmpeg -y -i "$COMFYUI_ROOT/input/wf06-dancer-original.mp4" \
  -vf "fps=24,scale=1344:768:force_original_aspect_ratio=increase,crop=1344:768,tpad=stop_mode=clone:stop_duration=6" \
  -frames:v 124 -an -c:v libx264 -crf 18 -pix_fmt yuv420p \
  "$COMFYUI_ROOT/input/wf06-source.mp4"
```

This resamples by time, crops to the target canvas and takes 124 frames. A short
clip holds its last frame. For another segment, select its start time before
preprocessing. Use the same segment and crop for source, hint and dynamic mask.
Changing only the `Create Video` FPS would change the playback speed of a frame
batch; it does not resample it.

## Run Canny

1. Import the workflow JSON, or select **Templates → ComfyUI-vLLM-Omni →
   vLLM-Omni MiniMax-H3 Fun ControlNet Union**.
2. Select `wf06-source.mp4` in **Aligned source**. If files were added while
   ComfyUI was open, use **Edit → Refresh Node Definitions** before importing
   the workflow so its file selectors see the new inputs.
3. Set **Generate Video.url** to the server's `/v1` URL and **model** to its
   served name. The default is `http://127.0.0.1:8092/v1` with
   `MiniMaxAI/MiniMax-H3`. The URL must be reachable from the ComfyUI backend.
4. Keep **Control.control_type=canny**, **strength=1**, and queue the workflow.
5. Inspect the generated clip in **Save Video** and its output directory.

| Setting | Default |
| --- | --- |
| Width × height / derived H3 aspect ratio | 1344 × 768 / `16:9` |
| FPS / duration / requested frames | 24 / 5.167 seconds / 124 (`17 × 7 + 5`) |
| Inference steps / guidance | 40 / 1 |
| Video / audio flow shift | 12 / 3 |
| Seed / control after generate | 43 / fixed |
| Canny thresholds | 0.1 / 0.2 |

The input video's audio is left unconnected. **Save Video** receives the video
and generated audio returned by H3. Input hints are encoded by CTRL-02 as
H.264 at CRF 0 with YUV420 chroma subsampling; fine colored details may
change during the RGB round trip. Static masks use thresholded PNG.

Generate Video uses **duration** in seconds. Set it to **5.167** at 24 FPS
for a 124-frame request. H3 Params supplies the video/audio flow shifts and
`audio_mode=native`; the client derives `16:9` from the generation width and
height. Keep the optional FastH3 input disconnected for this ordinary H3 +
Union deployment.

## Switch modes

Keep the shared **Control → Generate Video → Save Video** chain. Replace the
`control_video` connection and select the matching enum on **Control**. Update
the prompt to describe the desired scene.

| Mode | Connection to shared Control | Additional action |
| --- | --- | --- |
| `canny` | **Canny frames → control VIDEO** → `control_video` | Default path |
| `pose` | **Pose frames → control VIDEO** → `control_video` | Install both Pose weights; the source video feeds the included extractor |
| `depth` | **Prepared hint** → `control_video` | Select a depth video |
| `hed` | **Prepared hint** → `control_video` | Select a soft-edge video |
| `mlsd` | **Prepared hint** → `control_video` | Select a line-segment video |
| `inpaint` | **Aligned source** → `source_video`; **Static mask** → `mask` | Disconnect `control_video`; for a moving mask, use **Dynamic mask** → `mask_video` instead |

The alternative branches have no output/save nodes of their own and remain
idle until connected. The Pose subgraph exposes its weight selectors and
detector settings. It retains both MODEL and VAE inputs to the keypoint
extractor, followed by skeleton drawing and `Create Video` at 24 FPS.

Structural modes can also use `source_video` plus one mask. A connected source
requires a mask. Inpaint requires a mask and can optionally also accept a
prepared control video. Use one mask input at a time. Keep `frame` and
`references` disconnected when Control is connected.
Keep timeline guides disconnected in this workflow. With nonzero control strength,
the client rejects image/video timeline guides before media encoding or upload.
Audio-only guides and visual guides at zero control strength are accepted by
the backend but are outside this workflow's real-UI validated combinations. Keep the H3
parameter node's `audio_mode` set to `native` to generate the soundtrack.

## Prepared Depth, HED and MLSD examples

The [Union model card](https://huggingface.co/alibaba-pai/MiniMax-H3-Fun-Controlnet-Union)
provides real control videos and corresponding author outputs. Its `asset/`
files are **control hints**. Its `results/` files are generated outputs.
The following pinned examples can be used without installing a preprocessor:

| Mode | Control file | Example scene to describe in the prompt |
| --- | --- | --- |
| Depth | `depth_astronaut.mp4` | An astronaut exploring a landscape; preserve foreground/background layout |
| HED | `hed_trex_bmx.mp4` | A dinosaur riding a BMX bike; follow the moving silhouettes |
| MLSD | `mlsd_village.mp4` | A village street; preserve the directions and layout of building lines |

Choose one file, then prepare it for **Prepared hint**:

```bash
export WF06_HINT=depth_astronaut.mp4
curl --fail --location \
  "https://huggingface.co/alibaba-pai/MiniMax-H3-Fun-Controlnet-Union/resolve/6419c27ece80f330826ae4439fa9c5910c475ccf/asset/$WF06_HINT" \
  --output "$COMFYUI_ROOT/input/wf06-hint-original.mp4"
ffmpeg -y -i "$COMFYUI_ROOT/input/wf06-hint-original.mp4" \
  -vf "fps=24,scale=1344:768:force_original_aspect_ratio=increase,crop=1344:768,tpad=stop_mode=clone:stop_duration=6" \
  -frames:v 124 -an -c:v libx264 -crf 0 -pix_fmt yuv420p \
  "$COMFYUI_ROOT/input/wf06-control.mp4"
```

These resized/cropped hints provide reproducible workflow inputs. Comparing
against an author's output additionally requires matching their original
canvas, prompt and sampling configuration.

For your own footage, align the source first, then extract a hint with
[Depth Anything 3](https://docs.comfy.org/tutorials/utility/depth-anything-3) or
the HED/MLSD preprocessors in
[comfyui_controlnet_aux](https://github.com/Fannovel16/comfyui_controlnet_aux).
Export the hint as a 24 FPS video with the same canvas and frame count, and
load it through **Prepared hint**. Record the preprocessor version and weights
with your example. Community nodes are optional and are not embedded here.

## Inpaint masks

Create a black/white PNG matching the source canvas. In **Static mask**, use the
**red** channel so white means regenerate and black means source conditioning.
The alpha channel of `LoadImageMask` has different semantics.

A simple starter mask selects a rectangle on the right side of the frame:

```bash
ffmpeg -y -f lavfi -i "color=black:s=1344x768" \
  -vf "drawbox=x=950:y=450:w=240:h=180:color=white:t=fill" \
  -frames:v 1 -update 1 "$COMFYUI_ROOT/input/wf06-mask.png"
```

Connect source and mask, set `inpaint`, and describe an object to add in that
region, such as a wooden bench. Select the region to suit your actual source.
For a moving region, load an aligned 24 FPS black/white video through
**Dynamic mask** and disconnect the static mask. A static mask is broadcast to
all frames. Assess background preservation visually; source conditioning does
not guarantee pixel-identical copying.

## Validation

CTRL-01 and CTRL-02 are merged. The branch was synchronized with main
`228db6fd6` on December 3. Dynamic-mask Inpaint and plain H3 with Union omitted
at startup passed ComfyUI engineering smoke tests on `ed0c85fe0` on December 2,
including save/reopen, frame timing and audio preservation. The bridge edit
remained unsuccessful and generated audio was quiet. These and the GPU results
below retain their tested revisions; CUDA L2 on the updated head remains pending.

From a checkout with matching vLLM/vLLM-Omni test dependencies, run the L1 checks:

```bash
pytest -q tests/e2e/features/comfyui/test_minimax_h3_control_workflow.py -m "core_model and cpu"
pytest -q tests/e2e/features/comfyui/test_minimax_h3_control.py -m "core_model and cpu"
```

The workflow tests cover the default Canny route, H3 settings, portable input
paths, Pose MODEL/VAE and detection connections, and idle alternative inputs.
The existing client tests cover input validation and multipart encoding.

Also import, execute, save and re-import the actual graph in ComfyUI. Run all
six modes, including static and dynamic Inpaint masks, and inspect control
adherence, frame count, dimensions, timing and audio. Use the actual ComfyUI
API export for subgraphs. An editor workflow JSON is not an API prompt.

For audio checks, save the same job's original `/videos/{id}/content` response
before the client converts it and deletes the job, then compare it with the
ComfyUI output. An existing response-recording/debugging tool is sufficient;
record its steps and associate both files with the job ID. Check decodability
and listen to both tracks. Backend silence and audio lost during client
conversion require separate diagnosis.

Current H3 requests count denoiser evaluations: `num_inference_steps=40`
runs 40 forwards using 41 sigma boundaries. The historical measurements below
used the previous step-count convention; preserve their recorded request values
when comparing old results.

### Recorded runtime results (2026-09-13 to 2026-09-14)

The WF-06 implementation at `60a2361e2` completed 12 real ComfyUI runs, covering
all six modes, static/dynamic Inpaint masks, combined control/source/mask,
an ordinary no-Control baseline, and default-template export/reimport/replay.
The 115 combined workflow/client/API/control-model regression tests and six
real ComfyUI encoding tests passed on this code.

The runtime used original Union BF16 weights, TP2 and TORCH_SDPA, with the
Base defaults above. A request for 40 steps executed 39 denoiser forwards.
Every server response and saved output fully decoded to 124 frames at 24 FPS,
1344x768, with 32 kHz stereo audio and equal decoded audio sample counts within
each job's before/after pair.

| Mode | Observed output and remaining validation |
| --- | --- |
| Canny | Forest and default dancer layouts followed the input; generated audio was very weak |
| Depth | Astronaut/landing-pod layout was recognizable; audio signal present |
| HED | Dinosaur/BMX outlines followed the hint; audio signal present |
| MLSD | Village generated; adherence to sparse lines needs further review; audio very weak |
| Pose | All 124 frames passed through SDPose; sampled poses corresponded to the source; full motion/hand review pending |
| Inpaint | Static, dynamic and wider masks completed, but the requested bridge was absent; audio very weak at strength 1 |

The forest Canny server response had audio RMS `1.88e-5`, compared with
`5.27e-3` for the same prompt/seed without Control. Lowering static Inpaint
strength from 1 to 0.5 increased the audio signal but introduced black areas
and visual artifacts. It did not resolve the requested edit. These signal
measurements precede ComfyUI conversion; subjective audio quality and
synchronization still need listening review.

This workflow remains under development. Track the downstream observations
in [CTRL-01 #7479](https://github.com/vllm-project/vllm-omni/pull/7479#discussion_r4000369021)
and the client dependency in [CTRL-02 #7492](https://github.com/vllm-project/vllm-omni/pull/7492).
The current graph uses the duration input, `audio_mode=native`, and the final
`Generate Video.control` port. It retains main's audio rewind fix and the real
audio regression tests included in CTRL-02. The results above retain their
original revision and sampling convention.

### Canny regression (2026-11-08)

Revision `9c1344e39`, including CTRL-02 `7d7966e7`, completed real ComfyUI Canny
generation and save/close/reopen checks. The run used H3 FL2VA, original Union v1,
and LightX2V Turbo 4-step v1.0 768p BF16 LoRA: 4 forwards, seed 43, video/audio
shifts 6/3, CFG/control/LoRA scales 1, and 124 frames at 1344x768/24 FPS. It used
one GPU, CUDNN_ATTN, eager execution, VAE tiling and no offload or exact AdaLN
cache. Backend versions were vLLM 0.33.0 and Torch 2.14.0; ComfyUI 0.35.0,
frontend 1.52.7 and PyAV 18.0.0 were used for the client.

All 124 uploaded Canny frames matched independent extraction. Output frame
count, timestamps and generated audio were preserved, and saved node values
and links survived reopening. The first attempt failed when saving to an
unwritable default storage directory. After configuring a writable directory,
the same request succeeded: API inference 48.7 seconds, sampling about
27.5 seconds and sampled GPU peak 134.0 GiB. The successful UI retry took
57.4 seconds with cached Canny; the initial uncached pre-POST preparation took
406.6 seconds. These are single-case regression timings.

The dancer still deviates from the source pose around one second and the
server audio remains very quiet (RMS about `6.03e-5`). Motion/face/audio quality
acceptance remained open at that point. The matched author-native comparisons
are recorded below.

### Integration regressions (2026-11-16)

Tested revision `857dcf4ff` integrates main `86df89849` and CTRL-02 `6bcb998b`.
Canny and ordinary H3 each completed one real UI Run, including save/close/reopen
before and after generation. All 124 frames, timestamps and generated stereo
audio survived saving. These results use the H3 FL2VA/Turbo configuration and
software versions listed above; the ordinary H3 service loads no Union checkpoint
and its actual `task=t2va` request contains no control/source/mask/reference media.

| Case | UI execution | API inference | Sampled GPU peak |
| --- | --- | --- | --- |
| Canny, uncached preprocessing | 290.62 s | 54.52 s | 134.05 GiB |
| Ordinary H3, no ControlNet | 38.20 s | 33.99 s | 124.79 GiB |

Both runs used the same physical GPU. Timings exclude model startup; Canny
includes 231.93 seconds of CPU preprocessing/input preparation before the POST.
The ordinary case has no input media and uses a revised prompt, so these timings
do not establish a controlled speedup. All 124 decoded Canny server-output frames
match the November 8 result. Both server outputs remain quiet: approximately
-84.39 dBFS RMS for Canny and -61.25 dBFS for ordinary H3.

### Six-mode completion and Base40 comparison (2026-11-17)

The same runtime revision `857dcf4ff` now has real UI engineering coverage for
all six modes, plus ordinary H3 without ControlNet. Snow Inpaint used source
video and a static mask without Canny; Depth/HED/MLSD loaded prepared hints.
Pose used complete GPU extraction, model unload and the same ComfyUI process's
cached hint before H3 generation. The following cases passed save/close/reopen,
124-frame/timestamp checks and audio-track/sample-count preservation.

| Additional case | Recipe | UI execution | API inference |
| --- | --- | --- | --- |
| Depth | Turbo4 | 54.28 s | 49.58 s |
| Pose, generation phase | Turbo4 | 54.58 s | 49.60 s |
| HED | Turbo4 | 55.26 s | 47.67 s |
| MLSD | Turbo4 | 52.69 s | 47.14 s |
| Snow Inpaint | Turbo4 | 54.02 s | 49.04 s |
| Canny, prepared hint | Base40 | 295.28 s | 285.71 s |

Pose extraction took another 54.34 seconds; model unload, H3 startup and UI
operations are excluded from its generation time. All cases used the same
physical GPU and software configuration above. These are single-run regression
measurements, with preprocessing and startup boundaries recorded separately.

Matched author-native Canny runs used the same input, prompt, seed and GPU.
With Turbo4, both implementations missed the side bend around 0.75-1 second.
With Base40 (40 forwards, shifts 12/3, no Turbo LoRA), both followed that motion
more closely and looked similar in nine aligned frames. The contributor found
the Base40 sample visibly better. Steps, shift and LoRA changed together, so
this comparison does not isolate one cause. The template's default Base40
recipe now has current-runtime UI evidence; historical results keep their own
revisions. See the [comparison video and recorded configurations](https://github.com/vllm-project/vllm-omni/pull/7507).

Weak generated audio, Pose skeleton gaps, MLSD text artifacts and Inpaint
coverage/editing limitations remain. Full motion, face and listening acceptance
are separate from engineering coverage. Dynamic-mask and combined-control
Inpaint results still retain their historical revisions. Native CPU offload,
attention and encoding differ from Omni, so the paired timings are not a formal
performance benchmark.

## References

- [WF-06 in issue #7380](https://github.com/vllm-project/vllm-omni/issues/7380)
- [Official H3 ControlNet tutorial](https://docs.comfy.org/tutorials/video/minimax/minimax-h3-fun-controlnet)
- [Official SDPose subgraph source](https://github.com/Comfy-Org/workflow_templates/blob/aaac56dd5cc5497533d92cbe50edc35ea660e587/templates/video_minimax_h3_fun_controlnet_union.json)
- [CTRL-01 server recipe](../../../recipes/MiniMaxAI/MiniMax-H3.md#fun-controlnet-union-ctrl-01)
