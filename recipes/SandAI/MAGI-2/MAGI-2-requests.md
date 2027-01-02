# MAGI-2 request examples

For your first video, [start the server](README.md#choose-a-server-configuration)
and open another terminal on the same machine. When the [health check](MAGI-2-CUDA.md#check-the-server)
returns 200, run the [text example](#text) with curl 7.76 or later.

## Request modes

Choose a request below. If it needs [input files](#prepare-example-files),
run the command from the directory that contains them. Use the saved job ID
to [download the result](#poll-and-download).

| Request | Files you need | Where to find the job ID |
| --- | --- | --- |
| [Text](#text) | None | `t2va.job.json` |
| [First frame](#first-frame) | `first.jpeg` | `i2va_first.job.json` |
| [Image ref](#image-ref) | `first.jpeg` | `ref_image.job.json` |
| [Audio ref](#audio-ref) | `sound.wav` | `ref_audio.job.json` |
| [Video ref](#video-ref) | `clip.mp4` | `ref_video.job.json` |
| [Mixed refs](#mixed-refs) | `style.jpeg`, `clip.mp4`, `sound.wav` | `ref_video_mixed.job.json` |
| [Edit](#edit) (experimental) | `clip.mp4`, [`quadrant.json` and `keep.json`](#local-editing-requirements) | `edit_video.job.json` |

Choose **First frame** if the video must start with your image. Choose
**Image ref** if you only want to borrow its colors or style. Intel GPU D-series and MTT S5000 have
been tested with text only.

## Text

This request saves the job ID in `t2va.job.json`. It takes no input files.

```console
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=Wind moves the branches in a blue forest. Leaves rustle and a bird calls.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -o t2va.job.json
```

### Poll and download

Open the JSON file you just saved. Copy its `id` and use it in place of
`VIDEO_ID` in both commands below.

```console
curl --noproxy localhost -fsS http://localhost:8000/v1/videos/VIDEO_ID
```

If you see `queued` or `in_progress`, try again in a few seconds.
When `status` is `completed`, download the MP4. Keep the server running
until the download finishes.

```console
curl --noproxy localhost -fsS http://localhost:8000/v1/videos/VIDEO_ID/content -o output.mp4
```

### Check the output

Expect 1280×720 video and 44.1 kHz stereo audio. Check the frame count,
frame rate and duration on the video stream.

| Request | Frames | Frame rate | Video duration |
| --- | ---: | ---: | ---: |
| Single-GPU text | 65 | 12.5 fps (`25/2`) | 5.20 s |
| Four-second request | 102 | 25 fps (`25/1`) | 4.08 s |

```console
ffprobe -v error -count_frames \
  -show_entries stream=codec_type,codec_name,width,height,r_frame_rate,nb_read_frames,duration,sample_rate,channels \
  -of json output.mp4
```

### Text variations

For a structured prompt, replace the prompt field with
`-F 'prompt=<caption.json'`. The [D05 caption](../../../tests/e2e/accuracy/magi2/inputs/sample_enhanced_t2v.json)
describes a ten-second clip. Save it as `caption.json` and set `seconds=10`
to match it.

## First frame

Lock an image as the opening frame.

```console
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=The camera moves slowly toward the clearing. Leaves rustle overhead.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'input_references=@first.jpeg' \
  -F 'extra_params={"first_frame":0}' \
  -o i2va_first.job.json
```

## Image ref

Guide style from an image without locking the first frame.

```console
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=A paper diorama borrows the forest colors of ref_1. A breeze moves the paper leaves.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'input_references=@first.jpeg' \
  -F 'extra_params={"first_frame":false,"reference_groups":[{"image":0}]}' \
  -o ref_image.job.json
```

## Audio ref

Use a sound clip to guide the scene and its soundtrack.

```console
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=Dew falls from a leaf in time with the sound in ref_1.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'input_references=@sound.wav' \
  -F 'extra_params={"first_frame":false,"reference_groups":[{"audio":0}]}' \
  -o ref_audio.job.json
```

## Video ref

Follow motion from a video while ignoring its audio.

```console
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=Follow the camera movement of ref_1 through a snowy park. Add soft wind.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'input_references=@clip.mp4' \
  -F 'extra_params={"first_frame":false,"reference_groups":[{"video":0}]}' \
  -o ref_video.job.json
```

## Mixed refs

Combine a still image, motion from a video and a separate audio clip.

```console
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=Use the texture of ref_1, the camera motion of ref_2 and the rhythm of ref_3.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'input_references=@style.jpeg' \
  -F 'input_references=@clip.mp4' \
  -F 'input_references=@sound.wav' \
  -F 'extra_params={"first_frame":false,"reference_groups":[{"image":0},{"video":0},{"audio":0}]}' \
  -o ref_video_mixed.job.json
```

## Edit

Redraw the upper right quadrant and keep the soundtrack. Masked editing is experimental.

```console
curl -sS -X POST http://localhost:8000/v1/videos \
  --noproxy localhost --fail-with-body \
  -F 'prompt=A bright yellow paper kite floats above the forest.' \
  -F 'seconds=4' \
  -F 'size=1280x720' \
  -F 'fps=25' \
  -F 'num_inference_steps=16' \
  -F 'seed=42' \
  -F 'source_video=@clip.mp4;type=video/mp4' \
  -F 'video_noise_mask=@quadrant.json;type=application/json' \
  -F 'audio_noise_mask=@keep.json;type=application/json' \
  -F 'extra_params={"edit_feather_px":16}' \
  -o edit_video.job.json
```

## Files and masks

### Prepare example files

Use local files with the names in the [request table](#request-modes).
For the bundled inputs, see the [MAGI-2 examples](../../../tests/e2e/accuracy/magi2/README.md).
Use `sample_000.jpeg` as `first.jpeg` and `sample_001.jpeg` as `style.jpeg`.
For a mixed request, use a short MP4 as `clip.mp4` and a WAV as `sound.wav`.
For the edit example, use a 1280×720 clip with 102 frames at 25 fps and
a stereo soundtrack.

### File limits

Use one nonempty prompt per job. File limits apply to each item.
The URL column gives the default download limit for the corresponding
URL field. The multipart column applies to repeated `input_references`.

| Input | Count and duration | Upload / file | URL / file | Handling |
| --- | --- | ---: | ---: | --- |
| Prompt | 1 required, up to 16,384 text tokens | Text field | — | Plain text or a structured caption. Visual tokens are separate. |
| First frame | 0 or 1 image | 30 MiB | 256 MiB | JPEG, PNG or WebP. A single image without a group or other media locks the opening by default. |
| Reference images | Up to 50, plus the optional first frame | 30 MiB | 256 MiB | JPEG, PNG or WebP. Set `first_frame` to `false` for one ordinary reference. |
| Reference videos | Up to 10, 2–30 s each, 60 s total | 50 MiB | 256 MiB | MP4 or MOV. Use the picture alone, the original soundtrack or a separate track. |
| Standalone audio | Up to 10 clips, 2–30 s each, 60 s total | 15 MiB | 25 MiB | WAV or MP3. Each independent sound occupies a prompt slot. |
| Video soundtracks | 0 or 1 per video, up to 10 | 15 MiB external | 25 MiB external | An embedded track needs no extra upload. Paired tracks do not count as standalone audio. |

**At most 12 files per mixed upload.** Count the first frame and each
separately uploaded file. One opening image, eight reference images,
two videos with their own soundtracks and one WAV fill all 12 slots.
Use the lower applicable limit. URL limits are configurable. Editing
sources and masks use separate fields.

### Reference order

Count each type of input from 0. For example, the first image is
`{"image":0}` and the first video is `{"video":0}`. The prompt uses
`ref_1`, `ref_2` and so on in the order you list the groups.
A locked first frame stays outside that list.

| Requested role | Field or group entry | Prompt slot |
| --- | --- | --- |
| Lock the opening | `"first_frame":0` | None |
| Second image as a reference | `{"image":1}` | One |
| Video without sound | `{"video":0}` | One |
| Video with its own track | `{"video":0,"audio":"track"}` | One, even if the clip is silent |
| Video with external audio | `{"video":0,"audio":0}` | One shared slot |
| Independent audio | `{"audio":0}` | One additional slot |

### Local editing requirements

Save each JSON value in the named file. A noise value of 1 regenerates
the region and 0 preserves it. The 2×2 video mask applies to every frame.

| File | JSON value | Effect |
| --- | --- | --- |
| `quadrant.json` | `[[0,1],[0,0]]` | Redraw the upper-right quadrant |
| `keep.json` | `0` | Keep the source audio |

See [mask shapes and alignment](../../../docs/serving/videos_api.md#magi-2-local-editing-experimental)
for time masks and cropped edits.

## How long did the request take?

Look for `inference_time_s` in the completed job. It includes the time
to encode and save the MP4. See [measured NVIDIA server times](MAGI-2-CUDA.md#four-second-serving-measurements)
for text, first-frame and mixed-reference inputs.
