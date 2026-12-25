# MiniMax H3 Long Video

`vllm_omni.clients.minimax_h3_long_video` builds MiniMax H3 videos longer than
one request from a chain of `/v1/videos` jobs. Each hop continues the previous
one with
[`continue_from`](../serving/videos_api.md#minimax-h3-continuation-across-requests),
asks for the held overlap back with `continue_return_overlap` and is spliced
inside it. Any finished hop can be regenerated in place with `continue_into`.

- `vllm_omni.clients.minimax_h3_long_video` turns a length, a storyboard or a
  reference video into a plan document. It is a pure function of the job and a
  declared `Geometry`. Its own code uses only the standard library, but
  importing it loads the `vllm_omni` package, so it needs an environment with
  vLLM-Omni installed.
- `tools/minimax_h3/long_video.py`, in a vLLM-Omni checkout, is a CLI that
  prints plans, runs them against a server, regenerates single hops and splices
  the film. It runs in the same environment and needs `ffmpeg`/`ffprobe` on
  `PATH`.

## Quick start

Start an H3 server as described in the [MiniMax H3 recipe](gh-file:recipes/MiniMaxAI/MiniMax-H3.md).
T2VA and FL2VA chains need the FL2VA partition; chains with a reference video
need Ref2VA. Clip latents stay in the server's LRU (16 clips by default), so
for long chains and for regenerating hops later, raise it with
`--additional-config '{"latent_cache_clips": 64}'`, or set `latent_cache_dir`
there so that they also survive evictions and restarts, for `latent_cache_ttl`
seconds after their last use (24 hours by default).

Preview the plan; this generates nothing:

```bash
python tools/minimax_h3/long_video.py plan --duration 40 --task t2va \
  --prompt "A lighthouse keeper climbs the stairs at dusk."
```

Generate it, then regenerate hop 1 with a new prompt and splice the film again:

```bash
python tools/minimax_h3/long_video.py run --base-url http://localhost:8091 --out-dir lighthouse \
  --duration 40 --task t2va --size 1344x768 \
  --prompt "A lighthouse keeper climbs the stairs at dusk."
python tools/minimax_h3/long_video.py regen --out-dir lighthouse --hop 1 \
  --prompt "At the top, the keeper lights the lamp and the beam sweeps the sea."
```

A storyboard gives each shot its own prompt; its segment boundaries become cuts:

```bash
cat > storyboard.json <<'EOF'
{"type": "segments", "segments": [
  {"duration": 6, "prompt": "A fishing boat leaves the harbor at dawn."},
  {"duration": 20, "prompt": "On deck, two fishermen haul a net full of silver fish."},
  {"duration": 4, "prompt": "The boat returns under a red evening sky."}
]}
EOF
python tools/minimax_h3/long_video.py run --base-url http://localhost:8091 --out-dir boat \
  --storyboard storyboard.json --task t2va --size 1344x768
```

A reference video that drives the motion (video edit, character replacement)
is sliced per hop, every slice before the first request. A slice larger than
the server's 50 MiB reference video limit stops the run before it starts;
scale such a reference down. The film length defaults to the reference
length, and `--detect-cuts` adds its scene cuts:

```bash
python tools/minimax_h3/long_video.py run --base-url http://localhost:8091 --out-dir replace \
  --reference-video source.mp4 --detect-cuts --task ref2va \
  --image character.png --prompt "Replace the person in Video 1 with the character in Picture 1."
```

`run` writes `manifest.json` (the server geometry, the plan, the request
template and each hop's job id, the clips it continues, re-roll and clip file),
one clip per hop, and `film.mp4`. It records a job id as soon as the server
accepts the request. After a timeout, an interrupt or a lost connection the
job keeps running: `run --resume` waits for it instead of submitting it again,
and so does the same `regen` for the hop it regenerates
(`DELETE /v1/videos/{id}` cancels the job). A recorded job that failed, or that
the server no longer knows (404: deleted, or lost in a restart), is dropped,
and the next run submits it again. `regen` refuses a hop whose previous hop
has no up-to-date clip; `run --resume` makes that one first. `run --resume` makes the hops the manifest is
missing and the hops that continue a clip that has since been replaced. With
`--base-url`, it and `regen` use another server, which must hold the latents
of the clips they continue, for example in a shared `latent_cache_dir`.
`splice` rebuilds `film.mp4` and replaces the old film only once the new one
is complete.

## How hops map onto requests

| Hop | `num_frames` | `extra_params` |
| --- | --- | --- |
| First hop of a shot | its window | none |
| Hop k of a shot | its new frames (window minus overlap) | `continue_from` = hop k-1, `continue_overlap_frames`, `continuation_pin`, `continue_return_overlap: true` |
| Regenerated hop k | unchanged | its own, plus `continue_into` = hop k+1, `continue_overlap_frames` and `continuation_pin` unless hop k is the last of its shot |

Every request is a multipart form with `fps=24`, the hop's seed and prompt, and
`extra_params` as a JSON string with the task. `--size`, `--field KEY=VALUE` and
`--extra-params` are added to every hop; the planner owns the task,
continuation and duration keys, so `--extra-params` cannot set them. Every hop
asks for a lossless clip (`video_codec_options` with `crf` 0), because the
splice encodes the film again; set `video_codec_options` in `--extra-params`
to keep the server's encoding instead.

`--size` goes with every hop, regenerated hops included: a Ref2VA continuation
does not inherit its source's canvas, so every hop must ask for the same one.
T2VA refuses a size without an `aspect_ratio`, so for T2VA and FL2VA `--size`
also sends the supported aspect ratio nearest to it (`16:9` for `1344x768`)
unless `--field` or `--extra-params` sets one; the size still sets the canvas.
Without `--size` the client sends no canvas: FL2VA takes the aspect ratio of
its image, Ref2VA the server's default 16:9 whatever the reference's shape, and
T2VA needs an `aspect_ratio` from `--field` or `--extra-params`.

Ref2VA `--image` references go with every hop. An FL2VA `--image` is the
film's first frame, so only the plan's first hop sends it with `task: fl2va`.
Every later hop, the first hop of a later shot included, is a T2VA request
without it, as later in-request FL2VA windows drop the keyframe. A plan of
several hops therefore takes exactly one FL2VA image, and needs `--size` when
it has a later shot or an `aspect_ratio`: those T2VA hops cannot take the
canvas of the first frame.

A continued hop returns its window when it sends `continue_return_overlap`
(the overlap, then its new frames) and only its new frames otherwise. A
regenerated hop also keeps its trailing overlap, so it returns the same frames
as the clip it replaces.

## Server geometry

`run`, and `plan --base-url`, read the `continuation` block of the
`/v1/videos` route in `GET /v1/omni/capabilities` when the server declares
one. Otherwise they use the built-in MiniMax H3 geometry: 24 FPS; requests on
the `17n+5` frame grid, at least 4 seconds and at most 362 frames;
`continue_from` new frames in 17-frame steps; a 22-frame overlap on the `17n+5`
grid; a 3-frame audio grid (5 audio latents at 40 Hz); chains of at most 300
seconds; every pin mode, returned overlaps and `continue_into`. They stop with
the error when the server cannot be reached or the request fails with a status
other than 404. A key that the block leaves out, sets to `null` or declares
`unknown` takes its built-in value; only `unsupported` or a declared
`pin_modes` list narrows the plan, and an omitted `continue_into` is recorded
as `unknown`. On a server that declares `return_overlap` unsupported the plan
is concatenated (see [Splicing](#splicing)). A chain is refused when the server
declares continuation unsupported or does not list the `--pin-head` mode. `regen`
refuses a hop that has a next hop only when the server declares `continue_into`
`unsupported`. When it is `unknown`, `regen` sends it, and if the server
refuses the request (a 4xx status), the hop fails with the server's message and
a hint to use `--onward`.

## Legal windows

A window is the frames one hop samples, its overlap included. Every hop of a
chain, the last one included, uses a legal window, which is valid both as a
first hop and as a later hop:

- it is on the request grid and at most 362 frames;
- it carries at least 4 seconds of new content in both roles;
- the window minus the overlap is longer than the overlap, so that a
  regenerated hop has new frames between its two overlaps;
- the window minus the overlap is a whole number of `continue_from` steps and
  of 3-frame audio grids.

Every overlap start then sits on the audio grid, any hop can be regenerated
with `continue_into` without moving its neighbours, and the chain can be
extended. The film is trimmed to the requested length. The planner derives the
set from the geometry:

| `overlap_frames` | Legal windows | New frames per later hop |
| --- | --- | --- |
| 22 (default) | 124, 175, 226, 277, 328 | 102, 153, 204, 255, 306 |
| 39 | 141, 192, 243, 294, 345 | 102, 153, 204, 255, 306 |

With a 22-frame overlap the windows are 2.125 seconds apart. A chain may span
at most 300 seconds of the server's timeline. With a 22-frame overlap every
chain ends at 124 + 51n frames, so one chain covers at most 7162 frames (298.4
seconds), and a longer shot is refused. With hard cuts, each shot is its own
chain.

## Parameters

| Option | Default | Meaning |
| --- | --- | --- |
| `--split` | `auto` | `never`: one request, refused if the film does not fit one; `always`: always plan hops; `auto`: one request when the film fits and no reference video needs tracking hops, hops otherwise |
| `--hop-logic` | `auto` | `fixed`: every hop of a chain but the last uses `--hop-frames`; `auto`: shot-aligned when there are cuts, otherwise `fixed`; `custom`: `--hops` lists the windows of one chain, each snapped to the nearest legal window |
| `--hop-frames` | 124 with a reference video, 175 for FL2VA, else 277 | Window of every hop, snapped to a legal window. The last hop of a chain is the shortest legal window that reaches its end. Without a reference video and except for FL2VA, it may be longer than `--hop-frames`, up to the longest legal window, when that saves a hop. |
| `--hops` | none | Comma-separated windows for `--hop-logic custom` |
| `--storyboard`, `--cuts`, `--detect-cuts` | none | Shots: storyboard segments, cut frames, or the reference video's scene cuts (ffmpeg scene score `--cut-threshold`, default 0.3). Storyboard boundaries become cuts. Cuts within 24 frames of the previous cut or the end are dropped with a warning. |
| `--cut-mode` | `hard` | `hard`: every shot is its own chain, for `auto` and `fixed` alike; `custom` hops need `chained` when there are cuts. `chained`: one chain over the film; cuts only time the prompts, with a warning for a cut in a hop's held head. Storyboard boundaries and `--cuts` share the mode. |
| `--overlap-frames` | the server's, 22 for H3 | Overlap on the `17n+5` grid, the same for the whole chain (`continue_overlap_frames`) |
| `--pin-head` | `video` | `continuation_pin` of every later hop: `none`, `video` or `all` |
| `--connect-point` | overlap // 2 (11) | The overlap frame where two hops are spliced, from 5 to overlap - 6. An overlap shorter than 11 frames needs `--no-return-overlap`. |
| `--no-return-overlap` | off | Concatenate trimmed clips at the overlap end instead of splicing inside the overlap |
| `--seed`, `--seed-stride` | 0, 10007 | Hop i of the plan uses `seed + i * seed_stride`; re-roll r adds `1000003 * r` |
| `--opening` | none | Text added to the first hop's prompt only, after `detailed_description:` or `integrated_multimodal_description:` when the prompt has one |
| `--prompt`, `--prompt-file` | none | One prompt for every hop. With a storyboard, each hop takes the segment that covers most of its new frames, and the plan warns about each segment that no hop takes. |
| `--reference-video` | none | Tracking reference, normalized to 24 FPS. Each hop gets the slice from its window start that covers its window, padded (last frame held, silence) rather than truncated at a shot or source end, and at most 15 seconds. |
| `--task` | inferred | `t2va`, `fl2va` or `ref2va`, used for the default `--hop-frames`. Without it the task is inferred as the server does: `ref2va` with a reference video, `fl2va` with `--image`, else `t2va`. |

## Policies

| Policy | Used when | Hops |
| --- | --- | --- |
| `native` | The film or shot fits one request: at most 362 frames, or at most one tracking window with a reference video | One plain request on the frame grid; a shot shorter than 4 seconds is generated at 107 frames and trimmed |
| `tracking` | A reference video drives the motion and the shot is longer than one tracking window, even under 15 seconds | 124-frame windows, each with its reference slice |
| `continuous` | No reference video, longer than one request | 277-frame windows (175 for FL2VA), fewest seams |
| shot | Cuts with `--cut-mode hard` | Each shot is planned on its own with one of the policies above |

FL2VA defaults to 175 frames. The [recipe](gh-file:recipes/MiniMaxAI/MiniMax-H3.md)
reports that in Ascend runs with the Turbo 4-step adapter FL2VA continuation
kept the first-frame look across joins of 141- and 209-frame windows and lost
it at 277, while base weights with the full schedule held at 277; 175 is the
legal window between the two lengths that held.

The 124-frame tracking window and the audio dip that a window's last overlap
audio latent leaves in the film come from the runs in
[RFC #12546](gh-issue:12546), with an adapter that `main` does not serve. The
22-frame overlap and the connect point are defaults, not tuned values.
Re-measure them for other weights and pass `--hop-frames`, `--overlap-frames`
or `--connect-point`.

## Plan document

`plan` prints, and `run` stores in `manifest.json`, one JSON document:

```json
{
  "version": 1,
  "geometry": {"fps": 24, "overlap_frames": 22, "legal_windows": [124, 175, 226, 277, 328]},
  "job": {"split": "auto", "hop_logic": "auto", "cut_mode": "hard", "pin_head": "video",
          "connect_point": 11, "seed": 0, "seed_stride": 10007},
  "film_frames": 600,
  "shots": [{"index": 0, "start": 0, "frames": 600, "policy": "tracking"}],
  "hops": [
    {"index": 0, "shot": 0, "k": 0, "window": 124, "num_frames": 124, "global_start": 0,
     "parent": null, "seed": 0, "prompt": "…", "reference": {"start": 0, "frames": 124},
     "keep": [0, 113]},
    {"index": 1, "shot": 0, "k": 1, "window": 124, "num_frames": 102, "global_start": 102,
     "parent": 0, "seed": 10007, "prompt": "…", "reference": {"start": 102, "frames": 124},
     "keep": [11, 113]}
  ],
  "warnings": []
}
```

- `shots`: film frame `start`, length `frames` and policy of each shot.
- Per hop: `index` in the plan, `shot`, `k` (its index in the shot), `window`,
  `num_frames` (the request's value), `global_start` (film frame of the window
  start), `parent` (the hop it continues, or `null`), `seed`, `prompt`,
  `reference` (`start` and `frames` of its reference slice, or `null`) and
  `keep`, the half-open frame range of the hop's returned clip that goes into
  the film.
- `job.connect_point` is `null` for a concatenated plan.

Python clients can import `vllm_omni.clients.minimax_h3_long_video` and call
`plan()`; others can run `plan` and read its output.

## Regenerating one hop

`regen --hop k` repeats hop k's request with the next re-roll (or `--reroll`)
and optionally a new `--prompt`, adding `continue_into` so that the new clip
ends with exactly the latents hop k+1 continued from. Its returned clip keeps
that tail overlap, and both of its ends are spliced at the same connect point as
before. Hops k-1 and k+1 are not regenerated. With a new `--prompt`, the picture
can jump at the first frame of that tail overlap, where the new frames meet hop
k+1's; `--onward` regenerates the rest of the shot instead. A hop keeps its
window: `--window` with another length is refused, because it would move every
later hop of the shot; plan the film again instead. The server must still hold
the neighbours' latents, in its LRU or in `latent_cache_dir`; a film with more
hops than `latent_cache_clips` has evicted its first hops from the LRU by the
time it ends, and `latent_cache_dir` drops a clip `latent_cache_ttl` after its
last use. When the server refuses a hop because it no longer holds the clip the
hop continues from or into, `regen` and `run --resume` name that clip's hop and
the `regen --hop j --onward` that regenerates hop j's shot from there, or from
the shot's first hop if hop j's own source is gone too; `run --resume` then
makes the hops of later shots. The server refuses `continue_into` together with
`keep_steps`, `latent_refine`, `regenerate` or `audio_mode=lock_source`, so a
run that passes them in `--extra-params` cannot regenerate a hop in place. Its
tail guide also needs uncached denoising and weights that take timeline guides:
the server refuses it with `quality=high`, on a `--cache-backend cache_dit`
server without `quality` (run with `--field quality=lossless`), with another
cache backend, on FastH3 V2 and FastH3 Preview weights, and with an active LoRA
under `--lora-application startup-merge`. Plain `continue_from` hops still run
there, so use `--onward`.

`regen --hop k --onward` regenerates hop k and every later hop of its shot as
ordinary continuations, without `continue_into`. Use it when the server refuses
`continue_into`, or no longer holds hop k+1. Hops of the shot after k that have
no clip yet, as when `run --resume` stopped at a clip the server no longer
holds, are generated as well. While a hop has no up-to-date clip, `regen` does
not splice the film and says which hops `run --resume` has to make, and
`splice` refuses with the same message.
If it fails part-way, the manifest keeps the hops already regenerated; the
later hops of the shot still continue the replaced clips, so `splice` refuses
them and `run --resume`, or `regen --hop k --onward` from the failed hop,
makes them again.

## Splicing

With `continue_return_overlap`, every clip of a shot starts at its window start:

- the first hop contributes frames `[0, window - overlap + connect_point)`;
- each later hop contributes its frames from `connect_point` onward, up to the
  next hop's connect point;
- the last hop runs to the end of the shot.

The audio is cut at the same frames with a 15 ms crossfade. With
`--pin-head video` or `all` the cut lies in the held video frames of the
overlap. A window's last overlap audio latent runs past the overlap's final
frame, and the server samples it again with every `--pin-head` mode, so the
continued clip does not keep the previous hop's copy of that partial latent.
Shots are joined with a 30 ms crossfade, and the film is encoded once.

With `--no-return-overlap`, or when the server declares `return_overlap`
unsupported, a continued clip starts at its first new frame and the clips
are concatenated: the video at the overlap end, the audio on the 40 Hz latent
boundary next to it. The plan warns that the previous hop's last audio latent
then stays in the film. A server that trims the overlap although the plan asked
for it fails the hop with a hint to plan with `--no-return-overlap`.

## Character replacement skill

The [character-replacement skill](gh-file:.agents/skills/vllm-omni-h3-character-replacement/SKILL.md)
derives segment lengths, guide frames and trim or keep ranges by hand for each
source video. It can call `plan` instead of doing that arithmetic. Pass the
24-FPS working copy as `--reference-video` and the source cuts that start a new
scene as `--cuts`: with the default `--cut-mode hard` each such scene is an
independent chain, as the skill's independent segments are. Segments inside one
scene are continued, not cut, so pass them as a `--storyboard` with
`--cut-mode chained`, where they only time the prompts of the 124-frame tracking
hops. Storyboard boundaries and `--cuts` share one cut mode, so one plan cannot
mix the two. The plan gives every hop's `window`, `reference` slice, `parent`
and `keep` range on the frame grid and overlap the server accepts, and covers
the source exactly once. Read the window, not `num_frames`: a `continue_from`
hop's `num_frames` counts only its new frames, while the skill's guide requests
carry whole windows. The skill still chooses the segments and writes the
prompts; its segments of about 5 seconds are close to the 124-frame tracking
window.

## Tests

```bash
pytest tests/clients/test_minimax_h3_long_video.py
```
