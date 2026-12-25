# Vidu S3 Mini on NVIDIA A800 (SM80)

This recipe runs `avatar-mini` and `editing-mini` through the realtime streaming
server on one **NVIDIA A800 80GB PCIe (SM 8.0)**. It uses the released INT8 Mini
weights, keeps every stage resident on the single card, and measures the arms an
Ampere deployment actually has to choose between.

Ampere is the oldest architecture the Vidu S3 INT8 kernels target and the largest
installed base that is not covered by an existing recipe.

Two settings look architecture-sensitive on this card and are not. Both are worth
stating, because in each case the intuitive guess is the opposite.

The diffusion attention backend resolves to **SDPA** for the backbone and the
refiner, but not because of SM 8.0. `ViduS3Pipeline` declares
`default_attention_backends=((None, "TORCH_SDPA"),)`, and
`DiffusionModelMetadata.default_attention_backend()` looks the capability's major
up in that mapping and otherwise falls back to the `None` entry. The mapping has
only the `None` key, so every CUDA capability resolves to SDPA through the same
`via model default` path in `selector.py`, not through a capability check.

`stage_residency: auto` is not architecture- or load-sensitive either. It
compares the card's **total** memory against a 64 GiB threshold, so an 80 GB card
resolves to `resident` whether or not other work is running on it.

## Environment

| Component | Tested version |
| --- | --- |
| vLLM-Omni | `81a90978274310440f0f84f0c23127c73a1b3ea2` at runtime (see the revision map below) |
| NVIDIA driver | `580.196.07` |
| GPU | NVIDIA A800 80GB PCIe, SM 8.0, 108 SMs |
| Python | 3.12.16 |
| vLLM | `0.35.0`, CUDA 13.2 wheel |
| PyTorch | `2.14.0+cu132` |
| cuDNN | `9.25.1` at runtime, preloaded (see below) |
| Triton | `3.8.0` |
| FFprobe | `4.4.2-0ubuntu0.22.04.1` |

Start in a clean vLLM-Omni checkout on Linux x86-64 with Python 3.12, a
CUDA 13.2-compatible driver, and `ffmpeg` and `ffprobe` on `PATH`. Select the
Omni revision used for the measurements before installing the CUDA wheel. The
measured checkout was this `main` commit plus this recipe's documentation.

```bash
OMNI_COMMIT=81a90978274310440f0f84f0c23127c73a1b3ea2
git fetch --no-tags https://github.com/vllm-project/vllm-omni.git "$OMNI_COMMIT"
git switch --detach "$OMNI_COMMIT"
export CHECKOUT="$PWD"
export PYTHONPATH="$CHECKOUT"
uv venv --python 3.12 --seed .venv
source .venv/bin/activate
uv pip install --index https://download.pytorch.org/whl/cu132 \
  --index-strategy unsafe-first-match \
  'vllm==0.35.0' 'torch==2.14.0+cu132' -e .
CUDNN_DIR="$CHECKOUT/.venv/omni-cudnn-runtime"
uv pip install --target "$CUDNN_DIR" --require-hashes \
  -r requirements/cudnn-runtime.txt
export LD_PRELOAD="$CUDNN_DIR/nvidia/cudnn/lib/libcudnn.so.9${LD_PRELOAD:+:$LD_PRELOAD}"
export LD_LIBRARY_PATH="$CUDNN_DIR/nvidia/cudnn/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

Confirm the versions the measurements actually depend on before going further.
`python -c 'import vllm; print(vllm.__version__)'` should print `0.35.0`.
`python -c 'import torch; print(torch.backends.cudnn.version())'` should print
`92501`, and it prints `92400` if `LD_PRELOAD` is not set: the wheel `torch`
pulls in is `nvidia-cudnn-cu13==9.24.0.43`, while `requirements/cudnn-runtime.txt`
pins `9.25.1.1`, and the preloaded runtime is what the server ran with. Reading
that version without the preload silently reports the wrong cuDNN. The measured
environment's package metadata records no direct-URL source for the vLLM wheel,
so any CUDA 13.2-compatible `0.35.0` build is equivalent here rather than one
specific commit.

### Which revision each arm ran at

The harness only touches the checkout for the code-A/B arms. Every other arm runs
at whatever the checkout already was, and each window opened at the tip the window
before it had restored to. The measurement window ran through `bench_v2.sh`; the
two earlier windows ran through `bench.sh`, which is identical in this respect.
Neither `run_final.sh`, `run_arms.sh`, `run_all.sh` nor any `run_int8*` script
contains a git operation of its own.

`bench_v2.sh` applies `sm80-int8-tile.patch` for `sm80-tile` and reverts it in
place, and it runs `git fetch origin main && git checkout FETCH_HEAD` only *after*
an arm that moved the tree, logging `restored <sha>`. That line records the restore
target, not the revision the arm ran at; reading it the other way round puts every
arm one revision late. The three windows did not overlap — `run_all` completed at
04:01:56 UTC, `run_arms` at 04:21:01, `run_final` ran 04:24:49 to 04:44:42 — so
the entry revision of each is the exit revision of the one before it.

| Arm | Revision |
| --- | --- |
| `base` (opening leg), `no-cond-cache`, `no-resident`, `refiner-graph`, `no-stream-mp4` | `81a90978274310440f0f84f0c23127c73a1b3ea2` |
| `sm80-tile` | `81a9097` plus `sm80-int8-tile.patch` |
| `pre-int8-kernels` | `937701818`, the `d1386b2338^` checkout before #11949 |
| `base` (closing control leg) | `9697ddd0becf76133f51977f70068af5df3ef25b` |

`no-stream-mp4` additionally carries an in-place encoder swap that the harness
applies and restores without git.

Across `vllm_omni/diffusion/models/vidu_s3/`,
`vllm_omni/deploy/vidu_s3_mini_realtime.yaml` and
`tests/diffusion/models/vidu_s3/`, the diff between every pair of `6d88ba7`,
`81a9097`, `9697ddd0b` and the branch point is empty, and `kernels/gemm.py` and
`pipeline_vidu_s3.py` hash to the same blob at all four, so nothing this recipe
measures about the Vidu S3 model depends on which one is checked out.

That does not hold for the end-to-end path. `81a9097..9697ddd0b` changes
`vllm_omni/experimental/ar_diffusion/kv_cache/manager.py`,
`kv_cache/segmented.py` and `streaming_video_client.py`, so the closing `base`
control leg is not a same-revision repeat of the opening one. See
[Reading the wall-clock column](#reading-the-wall-clock-column).

A source checkout reports `vllm_omni.__version__` as `0.1.dev1+g<sha>` because
setuptools_scm has no tag to read, so startup logs
`vLLM and vLLM-Omni appear to have mismatched major/minor versions`. On a source
install that warning is expected and does not affect the run.

The `<sha>` in that banner is baked in when the editable install runs and does
not follow the tree afterwards. Every retained server log here banners
`0.1.dev1+g6d88ba7ee` because the venv was installed at `6d88ba7`, while the
arms ran at `81a9097`. Read the banner as the install revision and never as the
runtime one.

## Prepare weights and sample inputs

Set `VIDU_S3_ROOT` to a local [GensPI/Vidu-S3](https://huggingface.co/GensPI/Vidu-S3)
snapshot. Review the [Vidu S3 Community Model License](../../vllm_omni/diffusion/models/vidu_s3/LICENSE.model.txt)
and obtain access to T5Gemma. Follow the [local snapshot layout](./Vidu-S3-RTX-5090.md#prepare-the-checkpoint).
For Mini, download the quantized backbone and task-specific refiner for each
task, along with `model_index.json`, `lightvae/`, and `audio_vae/` for Avatar.

| Files | Repository and tested revision |
| --- | --- |
| Mini weights and shared components | `GensPI/Vidu-S3@0031aea0f533417800f9f4e32f7bddf25110ae9f` |
| `local/text_encoder/` | `google/t5gemma-9b-9b-prefixlm-it` |
| `local/video_vae/Wan2.2_VAE.pth` | `Wan-AI/Wan2.2-TI2V-5B` |
| `local/wav2vec/` | `facebook/wav2vec2-base-960h` |

Two download failures are silent, and both cost more time than the rest of the
setup put together.

`model_index.json` is a bare file at the repository root. An include pattern
such as `--include 'model_index.json'` selects that one file and nothing else —
`huggingface_hub` matches include patterns with `fnmatchcase` against the
repo-relative path — and `hf download` still exits 0, so a tree that holds only
`model_index.json` looks complete. Without the file the server dies at startup
with `Model '<root>' did not resolve to a registered Omni pipeline or a
supported diffusion model`. This recipe fetches the one file directly instead of
relying on include patterns:

```bash
curl -L -o "$VIDU_S3_ROOT/model_index.json" \
  "https://huggingface.co/GensPI/Vidu-S3/resolve/0031aea0f533417800f9f4e32f7bddf25110ae9f/model_index.json"
```

`google/t5gemma-9b-9b-prefixlm-it` is gated behind manual Gemma licence
acceptance. A mirror that has not accepted the licence returns 403 on every file
while `hf download` still exits 0 having fetched only `README.md`, so the encoder
directory looks present at 48 KB. Verify the nine shards by byte size rather than
trusting the exit code; `modelscope download --model
google/t5gemma-9b-9b-prefixlm-it` serves the same revision ungated and is a
working source when HF access has not been granted.

Set `VIDU_S3_ASSETS` to the unmodified
[official example assets](https://github.com/shengshu-ai/Vidu-S3/tree/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/assets).
Point `--allowed-local-media-path` at that checkout itself. The server resolves
symlinks before the containment check, so a directory of symlinks into the assets
makes every `session.start` fail with
`Local media path is outside --allowed-local-media-path`.

## Run the realtime server

One card, one stage, everything resident. `avatar-mini` runs 768x1376 and
`editing-mini` runs 832x1248, both at 24 fps with seed 42 and
`backbone_resolution=512`.

```bash
GPU=4
CFG=$CHECKOUT/vllm_omni/deploy/vidu_s3_mini_realtime.yaml
CUDA_VISIBLE_DEVICES=$GPU vllm serve "$VIDU_S3_ROOT" --omni \
  --served-model-name vidu-s3-mini --host 127.0.0.1 --port 8091 \
  --deploy-config "$CFG" --allowed-local-media-path "$VIDU_S3_ASSETS" \
  --stage-init-timeout 900 --init-timeout 1200
```

`model_variant` in the deploy config selects the task; set it to `avatar-mini` or
`editing-mini`. Startup takes 45-48 s: across the 12 server starts in
`run_final.log`, the window every row of the results table comes from, the
harness records `ready after` as 45 s three times, 46 s once, 47 s twice and 48 s
six times. Across all 25 successful starts in the three harness logs — 12 in
`run_final`, 8 in `run_arms`, 5 in `run_all` — the range is 45-49 s with a 48 s
median. The failed `avatar-graph` start discussed at the end is not among those
25: it never reached readiness, so it contributes no `ready after` line.
Readiness does not split by variant, and neither range is a cold-start figure:
the first request of a window pays the on-disk Triton JIT cache, not the server
start. Startup also logs the attention backend resolution and the AR-Diffusion KV
cache geometry this card gets:

```text
Resolved diffusion attention backend 'SDPA' for role='vidu_s3.backbone'
  (role_category='self') via model default
Resolved diffusion attention backend 'SDPA' for role='vidu_s3.refiner'
  (role_category='self') via model default
AR-Diffusion KV cache: blocks=209 layers=24 local_kv_heads=32 head_size=128
  tokens/frame=1152 frames/block=3 scratch-frames/branch=3 window=15 sink=4
  kv_branches=[('vidu', 0)] cross={} resident_capacity=1 requested_capacity=1
```

The log lines are reflowed here for width; the fields and their order are
verbatim.

`tokens/frame=1152` with `frames/block=3` is what sets the INT8 GEMM row count:
one AR block commits three latent frames, so the backbone's quantized projections
run at M=3456. On `avatar-mini`, a streamed chunk carries three latent frames, except chunk
zero, which carries four (`pipeline_vidu_s3.py`:
`latent_frames = BODY_FRAMES + int(first) if self.task == "avatar" else 1`, with
`BODY_FRAMES = 3` in `kv_history.py:10`; `editing-mini` takes the `else` branch
and carries one latent frame per chunk); the causal VAE expands them to
`4 * latent_frames - (3 if first else 0)` pixel frames, so 13 for chunk zero and
12 for every chunk after it.

Each request then runs through the streaming client:

```bash
python examples/online_serving/streaming_video_generation/streaming_video_client.py \
  --host 127.0.0.1 --port 8091 --model vidu-s3-mini --no-helios-distilled-preset \
  --fps 24 --num-frames 37 --width 768 --height 1376 --seed 42 \
  --prompt 'The person looks toward the camera and speaks naturally with small head movements.' \
  --extra-params "{\"image_path\":\"$VIDU_S3_ASSETS/avatar_example_image.png\",\"audio_path\":\"$VIDU_S3_ASSETS/avatar_example_audio.wav\",\"backbone_resolution\":\"512\"}" \
  --output out/avatar-mini.mp4
```

For `editing-mini`, use `--width 832 --height 1248`, the prompt in
`editing_example_prompt.txt`, and `video_path` plus `reference_image_paths` in
`--extra-params`.

## Results

One card held for the whole window, with `base` legs at both ends. Three timed
requests per arm and no separate warm-up, so the spread column includes the
first request's JIT and graph-capture cost. Peak memory is the maximum of a
200 ms `nvidia-smi` sample minus the idle reading taken before the server
started.

The raw harness windows and per-arm results behind this table are published on
the evidence branch
[`zyforsure/vllm-omni@vidu-s3-sm80-evidence`](https://github.com/zyforsure/vllm-omni/tree/vidu-s3-sm80-evidence):
`run_all_gpu4.log`, `run_arms_gpu4.log`, `run_final.log`, `arms_results.json`,
`bench_v2.sh` and `logs-server/env-and-digests.txt`.

| Arm | Variant | Revision | Frames | Timed runs | Median wall (s) | Spread (s) | Peak over idle (GiB) | Exit | PSNR vs base |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| base (recipe defaults) | `avatar-mini` | `9697ddd0b` (closing leg) | 37 | 3 | 13.23 | 13.18–14.29 | 67.29 | ok | — |
| base (recipe defaults) | `editing-mini` | `81a9097` (opening leg) | 37 | 3 | 17.06 | 17.05–21.35 | 46.21 | ok | — |
| `conditioning_cache_size: 0` | `avatar-mini` | `81a9097` | 37 | 3 | 13.30 | 13.20–14.57 | 67.29 | ok | inf (bit-identical) |
| `conditioning_cache_size: 0` | `editing-mini` | `81a9097` | 37 | 3 | 16.96 | 16.81–17.88 | 46.21 | ok | inf (bit-identical) |
| `keep_models_resident: false` | `avatar-mini` | `81a9097` | 37 | 3 | 13.23 | 13.21–14.44 | 67.29 | ok | inf (bit-identical) |
| `keep_models_resident: false` | `editing-mini` | `81a9097` | 37 | 3 | 16.81 | 16.77–17.83 | 46.21 | ok | inf (bit-identical) |
| `refiner_cuda_graph: true` | `avatar-mini` | `81a9097` | 37 | 3 | 13.31 | 13.22–23.67 | 72.35 | ok | inf (bit-identical) |
| `refiner_cuda_graph: true` | `editing-mini` | `81a9097` | 37 | 3 | 16.71 | 16.69–19.99 | 49.56 | ok | inf (bit-identical) |
| SM80 INT8 tile branch | `avatar-mini` | `81a9097` + tile patch | 37 | 3 | 11.24 | 11.20–12.48 | 67.29 | ok | inf (bit-identical) |
| `BufferedMP4Encoder` instead of `ChunkedMP4Encoder` | `avatar-mini` | `81a9097` + encoder swap | 37 | 3 | 13.27 | 13.19–14.53 | 67.29 | ok | inf (bit-identical) |
| checkout before #11949 | `avatar-mini` | `937701818` | 37 | 3 | 15.89 | 15.71–16.95 | 68.91 | ok | 40.46 dB |

The two `base` rows come from different legs of the same window: the
`avatar-mini` row is the closing control leg at `9697ddd0b`, the `editing-mini`
row the opening leg at `81a9097`.

The harness arm ids, in the order the table lists them, are `base`,
`no-cond-cache`, `no-resident`, `refiner-graph`, `sm80-tile`, `no-stream-mp4`
and `pre-int8-kernels`. `avatar-graph` produced no row at all; it fails at
startup, as described below.

### Reading the wall-clock column

The two `base` legs do not agree, for two disclosed reasons rather than one. The
opening leg ran 18.95 / 16.56 / 16.52 s (median 16.56) and the closing control
leg ran 14.29 / 13.18 / 13.23 s (median 13.23). The first reason is the cold
on-disk Triton JIT cache that the first request of a window pays — though that
does not account for the `run_arms` control, which ran 16.89 / 16.73 / 15.31 s in
a later arm of a later window at the same revision. The second is
that the two legs are not on the same revision: the opening leg ran at `81a9097`
and the closing one at `9697ddd0b`, and the AR-Diffusion KV cache and the
streaming client differ between them. Neither leg is a clean baseline for the
other, and the opening one should not be used as a baseline at all.

The arms in between all ran at `81a9097`, and once the card is warm they cluster
tightly: `no-cond-cache` 13.30, `no-resident` 13.23, `refiner-graph` 13.31 and
`no-stream-mp4` 13.27 s. That clustering is what makes `sm80-tile` readable,
because it ran at the same revision plus the tile patch and landed at 11.24 s
(11.20-12.48) against those four. The remaining exception, `pre-int8-kernels` at
15.89 s (15.71-16.95), is the deliberately older `937701818` checkout. Walls are
only comparable between arms that share a revision. The `editing-mini` `base` leg
carries the same first-request cost inside its own spread, 17.05-21.35 s against
a 17.06 s median.

**The `base` arm at `81a9097` is not in that cluster, and nothing retained
explains why.** Both sides of the gap are at `81a9097`, so the
`81a9097..9697ddd0b` delta cannot be the explanation. The `run_arms` window
reproduces the gap inside one window at one revision: `no-cond-cache` settled at
13.30 s (14.97 / 13.60 / 13.30), `no-resident` at 13.22 (14.39 / 13.19 / 13.22)
and `refiner-graph` at 13.09 (23.56 / 13.13 / 13.09), while the `base` control
that closed that same window ran 16.89 / 16.73 / 15.31 with the tree clean (the
tile patch reverted, `git status` empty). The `base` arm was slow both as the
first arm of `run_final` and as the last arm of `run_arms`, so position within a
window does not explain it either. Against the variant arms' settled
13.09-13.31 s the gap is 2.0-3.7 s. It is unexplained by anything retained, and
this recipe does not speculate further. What it does mean is that the table's
`avatar-mini` base row is a `9697ddd0b` reading and cannot be used to say what
the ablation arms did to latency at `81a9097`. The `editing-mini` base row is
the opening leg at `81a9097`, so all four `editing-mini` rows share one revision
and the editing comparison below is same-revision.

Peak memory shows no such drift. The harness reports `idle_mib=30` and
`peak_mib=68938` for every `avatar-mini` leg of `base`, and `peak_mib=47344` for
every `editing-mini` one, which is the 67.29 GiB and 46.21 GiB the table reports
after the idle reading is subtracted.

Every arm except `pre-int8-kernels` produced a video **bit-identical** to
`base` (`psnr` average `inf`), so the configuration arms are latency and memory
knobs only and carry no quality trade. `avatar-graph` is absent because it fails
at startup; see below.

The two results worth acting on, scoped to what same-revision data supports:

- `refiner_cuda_graph: true` costs 5.06 GiB of peak memory on `avatar-mini`
  (72.35 against 67.29 GiB) and 3.35 GiB on `editing-mini` (49.56 against
  46.21 GiB). Peak memory shows no revision drift, so that cost is a
  same-revision fact. Leave it off on an 80 GB card unless you need the graph.
- `conditioning_cache_size: 0` and `keep_models_resident: false` change no peak
  memory (68938 MiB on every `avatar-mini` leg, 47344 MiB on every `editing-mini`
  leg), and on `editing-mini` — where all four rows are `81a9097` readings, so
  the comparison is same-revision — they move the median by at most 0.25 s
  (16.81 to 17.06 s against the 17.06 s base) inside run-to-run spreads of
  1.1-4.3 s. The `refiner_cuda_graph` arm, a different knob, lands at 16.71 s.
  The first of those is not a surprise once you read the pipeline:
  under `step_execution`, which the realtime deploy config sets, the cache is
  constructed as `ConditioningCache(0 if od_config.step_execution else capacity)`,
  so the configured `conditioning_cache_size` is already discarded on this path.

**What these arms do not show.** Their latency effect on `avatar-mini` at the
table's base revision was not measured, and the same-revision `avatar-mini` data
points the other way: at `81a9097` the untouched `base` arm ran 16.52-16.89 s warm
while all four variant arms at that revision ran 13.19-13.31 s, at identical peak
memory and byte-identical output. A 3.2 s gap that no ablation explains, on a
pipeline whose `ConditioningCache` construction predicts none, is an open question
rather than a null result. Read the two knobs as memory-neutral and
latency-unmeasured on `avatar-mini`, not as latency-free.

## Verification

Every output is checked with `ffprobe -count_frames`, and each non-base arm is
compared against the base arm's first run with the `psnr` filter.

```text
avatar-mini: video 768x1376, 24/1 fps, 37 frames; audio 48000 Hz, 74 AAC frames
editing-mini: video 832x1248, 24/1 fps, 37 frames; no audio stream
```

Byte identity is the stronger check, and it groups the arms exactly as the PSNR
column does. All 54 MP4s rendered by the per-variant harness windows — every arm,
both variants, all three repeats — hash to three SHA-256 values:

```text
8435be35183e93d2311c20b44a99960d6ebc3c9fde0649670b71c8905a79cefb  27 avatar-mini renders
a44ff52eeaee46ee7a8f16d3b77545cd2fa41dd194fca274b0e34c917a931271  21 editing-mini renders
20b3f44618c6700fe0ab79a61d2a0992853209f6681f3da99d32cea425b188eb   6 pre-int8-kernels renders
```

The 18 directories holding those 54 files are the eleven `*-<variant>` directories
`run_final` wrote plus seven bare-arm directories left by the earlier `run_all`
and `run_arms` windows (the final window's directory listing in the published
`run_final.log` records all 19, `avatar-graph`
included, which holds no render). The 27 avatar renders therefore come from nine
directories — the six `*-avatar-mini` ones plus three bare-arm ones — and the 21
editing renders from seven. The per-file hash list was not retained, so which bare
directories are avatar and which are editing follows from the digest counts and
that listing, not from a retained per-file listing. Only `pre-int8-kernels`
differs, which is the point of that arm.

The harness writes every arm to `OUT=/work/out/$ARM-$VARIANT`, so `run_final`'s
opening and closing `base` legs wrote to the same `base-avatar-mini` path and the
closing leg overwrote the opening one — that directory holds one revision's files,
not two. What the group does contain is the bare `base` directory (mtime 04:20,
inside the `run_arms` window, whose config dump records `model_variant:
avatar-mini`), which is an `81a9097` render, alongside `base-avatar-mini` at
`9697ddd0b` — and both hash to `8435be35`. On that basis the AR-Diffusion KV cache
and streaming client changes between those revisions moved no output byte at 37
frames, which is what lets the two legs appear in one table.

## Deployment parameters

The `model_config` defaults are read from `pipeline_vidu_s3.py`; `enforce_eager`
and `max_num_seqs` are per-stage keys in
`vllm_omni/deploy/vidu_s3_mini_realtime.yaml`. The Mini column is what this
recipe actually ran.

| Parameter | Mini default | This recipe | Why |
| --- | --- | --- | --- |
| `stage_residency` | `auto` | `auto` | Compares **total** device memory against 64 GiB, so an 80 GB card always resolves to `resident` |
| `keep_models_resident` | unset (`None`: auto-resident when every rank has room on the offline path; realtime uses `stage_residency`) | unset, measured against `false` | Measured memory-neutral at 37 frames and latency-neutral on `editing-mini`; latency unmeasured on `avatar-mini`. Nothing rejects `false`, the graph arms key only on `stage_residency: cpu_offload` |
| `conditioning_cache_size` | `4` | `4`, measured against `0` | Holds text/image conditioning between chunks; forced to `0` anyway under `step_execution` |
| `enforce_eager` | `true` | `true` | Required by the realtime deploy config |
| `max_num_seqs` | `1` | `1` | One in-flight session per stage |
| `avatar_cuda_graph` | `false` | measured | `avatar-mini` only; rejected under `cpu_offload` |
| `refiner_cuda_graph` | `false` | measured | Rejected under `cpu_offload` |
| Attention backend | SDPA | SDPA | Model default; `default_attention_backends` has only the `None` key, so every capability major resolves to SDPA |

### The avatar CUDA graph does not fit

`refiner_cuda_graph: true` runs on this card and costs a few GiB of peak memory
over the base arm. `avatar_cuda_graph: true` does not run at all: the server dies
during stage initialization, before any request, with

```text
ValueError: AR-Diffusion available device memory cannot fit one session:
available=38218825728 bytes, required=50816901120 bytes (managed self-attention
+ cross-attention + scratch + model-owned state + K/V staging).
```

The check runs after the resident models are loaded, so on an 80 GB card the
avatar backbone graph leaves 38.2 GB for a session that needs 50.8 GB. This is a
startup failure, not a runtime one, and it is specific to the avatar variant:
`editing-mini` has no avatar graph to enable. Treat the avatar CUDA graph as
unavailable on A800 80GB rather than tuning around it.

This arm is not from the window the results table comes from. `run_final.sh`
deliberately omits it, so the retained `avatar-graph-server.log` is from the
earlier `run_arms_gpu4.log` window. That window entered at the `81a9097` the one
before it had restored to, and `avatar-graph` was its seventh arm (the fourth
avatar-only one) — ahead of the
only checkout-affecting arm it ran, `sm80-tile`, which applies a patch rather than
checking anything out. So this evidence is an `81a9097` reading. The raise site is
`ar_diffusion/kv_cache/manager.py`, one of the three files `9697ddd0b` changes,
and the two byte counts were not re-measured at the revision the closing `base`
leg ran at. The failure mode does not depend on that delta — one session cannot
fit in what is left after the resident models load — but the specific numbers do.
