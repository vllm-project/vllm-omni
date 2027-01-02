# TaoMate-R1: reference-conditioned realtime streaming

[TaoLiveAIGC/TaoMate-R1](https://huggingface.co/TaoLiveAIGC/TaoMate-R1) streams joint
audio and video from a prompt and ordered image references on the
[MiniMax-H3 Ref2VA checkpoint](https://huggingface.co/MiniMaxAI/MiniMax-H3). It ships two
rank-128 LoRA banks: an opening ("cold") bank for the first chunk and a continuation
("warm") bank for every later chunk. vLLM-Omni serves it through the AR-Diffusion engine
and `WS /v1/realtime/video`.

> Status: experimental. The chunk plan, packed layouts, reference conditioning noise and
> Qwen presentation match the release on CPU. GPU numerical parity with the release
> runtime has not been measured yet.

## Execution and cache ownership

A session has a fixed length chosen at `session.start`. Its frame count is aligned to
H3's `17 j + 5` grid, and the whole Ref2VA packed sequence is built once.

| Operation | Model behavior |
| --- | --- |
| Reference encode | Each image is resized to a 2048-pixel short edge (32-pixel grid, Lanczos). It becomes `<Picture i>` in request order for Qwen3-VL, and a video-VAE anchor with the 0.999 condition noise. |
| Chunk plan | 39 frames (12 video latents) open the session; later chunks add 34 frames (10 latents). A 17-frame tail closes sessions whose aligned length requires it. |
| Denoise | Three Euler steps per chunk at sigma indices 0, 16, 33 and 49 of the 50-point shifted schedule (video shift 12, audio shift 3). Audio and video are generated together. |
| Banks | Chunk 0 runs the cold bank, including its clean commit; every later chunk runs the warm bank. |
| Clean commit | Every chunk except the last recomputes its clean audio/video K/V at sigma 0. The last chunk has no successor and skips the write. |
| History | The first chunk's video is the sink, plus the two most recent chunks. Text and reference rows are recomputed in every forward. |
| Decode | Incremental video VAE windows and a sliding-window audio decode publish each chunk before the session ends. |

The LoRA manager pins both banks. The pipeline selects the active bank at each chunk
boundary. With one GPU adapter slot, the switch from cold to warm before chunk 1 reloads
the adapter weights once per session.

## Requirements

- MiniMax-H3 `Ref2VA/` weights and the TaoMate-R1 directory that holds `config.json`,
  `cold/` and `warm/`:

  ```bash
  hf download MiniMaxAI/MiniMax-H3 --include "model_index.json" "Ref2VA/*" --local-dir MiniMax-H3
  hf download TaoLiveAIGC/TaoMate-R1 --local-dir TaoMate-R1
  ```

- Four 96 GB GPUs (validated on RTX PRO 6000 Blackwell). The supplied configurations run
  Ulysses 4 with the FP8 DiT (`fp8_per_channel`) replicated per rank at 480x864 and
  stream the text encoder's layers from host memory.
- One session per server (`max_num_seqs: 1`).

## Realtime serving

```bash
vllm serve /path/to/MiniMax-H3/Ref2VA --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/taomate_r1_usp4_realtime.yaml \
  --lora-path /path/to/TaoMate-R1 --port 8000 \
  --stage-init-timeout 1800 --init-timeout 2100
```

The engine runs a three-chunk throwaway session before serving, covering the cold bank,
the warm bank and the terminal chunk.

Stream a ten-second clip with two references, in order:

```bash
python examples/online_serving/streaming_video_generation/streaming_video_client.py \
  --port 8000 --model /path/to/MiniMax-H3/Ref2VA --size 480x864 --fps 24 --num-frames 243 \
  --seed 9111 --no-helios-distilled-preset \
  --image-reference presenter.png --image-reference product.png \
  --prompt "The presenter from <Picture 1> holds the mug from <Picture 2> and describes it." \
  --output taomate_r1.mp4
```

`session.start` takes `prompt`, an ordered `image_reference` list (1 to 9 images),
`width`/`height` matching the deployment, `fps: 24`, `seed` and `num_frames`.

Both serving modes calculate the target dimensions of all references on the
32-pixel grid before resizing any image. The combined limit is 75,497,472 pixels
per request, enough for nine 2048 × 4096 images. If the total exceeds this
limit, use fewer references or lower `taomate_r1_reference_short_edge`.

Each `video.chunk_metadata` message carries
`model: {"name": "taomate_r1", "chunk_index", "lora_bank", "clean_commit"}`.
The `session.start` message is limited to 4 MiB; use image URLs or compressed images
for large references.

## Ordinary full-request inference

`taomate_r1_usp4_full_request.yaml` returns one MP4 with stereo audio through
`/v1/videos`:

```bash
vllm serve /path/to/MiniMax-H3/Ref2VA --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/taomate_r1_usp4_full_request.yaml \
  --lora-path /path/to/TaoMate-R1 --port 8000

curl --fail-with-body --silent --show-error http://localhost:8000/v1/videos \
  -F 'prompt=The presenter from <Picture 1> holds the mug from <Picture 2> and describes it.' \
  -F 'image_reference=[{"image_url":"https://example.com/presenter.png"},{"image_url":"https://example.com/product.png"}]' \
  -F 'size=480x864' -F 'num_frames=243' -F 'fps=24' -F 'seed=9111'
```

`image_reference` is a JSON list in reference order; each entry is an http(s) URL or a
`data:image/...;base64,` URL. Uploaded `input_references` files are not used for this
model. Poll the returned job and download `/v1/videos/{id}/content` as with other video
models.

## Deployment controls

Both deploys set `default_sampling_params.num_frames` to 240 (243 aligned frames,
seven chunks) and `default_sampling_params.seed` to 42. Change these stage defaults
to customize serving. Explicit requests override them, including `seed: 0`.
Request at least 6 frames so the aligned sequence fills the first video decode window.
Chunk `k` uses `seed + 97 k` and the references use `seed`.

The following keys live under the stage's `model_config`.

| Key | Default | Meaning |
| --- | --- | --- |
| `taomate_r1_width` / `taomate_r1_height` | 768 / 1344 | Fixed canvas. Both edges must be multiples of 32, with a 480-, 768- or 1088-pixel short edge. |
| `taomate_r1_seed` | 42 | Warmup seed and fallback when the pipeline receives no seed. |
| `taomate_r1_default_frames` | 240 | Fallback when the pipeline receives no frame count. |
| `taomate_r1_max_frames` | 1440 | Longest accepted session. Positions beyond the release's typical lengths are untested. |
| `taomate_r1_warmup_chunks` | 3 | Chunks in the startup rollout. |
| `taomate_r1_reference_short_edge` | 2048 | Reference resize short edge, a multiple of 32 in [256, 4096]. Values other than 2048 depart from the release and only serve capacity smoke tests. |
| `taomate_r1_condition_tokens` | two 3:2 references + 1024 (25600 at 2048) | KV staging reserved for the text and reference rows. Each reference costs two rows per 32x32 pixels (Qwen3-VL tokens and anchor rows). A session that needs more grows staging when it starts, or is rejected before streaming if memory cannot hold the larger buffer. |
| `taomate_r1_condition_kv_cache` | false | [Optionally reuse condition K/V](#optional-condition-kv-cache) across warm chunks. |
| `taomate_r1_dump_latents_dir` | unset | Parity debugging: the output rank saves each chunk's final video/audio rows to `<dir>/<session>/chunk_<i>.pt`. Adds a device-to-host copy per chunk. |

The TaoMate decoder and logging controls keep their TaoMate-H3 names because the
mechanisms are shared: `taomate_h3_vae_decoder_tile_size`,
`taomate_h3_vae_decoder_tile_overlap_min`, `taomate_h3_vae_stack_tiling`,
`taomate_h3_cudnn_benchmark`, `taomate_h3_fp8_quant_cuda_op`, `taomate_h3_adaln_cache`,
`taomate_h3_vae_cuda_graph`, `taomate_h3_decode_overlap` and `taomate_h3_log_timings`.
With `taomate_h3_decode_overlap`, each chunk's video and audio decode run on side CUDA
streams alongside the clean-commit forward. TaoMate-H3's audio teacher, prompt hold and merged-LoRA
options do not apply.

## Optional condition KV cache

Both deployments recompute text and reference rows by default. Enabling the cache
stores those rows' K/V separately for the three student steps and the clean commit
during the first warm chunk. Later warm chunks compute only media rows. Sessions
that exceed `taomate_r1_condition_tokens` run uncached.

Changing the row count can change BF16 rounding and cause output drift over a
session. For parity testing, use a build containing the
[batch-invariant LoRA fix](https://github.com/vllm-project/vllm-omni/pull/12322)
and set `export VLLM_BATCH_INVARIANT=1` before launching **both** servers.
The switch alone does not cover dynamic LoRA on builds without that fix.
Compare cache on and off using the same revision, hardware, references, prompt,
seed and frame count before relying on identical output.

To opt in, copy either deploy YAML and merge these settings into its existing
stage 0. Keep the other `model_config` entries and pass the copy to `--deploy-config`.

```yaml
model_config:
  taomate_r1_condition_kv_cache: true
kv_offload_config:
  mode: "on"
  kv_host_quantization: none
```

This uses about 34 GiB of pinned host memory per rank at Ulysses 4 and 25,600
condition rows. The optional `fp8` and `int8` formats are lossy. Without
`kv_offload_config`, the cache requires about 37 GB of GPU memory per rank.
`kv_refresh_interval` does not apply. Remove the offload block when disabling
the cache to avoid a configuration error at startup.

### Experimental two-GPU streaming

The [USP2 example](../../vllm_omni/deploy/taomate_r1_usp2_realtime.yaml)
targets 34 frames every 1.417 seconds at 24 fps. Measure it with your own
inputs. Every `model_config` option in this section is off by default in the
pipeline class, and the USP4 deployments do not set any of them. The example
enables all six, three in each table below. Its FP8 DiT keeps the embedding,
AdaLN and output projections in BF16. It leaves `taomate_h3_vae_stack_tiling`
off because the reference encoder produces mixed tile sizes.

| Key | Requirements | Behavior |
| --- | --- | --- |
| `taomate_r1_condition_kv_host_layers` | An integer from 1 to one less than the layer count. Enable the condition cache with the lossless host settings above. | Keep the last N layers in pinned host memory and the rest on the GPU. Invalid settings fail at startup. |
| `taomate_r1_pack_qkv` | Eager NVIDIA CUDA with Triton, Ulysses 2 or 4, BF16 rows with 56 heads of 128 dimensions. | Pack Q, K and V directly into the send buffer. Unsupported inputs use the original stacked all-to-all. |
| `taomate_r1_fa3` | CUDA BF16 on SM90 with vLLM's bundled FlashAttention-3. | Use FA3 for streaming attention. Unsupported inputs use the default attention path. |

With `taomate_r1_pack_qkv`, each rank receives Q, K and V in a single
all-to-all. The receive buffer is already in sequence order, so attention reads
the three tensors from it as views.

The example's 16,640-row cache is sized for two distinct square reference
images at the 2048-pixel release short edge. Each image costs 8,192 rows, which
leaves 256 rows for text. Each rank holds four phases of K and V, with 28 heads
of width 128 and two bytes per element. The 34 GPU layers therefore need
30.2 GiB and the 16 host layers need 14.2 GiB per rank, in addition to staging.
Larger inputs may fall back to recomputing the conditions.

The other three options are booleans under `model_config`. They act on
media-only forwards or cached warm chunks, so each needs the condition cache
to take effect.

| Key | Requirements | Behavior |
| --- | --- | --- |
| `taomate_r1_condition_kv_overlap_d2d` | `taomate_r1_condition_kv_host_layers`. Startup fails without it. | Restore the cache layers held on the GPU on a second side stream, alongside the host layers' copies. Each layer waits for its own copy before reading its condition rows. |
| `taomate_r1_direct_fa3_output` | Media-only forwards whose media rows start the document. Writing in place also needs `taomate_r1_fa3` and an FA3 build that accepts an `out` buffer. | Allocate the attention output once and let FA3 write the media rows into it. Without in-place support the result is copied into that buffer. Other layouts and full forwards use the default output path. |
| `taomate_r1_direct_output_exchange` | Media-only forwards on NVIDIA CUDA with BF16 rows, Ulysses 2 or 4, equal row counts per rank and all heads on each rank in a count divisible by the Ulysses degree. | Send the attention output in sequence order with a single all-to-all. Full forwards and unsupported inputs use the original reverse all-to-all. |

`taomate_r1_direct_output_exchange` changes what the ranks send each other, so
every rank must use the same value. Every session start checks this, and a
mismatch fails on all ranks with
`workers disagree on taomate_r1_direct_output_exchange`. The other two flags
affect only a rank's own copies. The wire order is independent of
`taomate_r1_direct_fa3_output`. A rank whose FA3 build lacks in-place support
copies the result into the same buffer and sends rows in the same order.

When both copy streams are active, the cache uses events to protect the
staging rows shared with each forward.

- The second stream is created with the cache storage, and only when
  `taomate_r1_condition_kv_overlap_d2d` is set. It needs no additional KV
  storage. On CPU there are no side streams and the option changes nothing.
- A store runs on the copy stream after the forward that filled staging, and
  the next forward waits for the store.
- A restore starts on both side streams after the last forward that read
  staging. Host layers are issued first because their copies are slower. The
  two streams write different layers' staging rows, and each layer's ready
  event follows both its K and its V copy.
- If a restore is interrupted, the cache finishes the copies already issued
  before staging can be reused. Both `release` and `claim` drain the streams.

Check the worker logs at INFO level for the actual QKV exchange path on full
and media-only forwards, the FA3 dispatcher and the four cache restores
(three denoise steps and the clean commit). Look for these messages once per
process when the three flags above are enabled.

- `condition K/V restore copies the device layers on a second stream`
- `staged attention output path`, with `FA3 direct output` or
  `copy attention output`
- `output exchange path`, with `direct sequence-order exchange` or
  `legacy reverse all-to-all`

To assess one option, run the same two-GPU configuration twice and change only
that option, keeping the revision, hardware, references, prompt, seed and
frame count fixed. Setting a boolean to `false` or deleting its key disables
it. Removing `taomate_r1_condition_kv_host_layers` also requires removing
`taomate_r1_condition_kv_overlap_d2d`, since startup fails otherwise. Use
`taomate_h3_log_timings` for chunk times and `taomate_r1_dump_latents_dir` to
compare each chunk's final rows.

For the two-GPU baseline without any option in this section, remove all six
keys and `kv_offload_config` and disable the condition cache. Check numerical
drift from FA3 separately from the row-count effects described above.

## Validation and limits

- Image references only. Video and audio references, and image/video interleaving, are
  rejected; the release's video-reference preprocessing has not been ported.
- The prompt is fixed for the session; `session.interaction` events are rejected.
- Text-to-video without a reference is rejected; use TaoMate-H3 for T2AV.
- The parallel layout differs from the release (Ulysses 4 with TP 1 here, TP2 x Ulysses
  in the release), so outputs match only to numerical tolerance.
- Per-chunk audio decoding has less right context at chunk edges than the release's
  offline decode of the whole session.

Before relying on a deployment, check the following:

- Two distinguishable references keep their order.
- A three-chunk session reports `cold, warm, warm` and `clean_commit` true, true, false.
- Audio/video chunks arrive before the session ends.
- The complete MP4 decodes with both tracks.
