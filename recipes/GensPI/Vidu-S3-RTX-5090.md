# Vidu S3 — NVIDIA RTX 5090

> Audio-driven avatar video and reference-guided video editing at 24 fps

## Summary

- Vendor: Shengshu Technology (Vidu)
- Model: [`GensPI/Vidu-S3`](https://huggingface.co/GensPI/Vidu-S3)
- Runtime: Native vLLM-Omni pipeline; no Vidu runtime import
- Mode: Offline inference through `Omni`; one request at a time
- Hardware: NVIDIA GeForce RTX 5090 32 GiB
- Recommended deployment: Mini on one GPU with the text encoder on a second GPU or the host; Pro on four GPUs with `tensor_parallel_size=4`
- Maintainer: Community

Vidu S3 is a two-task diffusion video model. Each task ships a dense INT8
**Mini** backbone and a W4A8 MoE **Pro** backbone, and both backbones share one
INT8 refiner per task.

## Supported model contract

### Tasks and inputs

| Task | Text prompt | Media condition | Shared entrypoint |
| --- | --- | --- | --- |
| Avatar | Required; plain text or a JSON timeline | One portrait image plus driving audio, resampled to 48 kHz | `Omni` startup plus `Omni.generate` |
| Editing | Required; one static segment | One source video plus one or two ordered reference images | `Omni` startup plus `Omni.generate` |

`model_config["model_variant"]` selects the backbone and task. It must be one
of `avatar-mini`, `avatar-pro`, `editing-mini` or `editing-pro`. Pass the
matching optional `task_type` to `Omni` for startup validation. `Omni.generate`
takes the prompt and sampling parameters. The text encoder is the only optional
component: without a local copy the pipeline resolves it from
`google/t5gemma-9b-9b-prefixlm-it`.

### Output

| Category | Specification |
| --- | --- |
| Container | H.264 MP4 at 24 fps with the required `AI-generated` watermark. The MP4 is written while later windows are refined, with the AAC packets before the H.264 packets, so its bytes differ from a file muxed after the last window; the decoded frames and audio do not |
| Duration | Avatar `num_frames = 1 + 12*N`, 25..1441 (1–60 s); Editing follows the source |
| Geometry | `backbone_resolution` sets the backbone area. `512` selects 512² pixels at the source or portrait aspect ratio. Avatar rounds to the nearest 16 pixels and Editing rounds down. The refiner doubles both axes. Editing uses bilinear resizing and composites transparent references over white |
| Audio | Avatar muxes the driving audio as a 48 kHz AAC track; Editing exports video only |
| Audio alignment | Avatar prepends one video frame of silence (1/24 s) so the first frame matches the portrait |
| Frames returned | Exactly the requested count; VAE grid padding is cropped |

Plain Avatar text is one segment. For timestamped Avatar prompts, pass a JSON
string such as `[{"start": 0, "end": 1, "prompt": "smile"}, {"start": 1,
"end": 2, "prompt": "wave"}]`. Editing accepts one static segment.

Editing reads the source at 24 fps. By default it edits the whole clip;
`num_frames` above 1 edits only that many leading frames, and a source shorter
than the request fails. Requests are rejected for `num_outputs_per_prompt > 1`,
for an `fps`/`frame_rate` other than 24, and for `watermarking=False`.

### Profiles provided by this recipe

| Profile | Devices | Purpose |
| --- | ---: | --- |
| Mini, single GPU | 1 | Editing or Avatar; the text encoder goes on another GPU or the host |
| Mini, CP2 / CP4 | 2 or 4 | Sequence-parallel backbone and refiner; text encoder on the host |
| Pro, TP4 | 4 | MoE backbone, refiner, VAE and text encoder sharded over four ranks |

## References

- Model card and weights: <https://huggingface.co/GensPI/Vidu-S3>
- Technical report: <https://arxiv.org/abs/2612.05429>
- Supported models: [`docs/models/supported_models.md`](../../docs/models/supported_models.md)
- Diffusion feature matrix: [`docs/user_guide/diffusion_features.md`](../../docs/user_guide/diffusion_features.md)

## Prepare the checkpoint

Pass the Hub repository to `Omni`. The generic entrypoint resolves the Hub
snapshot automatically, then the pipeline selects the requested variant. The
repository is large, so use the local-directory form below for air-gapped hosts
or predictable startup. Authenticate first with `hf auth login` if the model
access is gated.

```python
omni = Omni(model="GensPI/Vidu-S3", model_config={"model_variant": "editing-mini"}, ...)
```

On a host without Hub access, or to pin a revision, assemble the same layout
once with `hf download` and pass the local directory instead:

```bash
export VIDU_S3_ROOT=/path/to/Vidu-S3

# Editing Mini
hf download GensPI/Vidu-S3 --local-dir "$VIDU_S3_ROOT" \
  --include 'model_index.json' 'lightvae/*' 'editing-mini/*' 'refiner/editing/*'
# Avatar Mini
hf download GensPI/Vidu-S3 --local-dir "$VIDU_S3_ROOT" \
  --include 'avatar-mini/*' 'refiner/avatar/*' 'audio_vae/*'
hf download facebook/wav2vec2-base-960h \
  --local-dir "$VIDU_S3_ROOT/local/wav2vec"
```

```text
$VIDU_S3_ROOT/
├── model_index.json                 # maps model_variant to its backbone partition
├── editing-mini/backbone/quantized/ # INT8 shards, config and export manifest
├── refiner/editing/quantized/
└── lightvae/decoder.safetensors
```

The Wan2.2 teacher VAE, T5Gemma and wav2vec2 stay in their upstream
repositories and are resolved from there. Download them into the snapshot to
keep a run fully offline:

```bash
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir "$VIDU_S3_ROOT/local/video_vae"
hf download google/t5gemma-9b-9b-prefixlm-it --local-dir "$VIDU_S3_ROOT/local/text_encoder"
hf download facebook/wav2vec2-base-960h --local-dir "$VIDU_S3_ROOT/local/wav2vec"  # Avatar
```

`ffmpeg` is required on `PATH` for Editing sources and MP4 output.

## License

The integration code is Apache-2.0 under the project's [license](../../LICENSE),
and each source file carries its SPDX header. The weights are separate
artifacts under the Vidu S3 Community Model License, reproduced in
[`LICENSE.model.txt`](../../vllm_omni/diffusion/models/vidu_s3/LICENSE.model.txt).
Read it before downloading: it grants rights worldwide except in the Excluded
Territories (the European Union, the United Kingdom, the United States and the
Republic of Korea), requires separate written authorization once annual revenue
from products built on the model exceeds USD 1,000,000, and carries the
acceptable-use terms in Exhibit A.

[`NOTICE`](../../vllm_omni/diffusion/models/vidu_s3/NOTICE) and
[`THIRD_PARTY_NOTICES.md`](../../vllm_omni/diffusion/models/vidu_s3/THIRD_PARTY_NOTICES.md)
carry the component terms: the Wan-derived LightVAE decoder code and the Wan2.2
encoder are Apache-2.0, the audio VAE is MIT over Descript Audio Codec, and
T5Gemma adds the [Gemma Terms of Use](https://ai.google.dev/gemma/terms) and
the [Gemma Prohibited Use Policy](https://ai.google.dev/gemma/prohibited_use_policy).
The snapshot ships the agreement and the release's own notices.

## Hardware

| Item | Value |
| --- | --- |
| Accelerator | NVIDIA GeForce RTX 5090 |
| Per-device memory | 32,607 MiB (about 31.8 GiB) |
| Device count | 1 to 4, one per rank |
| Host memory | Decoded windows leave the device as 8-bit RGB, about 3.2 MB per 1376x768 frame, and are encoded while later windows are refined; at most two windows wait for the encoder |

The video stack does not fit resident: a Mini backbone is 26.3 GB, an Avatar
refiner 16.7 GB, an Editing refiner 8.5 GB, and the Wan2.2 encoder plus LightVAE
decoder of the codec about 3 GB. The pipeline therefore loads the VAE, releases
it, loads the backbone, releases it, then loads the refiner beside the VAE, so a
request peaks at its largest stage.
When every rank's card has room for all three beside the conditioning encoders
(their weights plus 16 GiB free), Mini keeps them resident across stages and
requests instead; the ranks decide together, because one rank that reloads each
stage sets the pace for all. `keep_models_resident` overrides the choice.
A request that runs out of device memory fails, and a rank on the default then
returns to one stage at a time. This fallback is best-effort: it is local to
the rank, an explicit `keep_models_resident=true` is kept, and an out-of-memory
error inside a collective can still leave the other ranks waiting.
The Mini text encoder is a separate 17 GiB encoder half and is not released
between requests: it does not fit beside the Mini backbone on one 32 GiB card,
which is why the single-GPU profile places it on a second GPU or the host.

## Software environment

| Item | Value |
| --- | --- |
| vLLM | `>= 0.34.0` (recipe baseline `0.34.0`; measurements below run on `0.35.0`) |
| vLLM-Omni | This checkout |
| PyTorch | 2.14.0+cu130 |
| Precision | Mini INT8 backbone, Pro W4A8 backbone, BF16 activations and VAE |
| Extra packages | `av`, `soundfile` |

## Offline generation

### Mini Editing on one GPU

`text_encoder_device` is a `model_config` value. It may name any GPU that
holds no rank, or `"cpu"`:

```python
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

omni = Omni(
    model="GensPI/Vidu-S3",
    model_config={"model_variant": "editing-mini", "text_encoder_device": "cuda:1"},
    task_type="editing",
    enforce_eager=True,
)
sp = OmniDiffusionSamplingParams()
sp.seed = 42
sp.extra_args = {
    "video_path": "source.mp4",
    "reference_image_paths": ["ref.png"],
    "backbone_resolution": "512",
}
out = omni.generate("turn the speaker's jacket into a hiking shell", sp, use_tqdm=False)
open("editing.mp4", "wb").write(out[0].images[0])
omni.close()
```

### Mini Avatar on one GPU

`num_frames` counts the portrait frame. When omitted, Avatar uses 25 frames.
`1 + 12*N` gives `N` half-second
chunks; the audio must cover `(num_frames - 1) / 24` seconds.

```python
omni = Omni(
    model="GensPI/Vidu-S3",
    model_config={"model_variant": "avatar-mini", "text_encoder_device": "cpu"},
    task_type="avatar",
    enforce_eager=True,
)
sp = OmniDiffusionSamplingParams()
sp.num_frames = 49
sp.seed = 42
sp.extra_args = {"image_path": "portrait.png", "audio_path": "speech.wav"}
out = omni.generate("the presenter smiles and waves", sp, use_tqdm=False)
open("avatar.mp4", "wb").write(out[0].images[0])
omni.close()
```

### Mini CP2 / CP4

Every GPU must become a Ulysses rank, so pass the text encoder to the host and
keep `num_frames` and the canvas unchanged:

```python
omni = Omni(
    model="GensPI/Vidu-S3",
    model_config={"model_variant": "editing-mini", "text_encoder_device": "cpu"},
    ulysses_degree=4,
    task_type="editing",
    enforce_eager=True,
)
```

The pipeline rejects, at construction, a launch that puts ranks in TP, CFG,
pipeline or data parallelism alongside the sequence group, and rejects
`ring_degree` or `allgather_degree` above 1.

### Pro TP4

Four ranks with `tensor_parallel_size=4`; the Pro checkpoints ship four weight
slices. The text encoder shards over the same group, so
`text_encoder_device` is rejected:

```python
omni = Omni(
    model="GensPI/Vidu-S3",
    model_config={"model_variant": "avatar-pro"},
    tensor_parallel_size=4,
    task_type="avatar",
    enforce_eager=True,
)
```

### Optional Pro profile for four 32 GB cards

This experimental profile supports Avatar Pro and Editing Pro offline.
On four SM120 CUDA devices, set `model_config["pro_tp4_32gb"] = True`
to trade extra device and host memory for fewer weight transfers. It defaults
to `False`. Use the shipped W4A8 Pro backbone, the INT8 refiner, eager
execution, and one clip at a time. Leave `keep_models_resident` off and
`stage_residency` at `auto` or `cpu_offload`. FP8, SM90 kernels and
refiner CUDA graphs are incompatible with this profile.

Each rank retains up to 15.75 GiB of packed expert buffers and
reuses the CPU modulation tables. Avatar also retains VAE weights and
resets the codec's temporal state between uses. Each rank needs free
memory for the active stage, workspaces and request data in addition to
the retained weights. The profile keeps the existing INT8 expansion of
the dense video projections. The MoE experts stay packed. Avatar splits
MoE execution for the profiled three-frame body with 774 tokens per rank
and top-8 routing. Other shapes use the regular MoE schedule.

Use the [official assets](https://github.com/shengshu-ai/Vidu-S3/tree/8bbc0e7fa769264212d85b4ab2eb1d3572b6bf85/assets)
and the snapshot above. For Pro, download `avatar-pro/*` and `editing-pro/*`
in place of the Mini backbone folders. Set `VIDU_ASSETS` to the assets
directory. From the repository root, start a fresh engine for each configuration.

```bash
export VIDU_ASSETS=/absolute/path/to/assets
export CUDA_VISIBLE_DEVICES=0,1,2,3
export VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=2400
bench=(python benchmarks/diffusion/bench_vidu_s3_pro.py --model "$VIDU_S3_ROOT" --assets "$VIDU_ASSETS")
"${bench[@]}" --task avatar --frames 241 --output avatar.mp4
"${bench[@]}" --task avatar --frames 241 --pro-tp4-32gb --output avatar-32gb.mp4
"${bench[@]}" --task editing --frames 240 --output editing.mp4
"${bench[@]}" --task editing --frames 240 --pro-tp4-32gb --output editing-32gb.mp4
```

The [benchmark](../../benchmarks/diffusion/bench_vidu_s3_pro.py) reports initialization,
two warmups and four timed `Omni.generate` calls, plus SHA-256 for each
MP4. After closing the engine it decodes each output, checks the frame count,
24 fps timestamps and every frame's dimensions (768×1376 for Avatar and
832×1248 for Editing), and verifies the Avatar audio track at 48 kHz.
Short runs (`--frames 49` for Avatar or `--frames 48` for Editing)
use one warmup and three timed calls. Compare the same checkpoint, inputs
and file cache conditions. A fresh engine can still use cached file pages.

## Realtime WebSocket

See the [H200 realtime recipe](Vidu-S3-H200.md) for the validated single-H200
Mini profiles. The default realtime command loads the Mini backbone and
T5Gemma together on the GPU during startup and exceeds single-card RTX 5090
memory.

## Request fields

Startup configuration uses `model_config`:

| Field | Meaning |
| --- | --- |
| `model_variant` | Required backbone and task selection |
| `pro_tp4_32gb` | Opt into the Pro TP4 profile for four 32 GB CUDA SM120 devices. Defaults to `false`. |
| `text_encoder_device` | Non-TP text encoder placement; omit under TP4 |
| `task_type` | Optional startup check matching the variant task |
| `keep_models_resident` | Offline only: keep the VAE, backbone and refiner loaded between stages and requests; Mini defaults to whether every rank's card has room (CUDA only), Pro to `false`; an explicit `true` is kept after an out-of-memory error |
| `conditioning_cache_size` | Offline only: recent prompts, soundtracks, portraits, Editing sources and reference images whose conditioning is kept, per kind, so a request repeating one skips its encoder; `0` keeps none; default `4` for Mini, `0` for Pro. Pro's sharded text encoder is never cached, so there the option covers media only |

`OmniDiffusionSamplingParams` carries request sampling values:

| Field | Default | Meaning |
| --- | --- | --- |
| `num_frames` | 1 at the framework boundary | Avatar treats 1 as omitted and uses 25; Editing treats 1 as whole source |
| `seed` | 42 | Sampling seed |

`sp.extra_args` carries media and model-specific values:

| Field | Meaning |
| --- | --- |
| `backbone_resolution` | `384`, `512`, `768`, `360p`, `480p`, `540p`, `720p` or `1080p`; default `512` |
| `image_path`, `audio_path` | Avatar portrait and driving audio |
| `video_path` | Editing source video |
| `reference_image_paths` | Editing references, one or two, in prompt order |

## Verification

```bash
ffprobe -v error \
  -show_entries stream=codec_type,width,height,avg_frame_rate,nb_frames,duration,sample_rate \
  -of json editing.mp4
```

An Editing result carries one 24 fps video stream with exactly the requested
frame count. An Avatar result adds a 48 kHz AAC track whose duration matches
the video.

## Measured performance (single RTX 5090)

### Environment and pinned revisions

| Item | Value |
| --- | --- |
| GPU | 1× NVIDIA GeForce RTX 5090 (32,607 MiB), driver `595.80` |
| Host | 2× Intel Xeon Gold 6530 (64 cores / 128 threads), 503 GiB RAM, local NVMe XFS |
| Stack | `uv pip install vllm==0.35.0` (PyPI default CUDA 13.0 wheel bundling `torch 2.14.0+cu130`, `triton 3.8.0` — not the `cu132` index build in the CUDA install guide), `vllm-omni` `5e59ee8` |
| Config | `text_encoder_device="cpu"`, `enforce_eager=True`, `backbone_resolution="512"` or `"720p"`, `seed=42`, default `keep_models_resident` (one stage at a time on 32 GiB), default `conditioning_cache_size=4` |
| Vidu-S3 checkpoint | `GensPI/Vidu-S3@0031aea0f533417800f9f4e32f7bddf25110ae9f` |
| Wan2.2 VAE | `Wan-AI/Wan2.2-TI2V-5B@921dbaf3f1674a56f47e83fb80a34bac8a8f203e` |
| Wav2Vec2 | `facebook/wav2vec2-base-960h@22aad52d435eb6dbaf354bdad9b0da84ce7d6156` |
| T5Gemma-9B | `google/t5gemma-9b-9b-prefixlm-it` (ModelScope mirror rev `3a755e8e24b2d1ef2b3edae8b22f7800ab480fd4`) |

> The measurements in this section used `vllm==0.35.0` (newer than the `0.34.0`
> baseline listed in Software environment). On `vllm 0.35.0`,
> `text_encoder_device="cpu"` currently fails in `T5GemmaEncoder` without the
> CPU RoPE fix tracked in `#12741` (not yet merged into `main`); the runs below
> applied the equivalent `RotaryEmbedding.forward_static` patch locally on top
> of `5e59ee8`.

### Unit and GPU kernel tests

```bash
pytest -q tests/diffusion/models/vidu_s3/
# 417 passed, 72 skipped (Ascend NPU / MUSA / SM90 CUTLASS), 0 failed in 49.09s
```

### Methodology and disk vs. GPU footprint

- **Inputs**: deterministic synthetic assets — for Avatar, a 512×512 RGB
  portrait PNG and a 4.0 s 48 kHz mono WAV tone (`prompt="the presenter smiles
  and speaks calmly"`); for Editing, a 2.0 s 24 fps 640×368 H.264 clip
  (`ffmpeg -f lavfi -i testsrc2=size=640x368:rate=24:duration=2.0 -c:v libx264 -pix_fmt yuv420p source.mp4`)
  and a 512×512 RGB reference PNG (`prompt="turn the main object bright orange"`).
- **Timing boundaries**: `Cold E2E` and `Warm E2E` measure wall-clock time
  around `Omni.generate()` for two consecutive identical requests (1 cold + 1
  warm) in one `Omni` process. Stage breakdowns wrap `pipeline.run()` methods
  with `torch.cuda.synchronize()` before and after each call.
- **Peak VRAM sampling**: recorded per stage via
  `torch.cuda.reset_peak_memory_stats()` and `torch.cuda.max_memory_allocated()`
  (PyTorch allocated memory only; excludes CUDA context and caching-allocator
  reservations).
- **Disk vs. GPU footprint reconciliation**: the Hardware section's `26.3 GB`
  figure is the on-disk size of `avatar-mini/backbone/quantized/` (`24.49 GiB`),
  whereas `editing-mini/backbone/quantized/` is `18.02 GB` (`16.78 GiB`),
  `refiner/editing/quantized/` is `8.47 GB` (`7.89 GiB`), and
  `refiner/avatar/quantized/` is `16.75 GB` (`15.60 GiB`). After loading into
  CUDA, `torch.cuda.memory_allocated()` holds `11.03 GiB` (Editing backbone),
  `5.01 GiB` (Editing refiner), `16.12 GiB` (Avatar backbone), `10.06 GiB`
  (Avatar refiner), and `0.36 GiB` (LightVAE).

### End-to-end latency and peak VRAM

The 27.5–43.1 s cold-to-warm delta combines three effects: cold-disk weight
reads before OS page-cache warmup (+10.7–16.3 s across `load_backbone` and
`load_refiner`), uncached CPU T5Gemma encoding (`8.15–11.96 s`) and media
conditioning, and first-use Triton JIT compilation (~3–11 s). Single-run warm
totals vary by ~1–3 s with host-disk reload variance. All `512` cold vs. warm
MP4 outputs were decoded frame-by-frame with `av` and verified bit-identical
(`MSE = 0.0`, `PSNR = inf`); the `720p` runs only saved the warm MP4 for
`ffprobe` verification.

| Variant | Output (`ffprobe`) | Cold E2E | Warm E2E | Peak VRAM (`allocated`) | Cold vs. warm |
| --- | --- | ---: | ---: | ---: | --- |
| Editing Mini (512, 48 frames) | `1344x768`, 24 fps, 2.00 s | 62.56 s | 21.36 s | 15.19 GiB | Bit-identical |
| Avatar Mini (512, 25 frames) | `1024x1024`, 24 fps, 1.04 s + 48 kHz AAC | 63.80 s | 35.31 s | 19.21 GiB | Bit-identical |
| Avatar Mini (512, 49 frames) | `1024x1024`, 24 fps, 2.04 s + 48 kHz AAC | 61.80 s | 34.27 s | 21.72 GiB | Bit-identical |
| Editing Mini (720p, 48 frames) | `2528x1440`, 24 fps, 2.00 s | 101.53 s | 58.42 s | 25.56 GiB | Not compared |
| Avatar Mini (720p, 25 frames) | `1920x1920`, 24 fps, 1.04 s + 48 kHz AAC | 80.73 s | 53.00 s | 26.91 GiB | Not compared |

### Warm stage breakdown (`backbone_resolution="512"`)

On a single 32 GiB card, stage weight reload and release dominate steady-state
wall time while backbone denoising is under 10%:

| Stage | Editing Mini (48 frames, 13 windows) | Avatar Mini (49 frames, 4 windows) |
| --- | --- | --- |
| Stage weight load + release (`backbone` / `refiner` / 2× `vae` / 3× `release`) | 12.68 s (59.4%) | 26.01 s (75.9%) |
| `refine_and_decode` compute + chunked MP4 | 6.28 s (29.4%, 0.41 s/win steady, peak 8.08 GiB) | 5.79 s (16.9%, 1.07–1.11 s/win steady, peak 13.19 GiB) |
| `run_backbone` denoising | 1.91 s (9.0%, 0.12–0.16 s/win, peak 15.19 GiB) | 2.09 s (6.1%, 0.44–0.57 s/win, peak 21.72 GiB) |
| Remaining orchestration / cache lookup | 0.48 s (2.2%) | 0.37 s (1.1%) |
| **Total (`pipeline.run`)** | **21.35 s** | **34.26 s** |

## Supported features

Use the shared guides for launch syntax and feature semantics; the table lists
the Vidu S3-specific status and topology.

| Feature | Vidu S3 status | Guide |
| --- | --- | --- |
| Sequence parallel | Mini only; Ulysses across the whole run (`ulysses_degree` 1, 2, 4 or 8), no ring or allgather | [Sequence parallel](../../docs/user_guide/diffusion/parallelism/sequence_parallel.md) |
| Tensor parallel | Pro only; exactly TP4 over four GPUs, sharding attention heads, MoE experts, VAE and text encoder | [Tensor parallel](../../docs/user_guide/diffusion/parallelism/tensor_parallel.md) |
| Text-encoder placement | One copy on rank 0 without TP (CUDA or host); sharded over the TP ranks with TP | — |
| VAE parallelism | Mini: set `vae_patch_parallel_size` equal to `ulysses_degree` to shard encode and decode spatially over all ranks (the default 1 leaves it unsharded). Pro: always shards encode and decode over the four TP ranks; leave `vae_patch_parallel_size` at 1 | [VAE parallelism](../../docs/user_guide/diffusion/parallelism/vae_parallelism.md) |
| CFG parallel, pipeline parallel, HSDP | Not supported; rejected at construction | [Feature matrix](../../docs/user_guide/diffusion_features.md) |
| Batching and CUDA graphs | One request at a time, eager execution only | [Feature matrix](../../docs/user_guide/diffusion_features.md) |
| Online serving | Realtime Mini profiles validated on H200 | [H200 realtime recipe](Vidu-S3-H200.md) |
| Stage residency | Optional whole-stage CPU offload for realtime profiles | [H200 deployment parameters](Vidu-S3-H200.md#deployment-parameters) |
| Cache acceleration and LoRA | Not supported | [Feature matrix](../../docs/user_guide/diffusion_features.md) |
| Quantization | Shipped pre-quantized (Mini INT8, Pro W4A8); online quantization knobs do not apply | [Quantization](../../docs/user_guide/diffusion_features.md#quantization-methods) |
