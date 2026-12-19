# Vidu S3 — NVIDIA RTX 5090

> Audio-driven avatar video and reference-guided video editing at 24 fps

## Summary

- Vendor: Shengshu Technology (Vidu)
- Model: [`GensPI/Vidu-S3`](https://huggingface.co/GensPI/Vidu-S3)
- Runtime: Native vLLM-Omni pipeline; no Vidu runtime import
- Mode: Offline inference through `Omni` and optional Avatar Pro streaming, one request at a time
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
| vLLM | 0.34.0 |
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

This profile is experimental. The four-card experiments used vLLM
0.35.0 and PyTorch 2.14.0+cu132 on driver 595.58.03. They used a
[previous checkout](https://github.com/vllm-project/vllm-omni/commit/2e5f76165c4239f02e345430e63ccf2dfa2e52a1)
with prototype changes. The integrated profile still needs a four-GPU run.

On four SM120 CUDA devices, set `model_config["pro_tp4_32gb"] = True`
to trade extra device and host memory for fewer weight transfers. It defaults
to `False`. Use the shipped W4A8 Pro backbone, the INT8 refiner, eager
execution, and one clip at a time. Leave `keep_models_resident` off and
`stage_residency` at `auto` or `cpu_offload`. FP8, SM90 kernels and
refiner CUDA graphs are incompatible with this profile.

Offline, each rank retains up to 15.75 GiB of packed expert buffers and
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
directory. From the repository root, run the same clip once per configuration,
using a new engine each time.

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

### Avatar Pro on four RTX 5090 GPUs

The profile offloads each T5Gemma shard between prompt updates, retains
up to 9 GiB of packed backbone experts per GPU, and reserves the largest
remaining stage upload when sizing the KV cache. It keeps CPU copies of
large immutable buffers and uploads them through two 4 MiB pinned slots
per rank. Allow enough host memory for the offloaded stages on all four
ranks. Streaming Editing Pro is outside this profile.

Set `VIDU_S3_ROOT` and `VIDU_ASSETS` to absolute paths in both shells.
Run from the repository root. Create a separate deployment file to keep
the [default TP4 deployment](../../vllm_omni/deploy/vidu_s3_pro_realtime.yaml)
unchanged.

```bash
python - <<'PY'
from pathlib import Path
import yaml

config = yaml.safe_load(Path("vllm_omni/deploy/vidu_s3_pro_realtime.yaml").read_text())
config["stages"][0]["model_config"].update(pro_tp4_32gb=True, stage_residency="cpu_offload")
Path("vidu-pro-5090.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
PY
vllm serve "$VIDU_S3_ROOT" --omni --served-model-name vidu-s3-pro \
  --host 127.0.0.1 --port 8000 --deploy-config vidu-pro-5090.yaml \
  --allowed-local-media-path "$VIDU_ASSETS" --stage-init-timeout 900 --init-timeout 1200
```

Once `/health` succeeds, run the streaming client in the other shell.

```bash
python examples/online_serving/streaming_video_generation/streaming_video_client.py \
  --host 127.0.0.1 --port 8000 --model vidu-s3-pro --no-helios-distilled-preset \
  --fps 24 --num-frames 61 --width 768 --height 1376 --seed 42 \
  --prompt "$(cat "$VIDU_ASSETS/avatar_example_prompt.json")" \
  --extra-params "$(python -c 'import json, os
p = os.environ["VIDU_ASSETS"]
print(json.dumps(dict(image_path=p+"/avatar_example_image.png", audio_path=p+"/avatar_example_audio.wav",
                      backbone_resolution="512")))')" \
  --output avatar-pro-61.mp4
```

### Mini

See the [H200 realtime recipe](Vidu-S3-H200.md) for the validated single-H200
Mini profiles. The default realtime command loads the Mini backbone and
T5Gemma together on the GPU during startup and exceeds single-card RTX 5090
memory.

## Request fields

Startup configuration uses `model_config`:

| Field | Meaning |
| --- | --- |
| `model_variant` | Required backbone and task selection |
| `pro_tp4_32gb` | Optional 32 GB TP4 profile for Pro offline and Avatar Pro streaming. Defaults to `false`. |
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
| Online serving | Optional Avatar Pro TP4 profile on RTX 5090, Mini on H200 | [Realtime WebSocket](#realtime-websocket) |
| Stage residency | Optional whole-stage CPU offload for realtime profiles | [H200 deployment parameters](Vidu-S3-H200.md#deployment-parameters) |
| Cache acceleration and LoRA | Not supported | [Feature matrix](../../docs/user_guide/diffusion_features.md) |
| Quantization | Shipped pre-quantized (Mini INT8, Pro W4A8); online quantization knobs do not apply | [Quantization](../../docs/user_guide/diffusion_features.md#quantization-methods) |
