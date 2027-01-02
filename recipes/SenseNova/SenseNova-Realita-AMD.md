# SenseNova-Realita V1.0 RefA2V on AMD Instinct

## Summary

- Vendor: SenseNova
- Model: `sensenova/SenseNova-Realita-V1.0`
- Task: RefA2V (one reference image, a driving speech track and per-segment motion prompts to a talking video)
- Mode: offline `Omni.generate`
- Hardware: 1x AMD Instinct MI325X
- Maintainer: Community

This recipe runs the offline RefA2V path of
[SenseNova-Realita V1.0](https://huggingface.co/sensenova/SenseNova-Realita-V1.0)
on one AMD Instinct MI325X (`gfx942`, 256 GiB). The model reuses the MiniMax-H3
DiT architecture with its own `transformer_realita` weights and generates
causally in 17-frame chunks. The checkpoint root only declares
`MiniMaxH3ModularPipeline`, so `model_class_name="SenseNovaRealitaPipeline"`
must be passed explicitly. MI300X shares the `gfx942` code path; the runs below
were not repeated on it.

## Supported model contract

| Task | Entrypoint | Input | Output |
| --- | --- | --- | --- |
| RefA2V | `examples/offline_inference/speech_to_video/speech_to_video.py --model-class-name SenseNovaRealitaPipeline` | `prompt` (global text); `multi_modal_data["image"]` (one PIL image or path); `multi_modal_data["audio"]` (driving speech file path); `extra_args["segments"]` as a list of `{end_frame, motion_text}` | 24 fps video at the requested `height`x`width` (32-aligned), `17n + 5` frames cut to the audio length; 32 kHz stereo audio track reconstructed from the driving speech |

Deployment profile: 1x MI325X, BF16, 4 denoising steps, one request, one output
per prompt. The pipeline rejects TP, Ulysses, ring and CFG parallel degrees
greater than one and `num_outputs_per_prompt` other than one.

## References

- Model and official runtime: [OpenSenseNova/SenseNova-Realita](https://github.com/OpenSenseNova/SenseNova-Realita) (`a1441c2`)
- Issue: [#12063](https://github.com/vllm-project/vllm-omni/issues/12063)
- [Supported models](../../docs/models/supported_models.md), [diffusion feature matrix](../../docs/user_guide/diffusion_features.md)

## Hardware

- Accelerator model and per-device memory: AMD Instinct MI325X, 256 GiB
- Number of devices: 1
- Device interconnect: not used
- Qualification scope: runtime-qualified on MI325X; NVIDIA GPUs and MI300X not tested

## Software environment

| Component | Version |
| --- | --- |
| Image | `rocm/vllm-omni:e1d3986225697e7761eca14790f59b647bb4f704` |
| vLLM | `0.35.0` |
| PyTorch | `2.13` |
| diffusers | `0.42.1` |
| `sensenova/SenseNova-Realita-V1.0` revision | `c251b631` |

## Command

Download the pinned checkpoint and the official repository for its sample
manifest, read the `27_refa2v` item, then run the shared speech-to-video
example from the vLLM-Omni repository root. Paths in the manifest are relative
to its directory; `segments` and the manifest frame rate go to the pipeline
through `--extra-args`.

```bash
MODEL=$(hf download sensenova/SenseNova-Realita-V1.0 --revision c251b631 --quiet)
git clone https://github.com/OpenSenseNova/SenseNova-Realita.git
git -C SenseNova-Realita checkout a1441c2

S=SenseNova-Realita/examples
ITEM=$(jq '.[] | select(.sample_id == "27_refa2v")' "$S/examples.json")
jq '{segments, source_fps: (.fps // 24)}' <<<"$ITEM" > realita_extra.json

python examples/offline_inference/speech_to_video/speech_to_video.py \
    --model "$MODEL" --model-class-name SenseNovaRealitaPipeline \
    --image "$S/$(jq -r '.reference_image | if type == "array" then .[0] else . end' <<<"$ITEM")" \
    --audio "$S/$(jq -r .audio_path <<<"$ITEM")" \
    --prompt "$(jq -r .global_text <<<"$ITEM")" \
    --height "$(jq .height <<<"$ITEM")" --width "$(jq .width <<<"$ITEM")" \
    --extra-args @realita_extra.json --output 27_refa2v.mp4
```

The pipeline's defaults (4 steps, 24 fps) come from
`vllm_omni/model_extras/sensenova_realita.py`.

## Verification

The command ends with `Video has 2147 frames at 24.0 fps (89.5s)`. The MP4 is
768x1344, 89.458 s long, with a 32 kHz stereo track of 2863104 samples.

## Notes

- Long videos: the pipeline returns the whole video as float32, about 26.6 GB
  for the 26-segment sample (2147 frames at 768x1344). Host memory for that
  run peaked at about 52 GB while the weights loaded and at about 38 GB while
  the video was handed back and converted to uint8; plan host RAM for the
  larger of the two. The whole command took about 12 min, 643 s of it
  generation.
- Online serving (`/v1/videos`), streaming output, Ref2VA and RefA2VA are not supported.

## Supported features

| Feature | Status on MI325X | Guide |
| --- | --- | --- |
| BF16 | Tested | |
| Cache acceleration (TeaCache, Cache-DiT) | Not supported: the causal K/V cache is part of the model's attention semantics | [Diffusion features](../../docs/user_guide/diffusion_features.md) |
| Multi-GPU (TP/SP/CFG parallel) | Not supported: rejected at construction | [Parallelism](../../docs/user_guide/diffusion/parallelism/overview.md) |
| Multiple outputs per prompt | Not supported: rejected per request | |
| CPU offload, quantization | Not tested | |

## Qualification evidence

On one MI325X with seed 42, against the official runtime on the same GPU
(FlashAttention-3 replaced by SDPA):

| Case | Result |
| --- | --- |
| 3 segments | 243 frames, 768x1344, 24 fps; 324608 audio samples, same as the official output; best lag to the driving audio 0.01 frame; ~145 s per run (load 37 s, generation ~80 s) |
| 3 segments, official driving-audio encodings replayed | 60 DiT predictions and both outputs bit-identical across two runs; chunk 0 mean PSNR against the official output 38.18 dB, later chunks 25.9-39.3 dB |
| 26 segments | segment starts, prompts and all 663 K/V cache prefill/prefix steps match the official plan; 2147 frames, 89.458 s; 2863104 audio samples, same as the official output; best lag 0.01 frame; waveform correlation 0.546 (official 0.547); generation 614 s |

The audio track is the audio VAE's reconstruction of the driving speech, so
its phase is not preserved and waveform correlation stays near 0.55 for both
implementations. These are single bounded runs, not benchmarks.
