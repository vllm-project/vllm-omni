# Stable Audio 3 (medium) — offline inference

> Status: **text-to-audio working** — issue [#3787](https://github.com/vllm-project/vllm-omni/issues/3787).
> The DiT + SAME autoencoder are ported from
> [Stability-AI/stable-audio-3](https://github.com/Stability-AI/stable-audio-3) (MIT)
> under `vllm_omni/diffusion/models/stable_audio_3/`. audio-to-audio editing and
> inpainting are not wired up yet.

## Model

[`stabilityai/stable-audio-3-medium`](https://huggingface.co/stabilityai/stable-audio-3-medium) — 1.4B-parameter DiT, stereo 44.1 kHz, up to **380 s** of audio per generation.

Small variants are CPU-targeted and **not** the primary serving target:

- [`stabilityai/stable-audio-3-small-music`](https://huggingface.co/stabilityai/stable-audio-3-small-music) — 433M params, up to 120 s
- [`stabilityai/stable-audio-3-small-sfx`](https://huggingface.co/stabilityai/stable-audio-3-small-sfx) — 433M params, up to 120 s

They load the same way as medium: pass the Hub ID exactly as listed above, no `--model-class-name` needed. Hub IDs match case-insensitively, but a different spelling is cached as a separate copy.

Stable Audio 3 **Large** (2.7B) is API-only and out of scope.

## Architecture

`StableAudio3Pipeline.forward` (text → audio) routes conditioning into the DiT,
denoises in bf16, then decodes with the fp32 SAME autoencoder:

```mermaid
flowchart TD
    P["Text prompt + duration"] --> C["conditioning dicts<br/>{prompt, seconds_start, seconds_total}"]
    C --> T5["T5GemmaConditioner<br/>(t5gemma-b-b-ul2)"]
    C --> NUM["NumberConditioner<br/>(seconds_start / seconds_total)"]
    T5 --> ROUTE["get_conditioning_inputs<br/>cross_attn: prompt + seconds_total<br/>global: seconds_total<br/>local_add: inpaint_mask + masked_input"]
    NUM --> ROUTE
    NOISE["Initial noise<br/>[B, io_channels, latent_len]"] --> LOOP
    SCHED["Sigma schedule<br/>(LogSNRShift)"] --> LOOP
    ROUTE --> LOOP
    subgraph DENOISE["Denoise loop — bf16"]
        LOOP["sample_diffusion<br/>(dpmpp-3m-sde)"] <--> DM["DiffusionTransformer<br/>(1.4B DiT)"]
    end
    LOOP --> VAE["SAME AudioAutoencoder<br/>decode — fp32"]
    VAE --> TRIM["trim to requested duration"]
    TRIM --> OUT["stereo WAV @ 44.1 kHz"]
```

## Download

`stabilityai/stable-audio-3-medium` is **gated** — accept the license on its
[model page](https://huggingface.co/stabilityai/stable-audio-3-medium) and
`hf auth login` first. vLLM-Omni recognizes the Hub ID and a local copy of the
repo from SA3's native `model_config.json`, so no preparation step is needed.
Directories prepared by `tools/download_stable_audio_3.py` keep working.

## Run

Run the shared `text_to_audio.py` driver (from the repository root):

```bash
python examples/offline_inference/text_to_audio/text_to_audio.py \
    --model stabilityai/stable-audio-3-medium \
    --prompt "An ambient drone evolving slowly with shimmering overtones" \
    --audio-length 120.0 \
    --num-inference-steps 100 \
    --guidance-scale 7.0 \
    --output sa3_drone.wav
```

### SA3-specific flags

`text_to_audio.py` already supports the relevant flags; SA3 just unlocks longer durations:

| Flag | SA Open 1.0 max | SA3 Medium max | Notes |
| ------ | ---------------- | ----------------- | ------- |
| `--audio-length` | ~47 s | **380 s** | Per Stability AI release |
| `--num-inference-steps` | 100 (default) | 100 | Same default works |
| `--guidance-scale` | 7.0 | 7.0 | CFG, same default |
| `--enable-cpu-offload` | yes | yes | Recommended for long clips |
| `--enable-layerwise-offload` | yes | yes | Pin DiT, offload SAME chunks |
| `--use-hsdp` | yes | **yes** | Shard the 1.4B DiT across GPUs (FSDP2) |
| `--tensor-parallel-size` | yes | not yet | TP not implemented for SA3 (audio peers ship without it) |
| `--ulysses-degree` | yes | not yet | SP not implemented for SA3 |

### SAME autoencoder variant

SA3 ships three SAME variants (Small Music / Small SFX / Medium). The checkpoint's `model_config.json` pretransform block selects the variant; there is no separate `same_variant` runtime override.

## Hardware

| Variant | Peak VRAM | Notes |
| --------- | ----------- | ------- |
| `stable-audio-3-medium` | ~6.5 GB | Single commodity GPU (RTX 3090 / 4070 / A100) |
| `stable-audio-3-small-music` | CPU-targeted | Quality lower; use only when no GPU |
| `stable-audio-3-small-sfx` | CPU-targeted | Quality lower; use only when no GPU |

Medium runs without **Flash Attention 2** -- the PyTorch SDPA / flex-attention fallback works end to end. Flash Attention 2 is recommended for better performance but not required.

## Implementation notes

- Reference implementation: [Stability-AI/stable-audio-3](https://github.com/Stability-AI/stable-audio-3) (MIT)
- Tech report: [arxiv.org/abs/2605.17991](https://arxiv.org/abs/2605.17991)
- Initial scope (per #3787): **text-to-audio only**. Audio-to-audio editing and inpainting/continuation are deferred.
- LoRA: SA3 supports stackable, runtime-adjustable LoRA adapters. A serving-side knob may land in a follow-up PR.
