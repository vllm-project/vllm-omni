# Kandinsky S2V 1.0 — H100

> Speech-to-video avatars from one portrait and a speech track, Lite and Pro

## Summary

- Vendor: Kandinsky Lab
  ([`kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers`](https://huggingface.co/kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers),
  [`kandinskylab/Kandinsky-S2V-1.0-Pro-distill-Diffusers`](https://huggingface.co/kandinskylab/Kandinsky-S2V-1.0-Pro-distill-Diffusers))
- Model: Kandinsky S2V 1.0 Lite (2.3B-parameter DiT) and Pro (21.4B-parameter DiT), base and PiFlow-distilled
- Task: Speech-to-video: a talking-head video animated from one reference image
  and a speech track
- Mode: Offline (`Omni(...)`) and online serving with the OpenAI-compatible
  `/v1/videos` API
- Hardware: 1-8x NVIDIA H100 80GB HBM3
- Maintainer: Community

## When to use this recipe

Choose the model by its Diffusers repository. Both variants share the same inputs and output format.

| Variant | Lite | Pro | Default sampling |
| --- | --- | --- | --- |
| Base | `kandinskylab/Kandinsky-S2V-1.0-Lite-Diffusers` | `kandinskylab/Kandinsky-S2V-1.0-Pro-Diffusers` | 50 grid points, 49 Euler updates, CFG 3.0 |
| Distilled | `kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers` | `kandinskylab/Kandinsky-S2V-1.0-Pro-distill-Diffusers` | 16 PiFlow steps |

The pipeline generates the video in 5-second chunks, each conditioned
on the previous ones through a FramePack-style memory, so a clip lasts as long
as its speech. Ulysses sequence parallelism is the way to scale: on the
bit-exact path (see [Measurements](#measurements)) it matches one GPU and
Diffusers bit for bit. Tensor parallelism splits the DiT weights when memory
is the limit. For close agreement with Diffusers, use eager execution and
PyTorch SDPA. Recheck parity on the deployment hardware.

## Supported model contract

| Task | Entrypoint | Input | Output |
| --- | --- | --- | --- |
| Speech-to-video over HTTP | `vllm serve <model> --omni` (`/v1/videos`, `/v1/videos/sync`) | One reference image, one speech track and a required non-empty text prompt | MP4 with H.264 video at 25 fps and AAC speech |
| Offline speech-to-video | `Omni.generate()` | One reference image and one speech track, optional text prompt | RGB frames at 25 fps, speech samples and sample rate. Mux the frames and speech to create an MP4. |

- Reference image: one, any size. The pipeline picks the bucket closest in
  aspect ratio (512x512, 768x512 or 512x768, height x width), then resizes and
  center-crops. If you set `height` and `width`, each must be a multiple of 16
  between 64 and 2048 pixels, inclusive.
- Speech: one track, at least one video frame (40 ms) long, at most 300 s
  (the Qwen2.5-Omni speech encoder's window; the longest track tested here is
  12 s). It is resampled to 16 kHz for
  the encoder; the output video carries the track at its own sample rate,
  downmixed to mono.
- Duration: the clip is generated in 5 s chunks (125 frames) and cut to the
  speech length. A 12 s track takes 3 chunks and yields 300 frames.
  Floating-point truncation can drop one frame at exact boundaries, as in
  the reference pipeline. For example, 18,560 samples at 16 kHz yield 28
  frames instead of 29. The full audio is retained. Omit `num_frames` and
  `seconds`. Specify both dimensions or neither, since the HTTP adapter
  can discard a lone dimension.
- Prompt: optional offline, where a blank prompt means the default prompt
  the model was trained with (a stable medium close-up of a speaking subject;
  `DEFAULT_PROMPT` in the pipeline). `/v1/videos` requires a non-empty
  `prompt` field: send that default prompt, or your own.
- Fixed settings: 25 fps (any other `fps` is a 400), one video per request,
  no custom `sigmas`/`timesteps`. Base models use joint text and speech
  guidance. The second pass uses the negative prompt and silent speech
  features. Omit the negative prompt for the default. Set `guidance_scale=1`
  to run only the positive pass. Provide at least two Euler grid points.
  Distilled checkpoints ignore guidance and negative prompts with a warning.

## References

- Hub checkpoints: [Lite](https://huggingface.co/kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers),
  [Pro](https://huggingface.co/kandinskylab/Kandinsky-S2V-1.0-Pro-distill-Diffusers)
- Model code: [`kandinskylab/kandinsky-s2v`](https://github.com/kandinskylab/kandinsky-s2v)
- Diffusers reference implementations: `KandinskyS2VModularPipeline` and
  `KandinskyS2VDistilledModularPipeline`,
  added by huggingface/diffusers#15164 (merge commit `9904951e`); not in a
  diffusers release yet
- Another speech-to-video recipe: [`Wan-AI/Wan2.2-S2V.md`](../Wan-AI/Wan2.2-S2V.md)

## Hardware

- Accelerator model and per-device memory: NVIDIA H100 80GB HBM3
  (driver 570.133.20)
- Number of devices: 1, 2, 4 or 8
- Device interconnect: NVLink (NVSwitch)
- Host memory: layerwise offload keeps the Pro transformer blocks (19.6B
  parameters, about 39 GB in bf16) in pinned host memory on every rank: about
  315 GB of host RAM for `--usp 8`.
- Qualification scope: the profiles in [Measurements](#measurements), offline,
  with frame comparisons against Diffusers on the same machine,
  online through `/v1/videos/sync` on one, four or eight GPUs.

## Software environment

- OS: Ubuntu 22.04.5 LTS
- Python: 3.12.13
- Driver / runtime: NVIDIA driver 570.133.20 with the CUDA 13.0
  forward-compatibility package; torch 2.14.0+cu130
- vLLM version: 0.36.0
- vLLM-Omni version or commit: `ee383cf4b` and `99214dfcf` with the same S2V model code
- diffusers 0.42.1, transformers 5.25.1 and 5.22.0 (the Diffusers reference ran in a
  separate environment: diffusers `9904951e`, torch 2.14.1+cu130,
  transformers 5.19.0)

## Command

Base Lite on one GPU or base Pro with layerwise offload:

```bash
vllm serve kandinskylab/Kandinsky-S2V-1.0-Lite-Diffusers --omni --host 127.0.0.1 --port 8091
VLLM_OMNI_VIDEO_SYNC_TIMEOUT=5400 vllm serve kandinskylab/Kandinsky-S2V-1.0-Pro-Diffusers --omni --enable-layerwise-offload --host 127.0.0.1 --port 8091
```

For long generations, prefer the asynchronous `/v1/videos` endpoint or set
`VLLM_OMNI_VIDEO_SYNC_TIMEOUT` in seconds before starting the server.
The default 600 s limit returned HTTP 504 for base Pro on one H100.
With a 5400 s limit the same request completed in 2118 s.

For base Pro with `--tensor-parallel-size 2` or `--tensor-parallel-size 4`,
set `VLLM_OMNI_DLO_DP_WAVE_TIMEOUT=5400` before starting Omni. The 12 s
workload exceeded the default 600 s executor deadline on both configurations.
This RPC deadline also applies to offline generation. Synchronous HTTP
requests have the separate video timeout described above.

For base checkpoints, the multipart request below also accepts
`-F guidance_scale=3.0` and `-F negative_prompt="blur, subtitles"`.

Distilled Lite on one GPU:

```bash
vllm serve kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers --omni \
  --host 127.0.0.1 --port 8091
```

Lite on 4 GPUs (Ulysses):

```bash
vllm serve kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers --omni \
  --host 127.0.0.1 --port 8091 --usp 4
```

Pro on 8 GPUs (Ulysses with layerwise offload):

```bash
vllm serve kandinskylab/Kandinsky-S2V-1.0-Pro-distill-Diffusers --omni \
  --host 127.0.0.1 --port 8091 --usp 8 --enable-layerwise-offload
```

For repeated offline sessions, keep pinned memory enabled with
`enable_layerwise_offload=True`. Call `omni.close()` in a `finally` block
after consuming the output. Wait for worker processes to exit before
reusing the GPUs. A worker can log `Shutdown complete` before it exits.

With pinned layerwise offload, CUDA workers release cached host memory
during shutdown. Restart was verified with Pro-distill on four H100s
(`ulysses_degree=4`, eager mode, `TORCH_SDPA`). Check shutdown separately
on other topologies. Disabling pinned memory slows weight transfers.

Pro on one GPU needs `--enable-layerwise-offload`: resident, the Pro DiT and
the speech encoder leave too little room for the VAE decode (see Notes).

The server commands use the default attention backend and `torch.compile`. For
a same-host comparison against Diffusers, use transformers 5.22.0, add `--enforce-eager` and set
`DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA`.

Offline:

```python
from PIL import Image
from vllm_omni.entrypoints.omni import Omni
from vllm_omni.inputs.data import OmniDiffusionSamplingParams

omni = Omni(model="kandinskylab/Kandinsky-S2V-1.0-Lite-distill-Diffusers", ulysses_degree=1)
output = omni.generate(
    {
        "prompt": "",  # blank: the model's default prompt
        "multi_modal_data": {"image": Image.open("portrait.png").convert("RGB"), "audio": "speech.wav"},
    },
    OmniDiffusionSamplingParams(seed=42),
)[0]
frames = output.images[0][0]  # (num_frames, height, width, 3) uint8, 25 fps
speech = output.multimodal_output["audio"]  # the input track, for muxing
sample_rate = output.multimodal_output["audio_sample_rate"]
```

## Verification

`/v1/videos/sync` takes multipart form fields. The portrait goes in
`input_reference`, the speech in `audio_reference` as JSON with an
`audio_url`: an http(s) URL or a data URL. A form field holds at most 1 MB,
so send a data URL as compressed audio (a 12 s MP3 at 128 kbit/s is about
250 KB in base64) rather than WAV:

```bash
ffmpeg -i speech.wav -b:a 128k speech.mp3
printf '{"audio_url": "data:audio/mpeg;base64,%s"}' "$(base64 -w0 speech.mp3)" > audio_ref.json
curl -s -o avatar.mp4 -X POST http://127.0.0.1:8091/v1/videos/sync \
  -F "prompt=A person talking to the camera" \
  -F "input_reference=@portrait.png" \
  -F "audio_reference=<audio_ref.json" \
  -F "seed=42"
python -c "import av; c = av.open('avatar.mp4'); print([(s.type, s.codec_context.name, s.frames) for s in c.streams])"
```

With a 12 s track and a landscape portrait (1280x704 here), expect an H.264 stream of 300
frames at 768x512 and 25 fps, and an AAC stream of 12 s. Requests that cannot
be served, such as `-F fps=24`, return 400 with the reason.

## Measurements

### vLLM 0.36.0

A 12-second speech clip produces 300 frames at 768×512. The measurements
use seed 42, the default prompt and transformers 5.25.1 on shared H100 hosts.
Offline times average the second and third generations, excluding load time.
Eager runs use PyTorch SDPA. Compiled runs use the default backend.
Pro uses layerwise offload. API times include the first request after startup.

| Checkpoint | GPUs | Eager (s) | Compiled (s) | API (s) |
| --- | ---: | ---: | ---: | ---: |
| Lite | 1 | 950.9 | 513.1 | 521 |
| Lite | 4 | 255.9 | 143.6 | — |
| Pro | 1 | 3962.3 | — | 2118 |
| Pro | 8 | 553.4 | 420.7 | 345 |
| Lite-distill | 1 | 173.6 | 135.0 | 127 |
| Lite-distill | 4 | 49.3 | 84.0 | 47 |
| Pro-distill | 1 | 667.1 | — | 393 |
| Pro-distill | 8 | 115.3 | 58.8 | 98 |

A dash indicates an unmeasured profile. With transformers 5.22.0 from
`requirements/cuda-runtime.txt`, all four checkpoints reproduced all 300
Diffusers frames in single-GPU eager runs. With 5.25.1 the Lite comparison
showed small differences. Check the installed version before comparing RGB
frames. The older tables below describe a separate environment.

### Tensor parallelism on vLLM 0.36.0

The visual projections split output channels. Before each attention output
or FFN down projection, ranks gather the input channels so a dot product
does not sum already-rounded BF16 partial results. Short text and audio
projections gather weights one layer at a time to keep the dense matrix
shape. This costs extra communication. Prefer Ulysses if the model fits.

The table shows the 12-second reference example on Omni `1e05acbfd` with
the S2V changes, seed 42, eager SDPA, transformers 5.22.0 and Diffusers
`9904951e`. Each TP run used a reference on the same H100 host. We compared
raw frames from the first generation after warmup.

| Checkpoint | TP2 PSNR by block (dB) | TP4 PSNR by block (dB) |
| --- | --- | --- |
| Lite | identical | identical |
| Pro | 62.28 / 62.22 / 62.18 | identical |
| Lite-distill | identical | identical |
| Pro-distill | 62.24 / 62.23 / 62.23 | identical |

Blocks contain 125, 125 and 50 raw RGB frames. Identical means all 300 frames match byte for byte.

Across three portrait and speech pairs (8 to 12 seconds), all 12 TP4
comparisons matched exactly. At TP2 both Lite models matched exactly and
the two Pro models differed by at most two levels per 8-bit channel.
Earlier runs of the same example showed small TP4 differences on Pro.
Bitwise equality can vary across runs and hardware.

Resident Pro TP2 leaves little room for VAE decode on 80 GB GPUs.
If memory is fragmented, try `PYTORCH_ALLOC_CONF=expandable_segments:True`
before launching the process. Use layerwise offload for more headroom.

### Historical distilled measurements on vLLM 0.34.0

These runs used Omni `80a7d9286`, S2V fingerprint `09c39788d495126b` and transformers 5.22.2.

Input: the reference portrait and 12 s speech track from
[`kandinskylab/kandinsky-s2v@cc140d5`](https://github.com/kandinskylab/kandinsky-s2v/tree/cc140d5/dev/comfyui/example_inputs)
(3 chunks, 300 frames at 512x768), seed 42, blank prompt, 16 steps, offline
`Omni`. Checkpoints: Lite revision `ed1a9b2c`, Pro revision `80c7440b`. Each
configuration ran three generations in one process; the time is the mean of
the second and third (the first warms up), with the half-range after ±. Peak
is the largest per-rank `torch.cuda.max_memory_reserved`. PSNR is per 5 s chunk
against the Diffusers pipeline run on the same machine; "identical" means every
frame matches bit for bit. All numbers come from one 8x H100 host (AMD EPYC
9474F) at one code revision; each group of runs started with no other process
on any GPU.

Eager path with `DIFFUSION_ATTENTION_BACKEND=TORCH_SDPA` and `--enforce-eager`
(`enforce_eager=True`), the same kernels as Diffusers:

| Model | GPUs | Layout | Flags | Generation | Peak | vs Diffusers |
| --- | --- | --- | --- | --- | --- | --- |
| Lite, Diffusers `9904951e` | 1 | — | — | 175.7 ± 0.0 s | 67.0 GiB | reference |
| Lite | 1 | — | — | 173.3 ± 0.2 s | 64.1 GiB | identical |
| Lite | 1 | — | `--enable-cpu-offload` | 176.3 ± 0.2 s | 46.9 GiB | identical |
| Lite | 1 | — | `--vae-use-tiling` | 187.7 ± 0.0 s | 30.3 GiB | 43.6 / 39.5 / 41.3 dB |
| Lite | 2 | `--usp 2` | — | 95.3 ± 0.0 s | 64.1 GiB | identical |
| Lite | 4 | `--usp 4` | — | 49.3 ± 0.0 s | 64.1 GiB | identical |
| Lite | 2 | `--tensor-parallel-size 2` | — | 105.3 ± 0.1 s | 62.2 GiB | 54.2 / 44.7 / 49.5 dB |
| Lite | 4 | `--tensor-parallel-size 4` | — | 66.3 ± 0.0 s | 61.0 GiB | 53.4 / 43.3 / 46.5 dB |
| Pro, Diffusers `9904951e` | 1 | — | ComponentsManager auto CPU offload | 719.6 ± 1.2 s | 53.2 GiB | reference |
| Pro | 1 | — | `--enable-layerwise-offload` | 676.6 ± 7.9 s | 64.6 GiB | identical |
| Pro | 2 | `--usp 2` | `--enable-layerwise-offload` | 352.7 ± 0.1 s | 64.6 GiB | identical |
| Pro | 8 | `--usp 8` | `--enable-layerwise-offload` | 98.6 ± 0.0 s | 64.6 GiB | identical |
| Pro | 2 | `--tensor-parallel-size 2` | — | 412.3 ± 4.6 s | 77.5 GiB | 52.6 / 45.9 / 37.1 dB |
| Pro | 4 | `--tensor-parallel-size 4` | — | 256.1 ± 0.0 s | 71.7 GiB | 53.0 / 48.0 / 47.7 dB |

Pro does not fit one 80 GB GPU resident in Diffusers either.

Where the time goes (Lite, bit-exact path, hot generations, CUDA-synchronized
sums; the four-GPU row uses the lowest worker PID):

| Side | Generation | DiT forwards (48) | VAE decode on this rank | Decode and gather to rank 0 | Rest: encoders, scheduler, glue |
| --- | --- | --- | --- | --- | --- |
| Diffusers, 1 GPU | 175.7 s | 149.7 s | 23.2 s | — | 2.8 s |
| vLLM-Omni, 1 GPU | 174.5 s | 150.5 s | 23.2 s | 23.6 s | 0.4 s |
| vLLM-Omni, `--usp 4` (worker view) | 49.3 s | 40.7 s | 7.7 s | 8.1 s | 0.4 s |

A second process reproduced the reference frames. Lite took 174.2 s on one GPU and 49.3 s on four GPUs. Pro with layerwise offload took 678.1 s on one GPU. The corresponding one-GPU Diffusers repeats took 175.8 s and 720.3 s.

Default settings (FlashAttention, `torch.compile`):

| Model | GPUs | Layout | Flags | Generation | Peak | vs Diffusers |
| --- | --- | --- | --- | --- | --- | --- |
| Lite | 1 | — | — | 104.0 ± 0.0 s | 64.1 GiB | 53.0 / 45.4 / 44.9 dB |
| Lite | 4 | `--usp 4` | — | 31.2 ± 0.0 s | 64.1 GiB | 52.2 / 45.3 / 45.2 dB |
| Pro | 8 | `--usp 8` | `--enable-layerwise-offload` | 60.0 ± 0.0 s | 64.7 GiB | 53.2 / 42.4 / 28.7 dB |

The first generation of a process also compiles: 113.2 s instead of 104.0 s
for Lite on one GPU.

Online, `/v1/videos/sync` with the three serve commands above (default
settings), first request after startup: Lite on one GPU 117 s, Lite `--usp 4`
50 s, Pro `--usp 8 --enable-layerwise-offload` 100 s (the host's compile cache
was warm). Each returned an H.264/AAC MP4 of 300 frames at 25 fps; `fps=24`
returned 400.

In these historical runs, TP, FlashAttention and `torch.compile` changed the order
of floating-point sums, so their output rounded differently from Diffusers; the
difference grows over the chunks because each chunk is conditioned on the
previous ones, more so on Pro (28.7 dB by the third chunk, where the head pose
visibly differs from the Diffusers video). VAE tiling
changes only the decode.

What "identical" covers:

- The same host. The speech decoding and feature extraction and the encoders
  built on the CPU round differently on another CPU: on an Intel Xeon 8462Y+
  host, Diffusers' own output differs from its output on the AMD host
  (52.2 / 45.4 / 48.3 dB, same waveform), while an earlier revision of vLLM-Omni on that host matched
  Diffusers on that host bit for bit.
- Ulysses without padding. The three resolution buckets give packed visual
  sequences (55,104 tokens at 512x768 and 768x512, 36,736 at 512x512) that
  split evenly at `--usp` 2, 4 and 8. A custom `height`/`width` can need
  padding; its mask moves SDPA to another kernel, so the output rounds
  differently from one GPU (528x528 at `--usp 4`: 47.5 / 36.3 / 27.6 dB). With
  FlashAttention the masked and unmasked paths agree: 528x528 at `--usp 4`
  matches one GPU bit for bit.

## Notes

- Memory usage: after loading, the speech/text encoder (Qwen2.5-Omni Thinker,
  bf16) holds 16.6 GB and the Lite DiT 4.7 GB. The Pro DiT holds more than 43 GB
  (26.6 GB per rank at TP 2). Decoding one 5 s chunk at 512x768 needs about
  36 GB more, plus cuDNN workspace. Resident Pro therefore does not fit one
  80 GB GPU; `--enable-layerwise-offload` streams the DiT blocks from host
  memory and keeps the output identical.
- `--enable-cpu-offload` swaps the DiT and the encoders, but the DiT stays on
  the GPU during the VAE decode. On Pro the decode then runs short of memory:
  cuDNN cannot allocate its preferred workspace and falls back to other
  convolution algorithms, which still writes a complete video but moves it by
  1-2/255 (62 dB). Prefer layerwise offload for Pro.
- `--vae-use-tiling` decodes in spatial tiles: the Lite peak drops from
  64.1 GiB to 30.3 GiB, and the output changes (about 40 dB, see the table).
- Multi-GPU decode: under any parallel layout the 5 s chunks are decoded on
  different ranks (chunk k on rank k mod N) at the same time and sent to
  rank 0, which returns the video. The frames travel from host memory over
  the CPU (gloo) group, so the transfer needs no GPU memory. A decode failure
  on any rank (for example out of memory) fails the request on every rank.
- Lite has 28 attention heads: Ulysses and tensor-parallel degrees must divide
  28 (1, 2, 4); Pro has 32 (up to 8).
- Known limitations:
    - Ring and all-gather sequence parallelism, CFG-Parallel, pipeline
      parallelism, text encoder tensor parallelism, HSDP, VAE patch
      parallelism, cache backends (TeaCache, Cache-DiT), quantization and
      LoRA are rejected at startup.
    - Resident Pro completed with TP 2 at 77.5 GiB per rank (peak reserved), with allocator retries. With `--usp 2` and no offload, the VAE decode ran out of memory and the error reached both ranks. For Pro, prefer `--enable-layerwise-offload`. The separate one-shot `--enable-cpu-offload` run took 760.5 s at 78.0 GiB and reached 62.2 dB in each chunk.
    - Under Ulysses, a custom `height`/`width` that needs sequence padding
      requires an attention backend that takes a mask (SDPA, FlashAttention);
      `SAGE_ATTN` and `SAGE_ATTN_3` fail there.
    - One request per generation call.

## Supported features

| Feature | Status | Guide |
| --- | --- | --- |
| Speech-to-video, offline and `/v1/videos` | Supported (validated on H100) | — |
| Ulysses sequence parallel (`--usp`) | Supported at the standard buckets with eager SDPA. See padding caveat above | [Sequence parallel](../../docs/user_guide/diffusion/parallelism/sequence_parallel.md) |
| Tensor parallelism | Supported (sharded DiT, see measurements) | [Tensor parallel](../../docs/user_guide/diffusion/parallelism/tensor_parallel.md) |
| Layerwise offload (`--enable-layerwise-offload`) | Supported (bit-identical on the bit-exact path); required for Pro on one GPU | — |
| CPU offload (`--enable-cpu-offload`) | Supported (Lite identical; Pro 62 dB, see Notes) | — |
| Ring / all-gather sequence parallel | Not supported (rejected at startup) | — |
| CFG-Parallel | Unsupported (base guidance runs sequentially) | — |
| Pipeline parallel, text encoder TP | Not supported (rejected at startup) | — |
| HSDP, VAE patch parallel | Not supported (rejected at startup) | — |
| TeaCache, Cache-DiT, quantization, LoRA | Not supported (rejected at startup) | — |
