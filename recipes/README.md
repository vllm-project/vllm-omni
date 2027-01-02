# Community Recipes

This directory contains community-maintained recipes for answering a
practical user question:

> How do I run model X on hardware Y for task Z?

Add recipes for this repository under this in-repo `recipes/` directory. To
keep naming and layout consistent, organize recipes by model vendor in a way
that is aligned with
[`vllm-project/recipes`](https://github.com/vllm-project/recipes), but treat
that external repository as a reference for structure rather than the place to
add files for this repo. Use one Markdown file per model and hardware profile,
named `<model>-<hardware>.md`.

Structured sources under `recipes/models/` declare a per-variant minimum
device memory. [`docs/models/memory_tiers.md`](../docs/models/memory_tiers.md)
renders those minimums by consumer tier, and `vllm-omni doctor` reads the same
index to report which variants fit the machine it runs on. Regenerate both with
`python tools/gen_memory_tiers.py` after editing a structured source; the
`--check` flag fails when either artifact is out of date.

> **Note:** The vLLM-Omni TTS recipes (12 models across 8 providers) are also
> published on the rendered recipes site at
> [recipes.vllm.ai](https://recipes.vllm.ai) (see
> [vllm-project/recipes#554](https://github.com/vllm-project/recipes/pull/554)).
> Individual pages resolve at `https://recipes.vllm.ai/<provider>/<model-id>`,
> e.g. [`bosonai/higgs-audio-v3-tts-4b`](https://recipes.vllm.ai/bosonai/higgs-audio-v3-tts-4b).

The `Recipe` column in the Supported Models documentation links to the
published recipe when available and otherwise to the corresponding recipe in
this directory. The recipe files remain the source of truth for commands and
validation details.

This source checkout targets final vLLM 0.34.0. Use the matching runtime in
[the installation guide](../docs/getting_started/installation/README.md).
Recipes explicitly pinned to an older Omni release, commit, external PR or
container retain their historical runtime. Their measured hardware and quality
results do not establish acceptance for this checkout. Source installs must not
combine current Omni with an older vLLM wheel; ROCm, XPU and NPU qualification
limits are recorded in the installation guide.

Example layout:

```text
recipes/
  lerobot/
    Pi0.md
    Pi05.md
  Qwen/
    Qwen3-Omni-H100.md
    Qwen3-TTS-A100.md
  Tencent/
    Covo-Audio-Chat-L40S.md
```

## FastH3

Use the [FastH3 family guide](./FastVideo/README.md) to choose a release,
or go directly to [FastH3 RefOmni Single Card](<./FastVideo/FastH3 RefOmni Single Card.md>)
for RTX 4090, RTX 5090, DGX Spark, and RTX PRO 6000 Blackwell.

## MAGI-2

Choose the recipe that matches your checkpoint.

| Checkpoint | Pipeline | Guides |
| --- | --- | --- |
| [`sand-ai/MAGI-2`](./SandAI/MAGI-2/README.md) | `Magi2VideoPipeline` | [Recommended NVIDIA setup](./SandAI/MAGI-2/MAGI-2-CUDA.md#recommended-setup) · [Requests](./SandAI/MAGI-2/MAGI-2-requests.md) · [All hardware](./SandAI/MAGI-2/README.md) |
| [`sand-ai/MAGI-2-preview`](./SandAI/MAGI-2-preview/README.md) | `Magi2Pipeline` | [NVIDIA L20X](./SandAI/MAGI-2-preview/MAGI-2-preview-L20X.md) · [NPU](./SandAI/MAGI-2-preview/MAGI-2-preview-NPU.md) |

### Open the interactive recipe

Open [vLLM Recipes](https://recipes.vllm.ai/) and search for `sand-ai/MAGI-2`.
Select **Hardware** and **Request Mode** to generate the server and client
commands. For NVIDIA GPUs, the Docker tab uses `vllm/vllm-omni:magi-2`.

To preview the [recipe YAML](./models/sand-ai/MAGI-2.yaml) locally, follow
the [renderer instructions](https://github.com/vllm-project/recipes/blob/main/CONTRIBUTING.md#quick-start).
Point `sources.local.yaml` at this repository’s `recipes/` directory,
run `pnpm dev` in the renderer and open the `/sand-ai/MAGI-2` path on
the local URL printed in the terminal.

## Available Recipes

| Recipe | Task | Hardware |
| -------- | ------ | ---------- |
| [`Skywork/Matrix-Game-4.0.md`](./Skywork/Matrix-Game-4.0.md) | Experimental Castle, Egypt and Racing geometry-to-video with serial chunk requests | Single CUDA GPU; measured on 1x RTX PRO 5000 72GB |
| [ACE-Music-V1-Flash](https://github.com/vllm-project/vllm-omni/blob/main/recipes/ACE-Music/ACE-Music-V1-Flash-CUDA.md) | Streaming text-to-music | 1x 96 GB-class NVIDIA GPU (configuration target) |
| [`ACVLab/ABot-World.md`](./ACVLab/ABot-World.md) | Offline, typed realtime, and stepwise generation | 1x NVIDIA H200 (measured) / 1x AMD MI300X/MI325X (Iris) |
| [`AURA/AURA_v2-H200.md`](./AURA/AURA_v2-H200.md) | Full-duplex speech + video assistant (Realtime, tool calls) | 1x or 2x H200 141GB |
| [`Baidu/ERNIE-Image.md`](./Baidu/ERNIE-Image.md) | Text-to-image online serving (ERNIE-Image 8B) | 1x or 2x RTX 4090 24GB |
| [`Bagel/BAGEL-7B-MoT.md`](./Bagel/BAGEL-7B-MoT.md) | Text-to-image with shared online/offline examples | 1x A100 80GB / 2x CUDA GPUs |
| [`black-forest-labs/FLUX.1-schnell.md`](./black-forest-labs/FLUX.1-schnell.md) | Offline text-to-image generation with CPU offload | 1x NVIDIA GeForce RTX 5090 32GB |
| [`black-forest-labs/FLUX.2-klein.md`](./black-forest-labs/FLUX.2-klein.md) | Offline image editing (FLUX.2-klein-4B) | 1x Intel Arc Pro B70 32GB |
| [`Boogu/Boogu-Image.md`](./Boogu/Boogu-Image.md) | Text-to-image online serving (Boogu-Image-0.1-Base / Turbo) | 1x A100/H100 40GB+ / 1x Atlas 910B3 64GB (Turbo) |
| [`BosonAI/Higgs-Audio-V3-TTS.md`](./BosonAI/Higgs-Audio-V3-TTS.md) | Online + offline multilingual TTS with voice cloning | 1x H100 80GB |
| [`BreezeBlue/Breeze-TTS-2.md`](./BreezeBlue/Breeze-TTS-2.md) | Online + offline TTS (plain / voice design / voice clone / voice direction, streaming PCM) | 1x NVIDIA L20 48GB |
| [`ByteDance/Lance.md`](./ByteDance/Lance.md) | Unified AR+diffusion: text/img/video gen + understanding (Lance 3B) | 1x B300 / A100 80GB |
| [`circlestone-labs/Anima.md`](./circlestone-labs/Anima.md) | Native single-file text-to-image serving | 1x AMD MI300X |
| [`depth-anything/Depth-Anything-3-B300.md`](./depth-anything/Depth-Anything-3-B300.md) | Multi-view depth and camera (intrinsics, extrinsics) estimation for video frames | 1x B300 288GB |
| [`depth-anything/Video-Depth-Anything-H200.md`](./depth-anything/Video-Depth-Anything-H200.md) | Temporally consistent video depth estimation (relative and metric) | 1x H200 141GB |
| [`Dexmal/DM1-Flash-H200.md`](./Dexmal/DM1-Flash-H200.md) | PiperX dual-arm action prediction over OpenPI | 1x H200 141GB |
| [`Efficient-Large-Model/Open-H3-Regenerate-2K-IC-B300.md`](./Efficient-Large-Model/Open-H3-Regenerate-2K-IC-B300.md) | Refine a 768p draft to UHD with its AAC soundtrack | 1x B300 |
| [`Efficient-Large-Model/Open-H3-Regenerate-2K-H200.md`](./Efficient-Large-Model/Open-H3-Regenerate-2K-H200.md) | Regenerate a 768P MiniMax-H3 draft at 2560x1440 (Open-H3-Regenerate-2K) | 2x H200 141GB |
| [`FastVideo/FastH3.md`](./FastVideo/FastH3.md) | FastH3 four-step Preview V1 T2VA adapter | CUDA with a compatible dense or VSA attention backend |
| [`FastVideo/FastH3-V2.md`](./FastVideo/FastH3-V2.md) | FastH3 V2 eight-step T2VA checkpoint | CUDA with FastVideo tile64 or FlashInfer on SM120/SM121; full-model qualification pending |
| [`FastVideo/FastH3-Omni.md`](./FastVideo/FastH3-Omni.md) | FastH3 Omni eight-step Ref2VA, multi-GPU serving | Shared eight-GPU profile; PRO 5000 baseline in recipe |
| [FastH3 RefOmni Single Card](<./FastVideo/FastH3 RefOmni Single Card.md>) | Single-card installation, serving, and generation guide | RTX 4090 / 5090 / DGX Spark / RTX PRO 6000 Blackwell |
| [`facebook/SAM3.1-H200.md`](./facebook/SAM3.1-H200.md) | Promptable image segmentation (text and exemplar boxes) | 1x H200 141GB |
| [`facebook/SAM3-Video-H200.md`](./facebook/SAM3-Video-H200.md) | Video concept segmentation and tracking (text prompts) | 1x H200 141GB |
| [`facebook/SAM-3D-Body-B300.md`](./facebook/SAM-3D-Body-B300.md) | 3D human bodies (keypoints, MHR rig parameters, meshes) from person boxes in a video | 1x B300 |
| [`fishaudio/Drama-3.md`](./fishaudio/Drama-3.md) | Historical online TTS results | 1x H200 141GB / 2x Ascend 910B 64GB |
| [`FunAudioLLM/CosyVoice3-Ascend950PR.md`](./FunAudioLLM/CosyVoice3-Ascend950PR.md) | Online zero-shot voice cloning with WAV and streaming PCM | 1x Ascend 950PR |
| [`fishaudio/Fish-Speech-S2-Pro.md`](./fishaudio/Fish-Speech-S2-Pro.md) | Online serving for TTS | 1x A800 80GB |
| [`Google/Magenta-RealTime-3.md`](./Google/Magenta-RealTime-3.md) | Full-duplex 48 kHz stereo music accompaniment | 1x RTX PRO 6000 Blackwell 96GB |
| [`Helios/Helios.md`](./Helios/Helios.md) | Text-to-video, image-to-video, and video-to-video generation | 1x NVIDIA H20 |
| [`GensPI/Vidu-S3-A800.md`](./GensPI/Vidu-S3-A800.md) | Realtime WebSocket streaming for Avatar Mini and Editing Mini | 1x NVIDIA A800 80GB PCIe |
| [`GensPI/Vidu-S3-AMD.md`](./GensPI/Vidu-S3-AMD.md) | Offline Avatar and Editing, Mini INT8 | 1x AMD Instinct MI325X 256 GiB |
| [`GensPI/Vidu-S3-Ascend.md`](./GensPI/Vidu-S3-Ascend.md) | Offline Avatar and Editing, Mini INT8 and Pro W4A8 | 4x Ascend 910B4 32 GiB (Mini Ulysses, Pro TP4) |
| [`GensPI/Vidu-S3-B200.md`](./GensPI/Vidu-S3-B200.md) | Offline Avatar and Editing, Mini INT8 and Pro W4A8 | 1x NVIDIA B200 180 GiB (Mini) / 4x NVIDIA B200 (Mini CP4, Pro TP4) |
| [`GensPI/Vidu-S3-H200.md`](./GensPI/Vidu-S3-H200.md) | Realtime WebSocket streaming for Avatar Mini and Editing Mini | 1x NVIDIA H200 |
| [`GensPI/Vidu-S3-NPU-950DT.md`](./GensPI/Vidu-S3-NPU-950DT.md) | WebSocket streaming for Avatar and Editing, Mini INT8 and Pro W4A8 | 1x Ascend 950DT (Mini) / 4x Ascend 950DT (Pro TP4) |
| [`GensPI/Vidu-S3-RTX-4090.md`](./GensPI/Vidu-S3-RTX-4090.md) | Offline Avatar and Editing, Mini INT8 (TE on CPU vs `cuda:1`) | 1x or 2x RTX 4090 24GB (SM89) |
| [`GensPI/Vidu-S3-RTX-5090.md`](./GensPI/Vidu-S3-RTX-5090.md) | Offline Avatar (audio-driven talking head) and Editing (reference-guided video editing), Mini INT8 and Pro W4A8 | 1x RTX 5090 32GB (Mini) / 2x or 4x RTX 5090 (Mini CP, Pro TP4) |
| [`GensPI/Vidu-S3-RTX-PRO-6000.md`](./GensPI/Vidu-S3-RTX-PRO-6000.md) | Offline Avatar and Editing, Mini INT8 | 1x RTX PRO 6000 Blackwell Server Edition 96GB |
| [`Gradium/Phonon-31M-EN-RTX3090.md`](./Gradium/Phonon-31M-EN-RTX3090.md) | English default-voice streaming TTS, B=1, TP=1 | 1x RTX 3090 24GB |
| [`HiDream-ai/HiDream-O1-Image.md`](./HiDream-ai/HiDream-O1-Image.md) | Text-to-image with shared offline example | 1x or 2x H100 80GB |
| [`higurashi-ai/Haru-4B-H200.md`](./higurashi-ai/Haru-4B-H200.md) | Live full-duplex spoken dialogue over `/v1/realtime?duplex=1` (character card + voice reference) | 1x NVIDIA H200 141GB |
| [`inclusionAI/Invoker-Render-H200.md`](./inclusionAI/Invoker-Render-H200.md) | Proxy-to-video rendering offline, over HTTP and over WebSocket | 4x NVIDIA H200 141GB |
| [`inclusionAI/Ming-3.0-audio-flash.md`](./inclusionAI/Ming-3.0-audio-flash.md) | Online multilingual ASR and speech QA with optional 44.1 kHz speech output | 4x 80GB GPU / 2x H200 141GB |
| [`inclusionAI/Ming-flash-omni-2.0.md`](./inclusionAI/Ming-flash-omni-2.0.md) | Online serving for multimodal chat + standalone TTS | 4x H100 / 1x H100 80GB |
| [`inclusionAI/Ming-omni-tts.md`](./inclusionAI/Ming-omni-tts.md) | Offline + online dense Ming TTS/audio generation | 1x H100 80GB / 1x AMD MI300X (ROCm 7.2) |
| [`k2-fsa/OmniVoice.md`](./k2-fsa/OmniVoice.md) | Offline and online multilingual text-to-speech | 1x AMD MI300X (ROCm 7.2) |
| [`lerobot/Pi0.md`](./lerobot/Pi0.md) | Online OpenPI serving for the π0 vision-language-action policy | 1x H200 141GB |
| [`lerobot/Pi05-AMD.md`](./lerobot/Pi05-AMD.md) | Online OpenPI serving for the π0.5 vision-language-action policy | 1x AMD Instinct MI325X 256 GiB |
| [`lerobot/Pi05.md`](./lerobot/Pi05.md) | Online OpenPI serving for the π0.5 vision-language-action policy | 1x H100 80GB |
| [`IFM/FastPAN2-B300.md`](./IFM/FastPAN2-B300.md) | FastPAN2 8-step text-to-video and image-to-video with VSA2 sparse attention, offline and `/v1/videos` | 1x NVIDIA B300 288GB |
| [`IFM/PAN2.md`](./IFM/PAN2.md) | PAN 2 text-to-video and image-to-video, offline and `/v1/videos` | 1x, 4x, or 8x GPUs with 141 GB or more (H200, B200, B300) |
| [`IndexTeam/IndexTTS-2.md`](./IndexTeam/IndexTTS-2.md) | Online serving for voice-cloned TTS with optional emotion control | 1x L4 24GB or larger CUDA GPU |
| [`IndexTeam/IndexTTS-2_5.md`](./IndexTeam/IndexTTS-2_5.md) | Online + offline multilingual voice-cloned TTS with native speed and emotion control | 1x NVIDIA H20 96GB |
| [`InternLM/Sage-Interaction.md`](./InternLM/Sage-Interaction.md) | Live full-duplex spoken dialogue with native `<\|delegate\|>` tool handoff over `/v1/realtime?duplex=1` | 1x NVIDIA RTX 6000D 85GB (or 80GB+ CUDA GPU) |
| [`Kyutai/AURA-1.3B.md`](./Kyutai/AURA-1.3B.md) | Speech-driven talking-head video from one portrait, generated chunk by chunk | 1x H100 80GB |
| [`Microsoft/VibeVoice-1.5B-H100.md`](./Microsoft/VibeVoice-1.5B-H100.md) | Offline single-speaker TTS with optional voice clone (eager) | 1x H100 80GB |
| [`MiniMaxAI/MiniMax-H3.md`](./MiniMaxAI/MiniMax-H3.md) | T2VA, FL2VA, image+audio Ref2VA, and multi-video Ref2VA serving | 1x GPU with CPU offload / 4x B300 |
| [`MiniMaxAI/MiniMax-H3-Image-AMD.md`](./MiniMaxAI/MiniMax-H3-Image-AMD.md) | Six-step text-to-image and image editing HTTP serving | 1x–8x AMD Instinct MI325X or MI350X (measured) |
| [`MiniMaxAI/MiniMax-H3-Spark-GB10.md`](./MiniMaxAI/MiniMax-H3-Spark-GB10.md) | MiniMax H3 T2VA and Ref2VA on DGX Spark | 1x or 2x DGX Spark (GB10) |
| [`MiniMaxAI/MiniMax-H3-MUSA.md`](./MiniMaxAI/MiniMax-H3-MUSA.md) | MiniMax H3 T2VA, FL2VA, and Ref2VA on MUSA | 4x MTT S5000 (TP4 Ref2VA profile) |
| [`MiniMaxAI/MiniMax-H3-Image-4090.md`](./MiniMaxAI/MiniMax-H3-Image-4090.md) | MiniMax-H3-Image text-to-image serving with layerwise offload | 1x RTX 4090 24GB (community deployment) |
| [`MiniMaxAI/MiniMax-H3-Image-H200.md`](./MiniMaxAI/MiniMax-H3-Image-H200.md) | MiniMax-H3-Image text-to-image and reference editing | 1x (offload), 2x or 4x H200 141GB (measured) |
| [`MiniMaxAI/MiniMax-H3-Image-H100.md`](./MiniMaxAI/MiniMax-H3-Image-H100.md) | MiniMax-H3-Image text-to-image and reference editing | 1x or 2x with DLO, 4x H100 80GB (configuration-only) |
| [`MiniMaxAI/MiniMax-H3-Image-RTX3090.md`](./MiniMaxAI/MiniMax-H3-Image-RTX3090.md) | Native 2048x2048 six-step text-to-image with CPU offload | 2x RTX 3090 24 GiB with NVLink (historical measurements; rebased service smoke passed) |
| [`MiniMaxAI/MiniMax-H3-Image-B200.md`](./MiniMaxAI/MiniMax-H3-Image-B200.md) | MiniMax-H3-Image text-to-image and reference editing | 1x, 2x or 4x B200 180GB (configuration-only) |
| [`MiniMaxAI/MiniMax-H3-Image-B300.md`](./MiniMaxAI/MiniMax-H3-Image-B300.md) | MiniMax-H3-Image text-to-image and reference editing | 1x, 2x or 4x B300 288GB (configuration-only) |
| [`MiniMaxAI/MiniMax-H3-Image-RTX-PRO-6000.md`](./MiniMaxAI/MiniMax-H3-Image-RTX-PRO-6000.md) | MiniMax-H3-Image text-to-image and reference editing | 1x (offload), 2x or 4x RTX PRO 6000 Blackwell 96GB (measured) |
| [`MiniMaxAI/MiniMax-H3-Image-XPU.md`](./MiniMaxAI/MiniMax-H3-Image-XPU.md) | MiniMax-H3-Image text-to-image and reference editing on XPU | 1x or 2x with DLO, 4x Intel Arc Pro B70 32GB (measured) |
| [`MiniMaxAI/MiniMax-H3-Image-NPU.md`](./MiniMaxAI/MiniMax-H3-Image-NPU.md) | MiniMax-H3-Image text-to-image and reference editing on Ascend | 1x or 8x Atlas 800T A3 / Atlas 800I A2 / Atlas 350 |
| [`NetEase-Youdao/Confucius4-TTS-H200.md`](./NetEase-Youdao/Confucius4-TTS-H200.md) | Online + offline multilingual voice-cloned TTS | 1x NVIDIA H200 141GB |
| [`krea/Krea-2.md`](./krea/Krea-2.md) | Text-to-image (Turbo + Raw), offline + online, with LoRA | 1x H100 80GB / 1x Intel Arc Pro B70 32GB |
| [`Kandinsky/Kandinsky6-TI2VA.md`](./Kandinsky/Kandinsky6-TI2VA.md) | Text/image-to-video-and-audio, offline and `/v1/videos` | 1x H100 80GB with CPU offload; 2x H100 for parallel modes |
| [`LTX/LTX-2.md`](./LTX/LTX-2.md) | LTX-2/LTX-2.3 text-to-video and image-to-video with synchronized audio | H200 141GB / 96GB-class GPU / 1x Intel Arc Pro B70 32GB |
| [`LTX/LTX-2.5.md`](./LTX/LTX-2.5.md) | LTX-2.5-Diffusers: Full/SFT one-stage and distilled two-stage T2V/I2V with synchronized audio | NVIDIA B300; cuDNN-qualified / 1x Intel Arc Pro B70 32GB |
| [`m-a-p/SheetSage2-H200.md`](./m-a-p/SheetSage2-H200.md) | Official audio-to-score preprocessing and YuE2 request export | 1x H200 141GB |
| [`m-a-p/YuE2-3B.md`](./m-a-p/YuE2-3B.md) | Offline and online text-to-music with optional ABC score | 1x RTX 4090 24GB |
| [`MammothModa2/MammothModa2.md`](./MammothModa2/MammothModa2.md) | Preview and Dev text-to-image (AR → DiT); Dev text/image understanding | Preview: 1x L40S 48GB / 1x ≥40GB GPU; Dev: 1x NVIDIA GPU with sufficient cache headroom |
| [`MammothModa2/MammothModa2-NPU.md`](./MammothModa2/MammothModa2-NPU.md) | Preview offline text-to-image (AR to DiT), 1024x1024 smoke test | 1x Ascend 910B3 64GB |
| [`NVIDIA/Alpamayo2-Edge-H100.md`](./NVIDIA/Alpamayo2-Edge-H100.md) | Ego trajectory prediction with chain-of-thought reasoning and a navigation instruction | 1x NVIDIA H100 NVL 94GB |
| [`NVIDIA/Alpamayo2-Super-H200.md`](./NVIDIA/Alpamayo2-Super-H200.md) | Ego trajectory prediction with chain-of-thought reasoning | 1x NVIDIA H200 NVL 141GB |
| [`NVIDIA/SANA-Video-2B.md`](./NVIDIA/SANA-Video-2B.md) | Native and Diffusers-adapter 480p/720p T2V+I2V | 1x RTX 5090 32GB |
| [`meituan-longcat/LongCat-AudioDiT2-AR-2.5B-Ascend-A3.md`](./meituan-longcat/LongCat-AudioDiT2-AR-2.5B-Ascend-A3.md) | Online Chinese and English speech synthesis and reference voice cloning (DMDR and NFT) | A3 |
| [`meituan-longcat/LongCat-Video-Avatar-1.5.md`](./meituan-longcat/LongCat-Video-Avatar-1.5.md) | Audio-driven avatar video generation (AT2V / AI2V, single- and multi-speaker, AVC continuation) | 1x H100 80GB |
| [`mistralai/Voxtral-TTS.md`](./mistralai/Voxtral-TTS.md) | Online serving for TTS | 1x RTX 4090 24GB |
| [`Robbyant/LingBot-Video.md`](./Robbyant/LingBot-Video.md) | Native dense and MoE text-to-video serving | Dense: 1x L20X; MoE: 1x L20X (~67.7 GiB peak) or 1x RTX 5090 32GB with layerwise offload |
| [`Runway/Praxis-1.md`](./Runway/Praxis-1.md) | Closed-loop video/action robot policy (DROID single arm, YAM two arms): offline, OpenPI and Positronic serving | 1x NVIDIA H100 80GB |
| [`SandAI/MAGI-2/MAGI-2-CUDA.md`](./SandAI/MAGI-2/MAGI-2-CUDA.md) | MAGI-2 serving configurations and latency by request type | 8x H100, H200, RTX PRO 6000 Blackwell Server Edition, B200 or B300 |
| [`SandAI/MAGI-2/MAGI-2-B300.md`](./SandAI/MAGI-2/MAGI-2-B300.md) | MAGI-2 online serving and offline generation | 8x NVIDIA B300, native BF16 and Ulysses 8 |
| [`SandAI/MAGI-2/MAGI-2-ROCm.md`](./SandAI/MAGI-2/MAGI-2-ROCm.md) | MAGI-2 online serving with AITER attention and Triton kernels | 8x AMD Instinct MI325X, native BF16 and Ulysses 8 |
| [`SandAI/MAGI-2/MAGI-2-MUSA-MTTS5000.md`](./SandAI/MAGI-2/MAGI-2-MUSA-MTTS5000.md) | MAGI-2 BF16, W8A8-FP8 (Block-128) and W4A16 checkpoints on Moore Threads MUSA | MTT S5000 |
| [`SandAI/MAGI-2/MAGI-2-NPU.md`](./SandAI/MAGI-2/MAGI-2-NPU.md) | MAGI-2 online serving for builds with `Magi2BasePipeline` | 8x Ascend 950DT |
| [`SandAI/MAGI-2/MAGI-2-XPU.md`](./SandAI/MAGI-2/MAGI-2-XPU.md) | MAGI-2 T2VA with BF16 offload or online MXFP8 experts | 8x Intel® GPU D-series, 160 GB each |
| [`SandAI/MAGI-2-preview/MAGI-2-preview-L20X.md`](./SandAI/MAGI-2-preview/MAGI-2-preview-L20X.md) | Native Preview-stage text/image-to-video-and-audio generation | 1x/4x NVIDIA L20X 140 GiB qualified |
| [`SandAI/MAGI-2-preview/MAGI-2-preview-NPU.md`](./SandAI/MAGI-2-preview/MAGI-2-preview-NPU.md) | Online Preview-stage T2VA at 272p | 4x NPU, 112 GiB each; TP1/SP4 eager |
| [`Robbyant/LingBot-World-2.0.md`](./Robbyant/LingBot-World-2.0.md) | Offline and streaming interactive world generation | 1x H200/B200 or 2x B200 for TP=2 |
| [`TaoLiveAIGC/TaoMate-H3.md`](./TaoLiveAIGC/TaoMate-H3.md) | Realtime streaming presenter: MiniMax-H3 + TaoMate LoRA on the AR-Diffusion runtime | 2x H200-class FP8 (USP2) or 4x BF16 (USP4) |
| [`TaoLiveAIGC/TaoMate-R1.md`](./TaoLiveAIGC/TaoMate-R1.md) | Reference-conditioned realtime streaming: MiniMax-H3 Ref2VA + TaoMate-R1 opening/continuation LoRA banks on the AR-Diffusion runtime | 4x 96 GB FP8 (USP4) |
| [`cosmos3/Cosmos3-Nano.md`](./cosmos3/Cosmos3-Nano.md) | Text-to-image, text-to-video, image-to-video, video-to-video generation, text to video with sound, action policy | 1x H200 141GB / B300 |
| [`cosmos3/Cosmos3-Nano-Sim-Bimanual.md`](./cosmos3/Cosmos3-Nano-Sim-Bimanual.md) | Action- and camera-conditioned video generation with offline and typed tick requests | 1x CUDA GPU |
| [`cosmos3/Cosmos3-Nano-Sim-Transfer-GB200.md`](./cosmos3/Cosmos3-Nano-Sim-Transfer-GB200.md) | Offline control-video-conditioned generation (edge, blur, depth, segmentation) | 1x GB200 |
| [`cosmos3/Cosmos3-Nano-Sim-Auto.md`](./cosmos3/Cosmos3-Nano-Sim-Auto.md) | Causal rolling multiview RGB WSM transfer and joint RGB + LiDAR rollouts | 4x GB200 (TP4 or Ulysses 4), reference parity pending |
| [`cosmos3/Cosmos3-Edge.md`](./cosmos3/Cosmos3-Edge.md) | T2I / T2V / I2V + action (Physical-AI) generation on the Nemotron-based Edge transformer | 1x GPU (~8 GiB) |
| [`cosmos3/Cosmos3-Super.md`](./cosmos3/Cosmos3-Super.md) | 64B T2I / T2V / I2V / V2V generation (+ optional audio) / Action policy | 8x H200/H100/A100 / 2x H200 / B300 |
| [`cosmos3/Cosmos3-Nano-Transfer-Auto-GB200.md`](./cosmos3/Cosmos3-Nano-Transfer-Auto-GB200.md) | Up-to-11-camera AV video generation (T2V / I2V / WSM transfer / view completion), optional joint numeric LiDAR | 1x / 2x (CFG) GB200 186GB, strict Ulysses CP; TP/HSDP configuration-only |
| [`OpenBMB/MiniCPM-o-4_5-NPU-950DT.md`](./OpenBMB/MiniCPM-o-4_5-NPU-950DT.md) | MiniCPM-o 4.5 text and speech chat and native duplex serving | 1x Ascend 950DT (A5) |
| [`OpenBMB/MiniCPM-o-4_5.md`](./OpenBMB/MiniCPM-o-4_5.md) | Online full-duplex serving and offline inference for omni multimodal chat (text / image / audio / video → text + 24 kHz speech) | 2x A100/H100 80GB / 3x mid-tier GPU / 8x RTX 4090 24GB |
| [`OpenBMB/MiniCPM-o-5_5-H100.md`](./OpenBMB/MiniCPM-o-5_5-H100.md) | Realtime duplex with text or speech output | 2x NVIDIA H100 80GB |
| [`OpenBMB/MiniCPM-o-5_5-A100.md`](./OpenBMB/MiniCPM-o-5_5-A100.md) | Realtime duplex with text or speech output | 2x NVIDIA A100 80GB |
| [`OpenBMB/MiniCPM-o-5_5-910B2.md`](./OpenBMB/MiniCPM-o-5_5-910B2.md) | Realtime duplex with text and speech output | 2x Ascend 910B2 |
| [`OpenBMB/MiniCPM-o-5_5-950DT.md`](./OpenBMB/MiniCPM-o-5_5-950DT.md) | Realtime duplex with text and speech output | 1x Ascend 950DT |
| [`OpenBMB/MiniCPM-o-5_5-RTX-PRO-6000.md`](./OpenBMB/MiniCPM-o-5_5-RTX-PRO-6000.md) | Realtime duplex with text and speech output | 1x NVIDIA RTX PRO 6000 96GB |
| [`OpenBMB/VoxCPM2.md`](./OpenBMB/VoxCPM2.md) | Online + offline TTS with native AR pipeline (48 kHz, 30+ languages) | 1x RTX 4090 24GB / 1x Ascend 910B3 64GB |
| [`OpenMOSS/MOSS-TTS.md`](./OpenMOSS/MOSS-TTS.md) | Online + offline multilingual TTS (MOSS-TTS family, 8B) | 1x H100 80GB |
| [`OpenMOSS/MOSS-TTS-Realtime-RTX5060Ti-16GB.md`](./OpenMOSS/MOSS-TTS-Realtime-RTX5060Ti-16GB.md) | Streaming voice-cloned TTS baseline | 1x RTX 5060 Ti 16GB |
| [`OpenMOSS/MOSS-TTS-Nano-NPU.md`](./OpenMOSS/MOSS-TTS-Nano-NPU.md) | Online multilingual voice-cloned TTS | 1x Ascend 910B3 64GB |
| [`Physis-AI/CausVid-Wan.md`](./Physis-AI/CausVid-Wan.md) | Experimental offline Noisy PP / Chunk PP on CausVid Wan 2.1 1.3B | Multi-GPU CUDA (SF: S=1; Latest-KV: S=D+1) |
| [`Physis-AI/Physis-Same-Step.md`](./Physis-AI/Physis-Same-Step.md) | Experimental Same-Step video on five Physis checkpoints | Multi-GPU CUDA |
| [`PrunaAI/P-Image-OSS-H100.md`](./PrunaAI/P-Image-OSS-H100.md) | Eight-step 8 MP text-to-image serving | 1x H100 80GB (measured) |
| [`NVIDIA/Nemotron-Labs-Audex.md`](./NVIDIA/Nemotron-Labs-Audex.md) | TTS / text-to-audio / audio understanding / cascaded S2S (Audex 2B + 30B-A3B) | 1x H100 80GB |
| [`NVIDIA/NemotronLabs-VoiceChat.md`](./NVIDIA/NemotronLabs-VoiceChat.md) | Offline speech-to-speech voice chat (11B, frame-locked 12.5 Hz, 3-stage thinker/talker/code2wav) | 1x H100 80GB |
| [`NVIDIA/PersonaPlex-RTX5080-Laptop-16GB.md`](./NVIDIA/PersonaPlex-RTX5080-Laptop-16GB.md) | Live full-duplex speech-to-speech with per-session voice and persona, Stage 0 in FP8 | 1x RTX 5080 Laptop 16GB |
| [`NVIDIA/SANA-WM.md`](./NVIDIA/SANA-WM.md) | First-frame image-to-video serving with camera control | 1x 24GB+ CUDA GPU; ~40GB disk |
| [`Qwen/Qwen-Image.md`](./Qwen/Qwen-Image.md) | Text-to-image serving with step-wise continuous batching replay and ModelOpt mixed FP8/NVFP4; offline text-to-image on XPU | 1x A100 80GB / 2x B200 / 1x Intel Arc Pro B70 32GB |
| [`Qwen/Qwen-Image-2.1.md`](./Qwen/Qwen-Image-2.1.md) | Text-to-image and image-conditioned generation (editing) with prefix KV cache and CUDA graph decode | 1x GPU with CPU offload / 1x H200 |
| [`Qwen/Qwen-Image-2.1-NPU.md`](./Qwen/Qwen-Image-2.1-NPU.md) | Low-latency text-to-image and image-conditioned generation (editing) serving with Ulysses sequence parallelism | 1x Ascend 910B1 64GB / up to 8x data parallel |
| [`Qwen/Qwen-Image-2.1-NPU-A3.md`](./Qwen/Qwen-Image-2.1-NPU-A3.md) | Text-to-image and multi-image edit performance on Atlas 800I A3 (TP1/TP2/SP2/SP4) | 1x Ascend A3 node (16 physical cards; 1/2/4 visible dies) |
| [`Qwen/Qwen-Image-2.1-Turbo-RTX3090.md`](./Qwen/Qwen-Image-2.1-Turbo-RTX3090.md) | Offline eight-step text-to-image with Ulysses sequence parallelism and CPU offload | 2x RTX 3090 24 GiB each, NVLink |
| [`Qwen/Qwen-Image-2512.md`](./Qwen/Qwen-Image-2512.md) | Text-to-image serving with step-wise continuous batching replay and ModelOpt FP8 / mixed FP8/NVFP4 | 1x A800 80GB / 2x B200 |
| [`Qwen/Qwen-Image-2512-NPU-A3.md`](./Qwen/Qwen-Image-2512-NPU-A3.md) | Text-to-image performance on Atlas 800I A3 at the official aspect ratios (TP1/TP2/SP2/SP4) | 1x Ascend A3 node (16 physical cards; 1/2/4 visible dies) |
| [`Qwen/Qwen-Image-Edit.md`](./Qwen/Qwen-Image-Edit.md) | Text-guided single-image editing | 1x or 2x H200 141GB |
| [`Qwen/Qwen-Image-Edit-2511-NPU-A3.md`](./Qwen/Qwen-Image-Edit-2511-NPU-A3.md) | Multi-image edit performance on Atlas 800I A3 at 1024x1024 and 2048x2048 with 1/2/3 condition images (TP1/TP2/SP2/SP4) | 1x Ascend A3 node (16 physical cards; 1/2/4 visible dies) |
| [`Qwen/Qwen3-Omni.md`](./Qwen/Qwen3-Omni.md) | Online serving for multimodal chat; offline end-to-end text-to-speech on XPU | 1x A100 80GB / 5x Intel Arc Pro B70 32GB |
| [`Qwen/Qwen3-Omni-NPU-950DT.md`](./Qwen/Qwen3-Omni-NPU-950DT.md) | Online text chat, speech generation and transcription | 3x Ascend 950DT (A5) 96 GiB |
| [`Qwen/Qwen3-TTS.md`](./Qwen/Qwen3-TTS.md) | Text-to-speech serving (CustomVoice / VoiceDesign / Base) | 1x H100/A100 80GB / 1x AMD MI300X |
| [`Qwen/Qwen3-TTS-RTX4070TiSUPER.md`](./Qwen/Qwen3-TTS-RTX4070TiSUPER.md) | Text-to-speech serving on a 16 GB consumer card (0.6B CustomVoice) | 1x RTX 4070 Ti SUPER 16GB |
| [`Qwen/Qwen3-TTS-Ascend910B3.md`](./Qwen/Qwen3-TTS-Ascend910B3.md) | Text-to-speech serving (1.7B CustomVoice / VoiceDesign / Base), qualified on v0.28.0 | 1x Ascend 910B3 64GB |
| [`ResembleAI/Chatterbox-H100.md`](./ResembleAI/Chatterbox-H100.md) | English text-to-speech with a built-in or reference voice: Original's H100 profile, with the upstream comparison | 1x H100 SXM, 80 GB |
| [`SenseNova/SenseNova-U1.md`](./SenseNova/SenseNova-U1.md) | Unified image generation and understanding | 1x or 2x H200 / 1x AMD MI300X |
| [`SenseNova/SenseNova-U1.5-AMD.md`](./SenseNova/SenseNova-U1.5-AMD.md) | Unified image generation and understanding, with the 8-step distilled LoRA | 1x AMD Instinct MI325X 256 GiB |
| [`SenseNova/SenseNova-U1.5.md`](./SenseNova/SenseNova-U1.5.md) | Unified image generation and understanding, with an 8-step distilled LoRA | 1x A800 80GB |
| [`StabilityAI/Stable-Audio-3-Medium.md`](./StabilityAI/Stable-Audio-3-Medium.md) | Offline + online text-to-audio diffusion (1.4B DiT, up to 380 s) | 1x RTX 4090 24GB |
| [`StabilityAI/Stable-Audio-Open.md`](./StabilityAI/Stable-Audio-Open.md) | Offline + online text-to-audio generation (Stable Audio Open) | 1x RTX 4090 24GB / 1x AMD MI300X |
| [`Tencent/AuK-H100.md`](./Tencent/AuK-H100.md) | Offline instruction-driven TTS, speech editing, enhancement and separation (AuK base and Flash) | 1x H100 80GB |
| [`Tencent/Covo-Audio-Chat.md`](./Tencent/Covo-Audio-Chat.md) | Online serving for audio chat | 1x A100 80GB |
| [`Tencent/Hy-Nomas-AMD.md`](./Tencent/Hy-Nomas-AMD.md) | BF16 text-to-video and realtime-mode streaming (below real-time speed) | 1x or 2x AMD Instinct MI325X 256 GiB |
| [`Tencent/Hy-Nomas.md`](./Tencent/Hy-Nomas.md) | Diffusers-format text-to-video, realtime interaction, and multi-turn continuation | 1x or 2x H200 141GB |
| [`Tencent/Hy-SimulMT.md`](./Tencent/Hy-SimulMT.md) | Batch Chinese and English speech translation and BF16 validation | H200-class GPU |
| [`Tencent/HunyuanImage-3.0-Instruct.md`](./Tencent/HunyuanImage-3.0-Instruct.md) | DiT-only text-to-image serving and benchmark, including ModelOpt mixed FP8/NVFP4 | 4x H100/H800 80GB / 2x B200 |
| [`Tencent/HunyuanVideo-1.5.md`](./Tencent/HunyuanVideo-1.5.md) | Offline text-to-video (HunyuanVideo-1.5 Diffusers) | 1x Intel Arc Pro B70 32GB |
| [`Tongyi-MAI/Z-Image-Turbo.md`](./Tongyi-MAI/Z-Image-Turbo.md) | Offline few-step text-to-image; online text-to-image and image-editing serving | 1x Intel Arc Pro B70 32GB / 1x RTX 5880 48GB |
| [`Wan-AI/Wan2.2-T2V.md`](./Wan-AI/Wan2.2-T2V.md) | Text-to-video serving (Wan2.2 14B) with Skip-Softmax sparse attention | 8x H20/H100/A100 / 1x datacenter Blackwell (B200/B300) / 1x Intel Arc Pro B70 32GB |
| [`Wan-AI/Wan2.2-TI2V-5B-A100.md`](./Wan-AI/Wan2.2-TI2V-5B-A100.md) | Unified 720p text-to-video and image-to-video serving (Wan2.2 5B) | 1x A100-SXM4-80GB |
| [`Wan-AI/Wan2.2-TI2V-5B-RTX-PRO-4500.md`](./Wan-AI/Wan2.2-TI2V-5B-RTX-PRO-4500.md) | Unified 720p text-to-video and image-to-video serving (Wan2.2 5B) | 1x RTX PRO 4500 Blackwell 32GB |
| [`Wan-AI/Wan2.2-I2V.md`](./Wan-AI/Wan2.2-I2V.md) | Image-to-video serving (Wan2.2 14B) | 8x Ascend NPU (A2/A3) |
| [`Wan-AI/Wan2.2-S2V.md`](./Wan-AI/Wan2.2-S2V.md) | Speech-to-video serving (Wan2.2 14B) | 2x A100/H100 80GB |
| [`Wan-AI/Wan2.1-VACE.md`](./Wan-AI/Wan2.1-VACE.md) | Unified T2V, I2V, V2LF, FLF2V, inpaint, and R2V | 1x RTX 5090 (1.3B) / 1x L40S 48GB with layerwise offload (14B) |
| [`XiaomiMiMo/MiMo-Audio.md`](./XiaomiMiMo/MiMo-Audio.md) | Offline + online omni audio (TTS, ASR, dialogue) | 1x RTX 5090 / 5090D 32GB |
| [`LiquidAI/LFM3-Audio-2B.md`](./LiquidAI/LFM3-Audio-2B.md) | ASR, audio understanding, TTS, and interleaved text/audio | 1x RTX 4090 24GB |
| [`LiquidAI/LFM3-Omni-2B.md`](./LiquidAI/LFM3-Omni-2B.md) | Multimodal understanding, TTS, and interleaved text/audio | 1x Ascend 910B1 64GB, 1x RTX 4090 24GB |
| [`StabilityAI/Stable-Diffusion-3.5.md`](./StabilityAI/Stable-Diffusion-3.5.md) | Text-to-image serving (SD 3.5-medium and SD 3.5-large) | 1x RTX A6000 48GB / 1x Intel Arc Pro B70 32GB |
| [`zai-org/GLM-TTS.md`](./zai-org/GLM-TTS.md) | Online serving for Chinese/English zero-shot voice-cloned TTS | 1x A40 48GB / 2x non-standard RTX 4090 48GB (49,140 MiB each) |
| [`GLM/GLM-Image.md`](./GLM/GLM-Image.md) | Online serving for image generation | 1x A800 80GB / 2x A800 80GB |
| [`GLM/GLM-Image-B200.md`](./GLM/GLM-Image-B200.md) | Online text-to-image generation and reference-image editing | 1x NVIDIA B200 (180 GB HBM3e) |
| [`JD/JoyAI-VL-Interaction.md`](./JD/JoyAI-VL-Interaction.md) | Real-time streaming video-language interaction (proactive speak/silence/delegate) | 1x GPU 80GB+ |
| [`JD/JoyAI-VL-Interaction-RTX-PRO-6000.md`](./JD/JoyAI-VL-Interaction-RTX-PRO-6000.md) | JoyAI-VL-Interaction visual duplex profile | 1x RTX PRO 6000 Blackwell Max-Q 96GB (measured) |
| [`Zyphra/Zonos3-Small-H100.md`](./Zyphra/Zonos3-Small-H100.md) | Streaming TTS, voice cloning, sound generation and continuation, ASR, translation, captioning and chat (requires ZONOS3-Small support) | 1x H100 80 GB (INT8 MoE) / 2x H100 80 GB (BF16) |

Keep one accelerator model or platform per recipe file. Add a separately
suffixed recipe and table row for another GPU, ROCm accelerator, or NPU.

See [TEMPLATE.md](./TEMPLATE.md) for the recommended format.
