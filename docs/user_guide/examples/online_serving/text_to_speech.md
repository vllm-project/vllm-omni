# Text-To-Speech (Online Serving)

Source <https://github.com/vllm-project/vllm-omni/tree/main/examples/online_serving/text_to_speech>.

vLLM-Omni exposes TTS models through the OpenAI-compatible
[`POST /v1/audio/speech`](https://github.com/vllm-project/vllm-omni/tree/main/docs/serving/speech_api.md) endpoint,
launched with `vllm serve <model> --omni`. Each TTS model has its own
subdirectory containing client snippets, gradio demos, and helper
scripts; this README is the single doc entry point for all of them.

For offline inference, see [`examples/offline_inference/text_to_speech`](https://github.com/vllm-project/vllm-omni/tree/main/examples/offline_inference/text_to_speech/README.md).
For the full list of supported architectures across all modalities, see
[Supported Models](https://github.com/vllm-project/vllm-omni/tree/main/docs/models/supported_models.md).

## Supported Models

| Model | HuggingFace repo | Voice cloning | Streaming | Voice presets / upload | Gradio demo |
| --- | --- | --- | --- | --- | --- |
| AuK / AuK-Flash | assembled local bundle | ✓ (`ref_audio`) | HTTP audio after full generation | — | — |
| CosyVoice3 | `FunAudioLLM/Fun-CosyVoice3-0.5B-2512` | ✓ (`ref_audio`+`ref_text`) | ✓ (PCM stream) | — | — |
| Chatterbox Original | `ResembleAI/chatterbox` | ✓ (`ref_audio`, no transcript) | ✓ (PCM / WAV + WebSocket) | built-in `default` or uploaded audio | ✓ |
| Fish Speech S2 Pro | `fishaudio/s2-pro` | ✓ (`ref_audio`+`ref_text`) | ✓ (PCM stream) | — | ✓ |
| Gepard-1.0 | `nineninesix/gepard-1.0` | — (zero-shot default voice) | ✓ (PCM / WAV stream) | `default` only | — |
| higgs-audio v2 | `bosonai/higgs-audio-v2-generation-3B-base` | ✓ (`ref_audio`+`ref_text`) | ✓ (codec_streaming) | — | — |
| GLM-TTS | `zai-org/GLM-TTS` | ✓ (`ref_audio`+`ref_text`, required) | ✓ (PCM stream) | — | ✓ |
| OmniVoice | `k2-fsa/OmniVoice` | (offline only) | — | — | — |
| Qwen3-TTS | `Qwen/Qwen3-TTS-12Hz-1.7B-{CustomVoice,VoiceDesign,Base}` | ✓ (Base) | ✓ (PCM + WebSocket) | ✓ (presets + `/v1/audio/voices` upload) | ✓ (standard + FastRTC) |
| VoxCPM2 | `openbmb/VoxCPM2` | ✓ | ✓ (AudioWorklet via gradio) | — | ✓ |
| Voxtral TTS | `mistralai/Voxtral-4B-TTS-2603` | ✓ (gated upstream) | ✓ | ✓ (presets) | ✓ |

For the earlier Fish Audio deployment, see [Drama 3](#fish-audio-drama-3).

For offline inference of any of these models, see the [offline TTS hub](https://github.com/vllm-project/vllm-omni/tree/main/examples/offline_inference/text_to_speech/README.md).

## Chatterbox Original

Two-stage English speech synthesis at 24 kHz, with a built-in voice or a single
reference recording. No reference transcript is needed. Install the conditioning
extra with `uv pip install -e '.[chatterbox]'`.

```bash
vllm-omni serve ResembleAI/chatterbox --omni --port 8091
```

Use the common curl/SDK and PCM streaming clients above with `voice: default`,
or supply `ref_audio` as a data URL. Original uses the shared one-second
minimum, exposes WAV/PCM/MP3/FLAC
non-streaming responses and PCM/WAV streaming, and accepts
`extra_params: {exaggeration: 0.5, cfg_weight: 0.5}`.

For browser playback, install `vllm-omni[demo]` and run the shared
[speech streaming player](https://github.com/vllm-project/vllm-omni/tree/main/apps/tts_streaming_player/README.md):

```bash
uv run apps/tts_streaming_player/gradio_demo.py --sample-rate 24000
```

It does not sentence-segment long text; use the shared WebSocket speech
frontend for long narration. Multilingual is unsupported.

See the [H100 recipe](https://github.com/vllm-project/vllm-omni/tree/main/recipes/ResembleAI/Chatterbox-H100.md) for
profiles, qualification scope and concurrency limitations.

---

## Common Quick Start

Launch the server with the desired port. For multi-stage models, tune each
stage's memory budget in the deploy YAML or via `--stage-overrides`.

```bash
vllm serve <hf-repo-or-local-path> --omni --port 8091
```

Send a TTS request via curl:

```bash
curl -X POST http://localhost:8091/v1/audio/speech \
    -H "Content-Type: application/json" \
    -d '{
        "input": "Hello, how are you?",
        "voice": "default",
        "response_format": "wav"
    }' --output output.wav
```

Or via Python httpx:

```python
import httpx

response = httpx.post(
    "http://localhost:8091/v1/audio/speech",
    json={
        "input": "Hello, how are you?",
        "voice": "default",
        "response_format": "wav",
    },
    timeout=300.0,
)
open("output.wav", "wb").write(response.content)
```

Or via the OpenAI SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8091/v1", api_key="none")
response = client.audio.speech.create(
    model="<hf-repo>",
    voice="default",
    input="Hello, how are you?",
)
response.stream_to_file("output.wav")
```

Streaming PCM output (where supported) — set `stream=true`, `stream_format="audio"`, and `response_format="pcm"`:

```bash
curl -X POST http://localhost:8091/v1/audio/speech \
    -H "Content-Type: application/json" \
    -d '{
        "input": "Hello, how are you?",
        "voice": "default",
        "stream": true,
        "stream_format": "audio",
        "response_format": "pcm"
    }' --no-buffer | play -t raw -r 24000 -e signed -b 16 -c 1 -
```

Adjust the player's sample rate to match the model (44.1 kHz for Fish Speech, 48 kHz for VoxCPM2, 22.05 kHz for Gepard, 24 kHz for the others).

For full request-shape documentation (all parameters, response formats, error codes), see the [Speech API reference](https://github.com/vllm-project/vllm-omni/tree/main/docs/serving/speech_api.md).

---

## AuK / AuK-Flash

AuK serves speech generation and reference-voice synthesis at 24 kHz. Assemble a local bundle before serving:

```bash
python tools/prepare_auk_checkpoint.py \
    --auk-dir ckpts/AuK --qwen-dir ckpts/Qwen2.5-Omni-3B --out ckpts/auk-omni
MODEL=ckpts/auk-omni bash examples/online_serving/text_to_speech/auk/run_server.sh
```

AuK accepts the complete instruction after you fill in the [local recipe template](../../../../recipes/Tencent/AuK-H100.md#supported-model-contract) or the [official AuK cookbook](https://github.com/Tencent-Hunyuan/AuK/blob/main/docs/COOKBOOK.md). Pass it in `instructions` and leave `input` empty. For instruct TTS, fill in `Generate speech based on the following description: "{voice description}". The content to speak is: "{text}".`; for zero-shot TTS, editing, enhancement and separation, use the corresponding complete instruction from the cookbook. Set `duration_seconds` for text-only generation; with `ref_audio`, omitting it keeps the source length.

For compatibility with clients that can only send `input`, AuK treats an input-only request as the complete instruction and logs a recommendation to move it to `instructions` with `input=""`.

`extra_params` accepts `num_inference_steps`, `guidance_scale`, `sway`, `t_grid`, and `vae_sample`; `seed` is a top-level field.

Invalid or non-finite numeric controls are rejected with HTTP 400 before engine submission. `num_inference_steps` must resolve to at least one step; an explicit `t_grid` must contain at least two finite, strictly increasing values. `vae_sample` must be a boolean when provided; omitting it defaults to `false`.

```bash
python examples/online_serving/text_to_speech/auk/speech_client.py \
    --model ckpts/auk-omni \
    --instructions 'Generate speech based on the following description: "A calm young woman speaking warmly and slowly.". The content to speak is: "Welcome back, how was your day?".' \
    --duration-seconds 3 --seed 7
```

Complete-instruction editing also does not need a separate text argument:

```bash
python examples/online_serving/text_to_speech/auk/speech_client.py \
    --model ckpts/auk-omni --instructions "Keep pure speech voice, remove noise and reverberation." \
    --ref-audio noisy.wav --seed 7 --output clean.wav
```

The client accepts local reference files, URLs, and data URLs. `--stream` writes signed 16-bit 24 kHz PCM after the complete waveform is ready. See `speech_client.py --help` for editing and sampling options.

---

## CosyVoice3

2-stage TTS (`talker` + flow-matching `code2wav`) at 24 kHz. Voice cloning only — every request needs `ref_audio` + `ref_text`; there are no built-in voice presets.

### Prerequisites

```bash
huggingface-cli download FunAudioLLM/Fun-CosyVoice3-0.5B-2512
```

If your downloaded checkpoint lacks `config.json`, add one with `{"model_type": "cosyvoice3", "architectures": ["CosyVoice3Model"]}` (the loader reads `model_type` to select the class).

### Launch

```bash
vllm serve FunAudioLLM/Fun-CosyVoice3-0.5B-2512 --omni --port 8091 --trust-remote-code
# or:
./cosyvoice3/run_server.sh
```

Streaming is on by default. On CUDA Hopper GPUs with at least 140 GiB of device memory (H200), serving automatically selects `cosyvoice3_packed_streaming_optimized_standard.yaml` when `nvidia-cuda-mps-control` is available on `PATH`: AR32 / codec32, standard sampling, packed Flow, cached ISTFT, HiFT decode graphs, and local CUDA MPS. No `--hf-overrides` is needed. Other devices and environments without the MPS control tool use `cosyvoice3.yaml` with RAS sampling and AR8 / codec8.

The optimized profile is not a universal hardware configuration. Its packed Flow uses FlashAttention 3 on Hopper and FlashAttention 2 on other CUDA GPUs (set `COSYVOICE3_PACKED_ATTENTION_BACKEND=fa2` or `fa3` to pin one, or `flashinfer` to opt into FlashInfer); the talker's Model Runner V2 is unsupported on NPU/XPU, and CUDA MPS requires a local NVIDIA GPU and its control tool. Larger batches, 25-frame chunks, and graph allocations also require per-device validation on smaller or slower GPUs. Automatic selection retains the generic profile outside the validated device class; an explicit deploy configuration takes precedence.

The H200 default targets streaming throughput at C32/C64. It changes sampling from RAS to standard (temperature 0.7, top-p 0.8, top-k 20, repetition penalty 1.21); output lengths and quality can differ. HiFT captures a recurring exact shape on its third use, which adds latency to that request, and its graph pool needs memory headroom beyond the engine reservations. This profile is not a claim of optimal first-audio latency at low concurrency. Pass `--deploy-config cosyvoice3.yaml` to retain the previous configuration, or `--deploy-config <path>` to select another profile.

Compatibility note: explicitly selecting `cosyvoice3_full_response.yaml` or `cosyvoice3_packed_streaming.yaml` now enables packed Flow and batched HiFT on non-Hopper GPUs with supported FA2, where these optimizations previously fell back to stock Flow. This changes memory use and numerical behavior. FA2 serving was validated on a 96 GB RTX PRO 6000 Blackwell and a 32 GiB Ada instance, with Stage 0 using Model Runner V1 in both cases. Other configurations, including 16/24 GiB cards, need separate validation. If the optimized profile causes memory pressure, pass `--deploy-config cosyvoice3.yaml` to use the generic profile. Pinning `COSYVOICE3_PACKED_ATTENTION_BACKEND` selects an attention backend; it does not reduce the profile's memory requirements.

Pass `--no-async-chunk` (or `NO_ASYNC_CHUNK=1 ./cosyvoice3/run_server.sh`) for the legacy synchronous path; use `--deploy-config cosyvoice3.yaml` alongside it when selecting that path on H200.

Cross-request Stage-1 flow batching is enabled in the H200 profile. For the generic configuration, enable it in the server environment when concurrent requests should share a flow-estimator call:

```bash
export COSYVOICE3_BATCH_FLOW=1
vllm serve FunAudioLLM/Fun-CosyVoice3-0.5B-2512 --omni --port 8091 --trust-remote-code
```

With TensorRT and batched flow enabled, a stage configured for multiple requests builds and caches one dual-profile estimator engine. Profile 0 preserves the legacy single-request CFG batch 2 path up to the full 3000-frame estimator limit. Profile 1 covers CFG batches from 4 up to twice the smaller of the configured stage-1 `max_num_seqs` and eight, with a 1024-frame limit to bound TensorRT activation memory. Groups outside these bounds run as serial CFG2 pairs through profile 0 within its 3000-frame limit. The engine cache key includes the TensorRT/GPU, batch-profile version, and batched-frame limit, so the build cost is not paid on every launch. If the dual-profile engine cannot be built at all, vLLM-Omni keeps the Torch estimator rather than installing a partial TensorRT path.

This option enables TensorRT execution for batched CFG inputs; it does not guarantee an end-to-end throughput improvement. Actual batch sizes depend on the streaming groups: requests with different reference token or feature shapes are grouped separately, so mixed-reference workloads may expose little batching opportunity.

Batching preserves output lengths and streaming cache alignment, but the different GEMM/TensorRT tactic shapes can produce small numerical differences compared with processing each request separately. Use `--deploy-config cosyvoice3.yaml` and leave `COSYVOICE3_BATCH_FLOW` unset (or set it to `0`) when request-independent numerical behavior is required. Set `COSYVOICE3_BATCH_FLOW_DEBUG=1` to log the observed group-size distribution and enable detailed Stage-1 profiler scopes; diagnostics are disabled by default to avoid per-step profiling overhead.

### Ascend Stage-1 graph regions

On Ascend NPU, Stage 1 can capture the complete Flow Euler solve and the
deterministic HiFT decode as separate exact-shape NPUGraph regions. In a copy
of the deploy YAML, set Stage 1 to the following and opt in through the server
environment:

```bash
export COSYVOICE3_STAGE1_NPU_GRAPH=1
```

```yaml
enforce_eager: false
compilation_config:
  mode: 0
  cudagraph_mode: NONE
```

The outer stage remains dynamic; graph capture happens inside Code2Wav.
The opt-in NPU path uses `torch_npu.npu_fused_infer_attention_score` for the
DiT's dense noncausal FP16/BF16 attention and the existing real-valued DFT
implementation for HiFT. FIA applies whenever the adapter is enabled,
including eager warmup, unsupported graph signatures, and new shapes beyond
the graph-cache limit. Other attention backend selections do not replace FIA
on these adapter-owned paths.
Keep Stage 1 eager when comparing another attention backend.
Fresh noise, reference preprocessing, CPU F0, oscillator state, and request
cache updates stay outside capture. Final and non-final HiFT calls use
separate signatures; output buffers remain owned by each request.

The adapter is disabled by default. Leave `COSYVOICE3_STAGE1_NPU_GRAPH` unset,
set it to `0`, or use Stage-1 `enforce_eager: true` to retain the generic path.
`COSYVOICE3_STAGE1_NPU_GRAPH_MAX` defaults to 8 graphs per
region; new shapes beyond that limit run eagerly. A new shape first runs an
eager warmup and capture, so warm up at the intended concurrency before
reporting steady-state latency. Capture errors require restarting the stage;
they are not silently recovered in the same process. `ASCEND_LAUNCH_BLOCKING=1`
is incompatible with this graph mode. The generic deploy YAML and non-NPU
execution paths retain their defaults.

### Optional BF16 attention in the TensorRT Flow estimator

For the generic CUDA Code2Wav stage, opt in with a stage 1 HF override:

```bash
vllm serve FunAudioLLM/Fun-CosyVoice3-0.5B-2512 --omni --port 8091 \
  --trust-remote-code --deploy-config cosyvoice3.yaml \
  --stage-overrides '{"1": {"hf_overrides": {"cosyvoice3_trt_bf16_attention": true}}}'
```

The default is `false`. On NVIDIA GPUs with compute capability 8.0 or newer, this option rewrites mixed-precision attention in the autocast FP16 estimator ONNX before TensorRT builds its engine. BF16 keeps the exponent range needed by large attention scores and can enable TensorRT attention fusion. Existing FP16 attention and the estimator's FP16 input and output types stay unchanged. Fusion depends on the GPU, TensorRT version and graph. Check speech quality on your workload because rounding can change the waveform.

The option requires `onnx` when building a new plan. BF16 plans use separate cache entries for each CFG profile. Unsupported GPUs and FP32 exports use the default TensorRT path. A failed rewrite, build or load retries the default plan. The existing PyTorch fallback still applies if TensorRT fails. The flag has no effect when TensorRT is disabled, packed Flow is selected, or `cosyvoice3_compile_dit` is enabled.

### Optional padded DiT compilation

The generic CUDA Code2Wav path reads `cosyvoice3_compile_dit` from the HF overrides for stage 1.

```bash
vllm serve FunAudioLLM/Fun-CosyVoice3-0.5B-2512 --omni --port 8091 \
  --trust-remote-code --deploy-config cosyvoice3.yaml \
  --stage-overrides '{"1": {"hf_overrides": {"cosyvoice3_compile_dit": true}}}'
```

This option defaults to `false`, preserves the selected attention backend, and compiles only the padded DiT estimator after loading its weights. CUDA with CUDNN_ATTN, FLASH_ATTN, or TORCH_SDPA is required; CPU and the separately compiled packed Flow profiles reject this option. HiFT and the Talker are unchanged. It is independent of speculative decoding and introduces no environment variable.

Selecting `cosyvoice3_compile_dit=true` keeps the PyTorch Flow estimator and prevents its lazy replacement by TensorRT, even when `COSYVOICE3_TRT=1` (the default). This precedence affects only the Flow estimator; the independent speaker-embedding TensorRT path retains its existing setting. With compilation disabled, the existing TensorRT selection is unchanged.

Compilation occurs on first use, so warm up representative request batches and mel lengths before measuring serving latency. The default `torch.compile` automatic-dynamic policy can recompile when shapes change; warmup for one shape does not cover every future length. Use `TORCH_LOGS=recompiles` to check recompilation and fallback on the deployment workload, and measure cold-start latency separately. This experimental option is not waveform-equivalent to the eager path: finite-precision changes can affect generated audio, and a small automatic quality screen does not establish equivalence for all inputs. To measure its contribution, compare the same V2 deployment with compilation disabled and enabled; a combined V1-to-V2 deployment result does not isolate this option. Validate audio quality and latency for your deployment before enabling it.

### Optional DSpark speculative decoding

CosyVoice3 can use vLLM's DSpark drafter on the Talker stage with Model Runner V2 and tensor parallel size 1. This is opt-in and requires a compatible CosyVoice3 DSpark checkpoint; do not configure the drafter on Code2Wav.

The public checkpoint used for validation is [yuekai/cosyvoice3_llm_dspark](https://huggingface.co/yuekai/cosyvoice3_llm_dspark) at revision `0b1b28dbb751bac3b74eea5dcc11e0570c91563b`. Download that revision as `/path/to/dspark-checkpoint`, then use the conversion below; the raw unified-vocabulary checkpoint is not the serving-ready speech-vocabulary directory.

Convert the checkpoint's unified vocabulary to the speech vocabulary before serving:

```bash
python -m vllm_omni.entrypoints.convert_cosyvoice3_dspark \
  /path/to/dspark-checkpoint /path/to/draft-speech
```

This packaged entry point works with wheel installations. A repository checkout with vLLM-Omni installed can also use `python tools/convert_cosyvoice3_dspark.py` with the same arguments. The conversion writes a new directory and records source and converted file hashes; it refuses to overwrite an existing directory. Keep its input embedding and output-head weights: the target Qwen decoder has a text embedding, not the drafter's speech-vocabulary embedding. Add the following fields to stage 0 in a copy of the deploy configuration, retaining the other stage and connector settings:

```yaml
speculative_config:
  model: /path/to/draft-speech
  method: dspark
  num_speculative_tokens: 7
  draft_sample_method: probabilistic
```

RAS verification includes each draft prefix in the generated-token history while excluding reference-prompt tokens. Standard sampling uses the native rejection sampler. Acceptance and end-to-end gains depend on the workload and Code2Wav cost; enabling speculative decoding does not guarantee lower latency or higher audio throughput.

RAS probability compilation is also lazy: warmup must exercise an actual draft-verification step, not just prefill or ordinary one-token decode. Check both the Talker verification and Code2Wav compiled paths before collecting steady-state metrics. A comparison against a V1 server measures the complete deployment change; to attribute gains to DSpark or DiT compilation, use a separate V2 baseline with both features disabled and change one feature at a time.

### CLI client

The client defaults to the official upstream zero-shot prompt, so it runs without extra flags:

```bash
cd examples/online_serving/text_to_speech/cosyvoice3
python speech_client.py --text "收到好友从远方寄来的生日礼物。"
```

Pass your own reference clip and transcript for a different voice:

```bash
python speech_client.py --text "Hello, this is a cloned voice." \
    --ref-audio /path/to/reference.wav \
    --ref-text "Transcript of the reference audio."
```

Stream PCM instead of WAV:

```bash
python speech_client.py --text "Hello world" --stream --output output.pcm
```

The client supports `--api-base`, `--model`, `--text`, `--ref-audio`, `--ref-text`, `--response-format`, `--stream`, `--output`.

### Notes

- Stage 0 (`talker`) emits speech tokens; stage 1 (`code2wav`) runs flow matching + HiFiGAN to synthesize waveform.
- Deploy config auto-loads the device-specific CosyVoice3 default described above. Pass `--deploy-config <path>` to override.
- For offline inference and the end-to-end script, see the [offline CosyVoice3 section](https://github.com/vllm-project/vllm-omni/tree/main/examples/offline_inference/text_to_speech/README.md#cosyvoice3).

---

## Fish Audio Drama 3

On vLLM 0.34, the default profile resolves both the AR and DAC stages to Model
Runner V2. End-to-end speech generation with this profile is unvalidated.
The following example documents the earlier deployment.

35B-total / 3B-active MoE TTS at 44.1 kHz: a Qwen3.5 MoE backbone samples one
semantic token per frame and a codebook tower predicts the other 9 codebooks.
It shares the DAC codec stage with Fish Speech S2 Pro. Speaker tags
(`<|speaker:0|>` to `<|speaker:15|>`) and inline event tags such as `[sighs]`
go in `input`. See the [Drama 3 recipe](https://github.com/vllm-project/vllm-omni/tree/main/recipes/fishaudio/Drama-3.md) for measured
performance and known limitations.

### Launch

```bash
vllm serve fishaudio/drama-3 --omni --port 8091
```

The deploy config auto-loads from `vllm_omni/deploy/fish_omni.yaml` (the HF `model_type` on the checkpoint is `fish_omni`).
On Ascend, the same command uses the `npu` profile: Model Runner V2 with tensor parallel 2 and expert parallel across two 910B cards, and the DAC stage sharing the second card. See the recipe.

### Voice cloning

```bash
curl -X POST http://localhost:8091/v1/audio/speech \
    -H "Content-Type: application/json" \
    -d '{
        "model": "fishaudio/drama-3",
        "input": "[sighs] Fine. If we miss it, it is on you.",
        "ref_audio": "https://huggingface.co/datasets/zhaochenyang20/seed-tts-eval-mini/resolve/main/en/prompt-wavs/common_voice_en_10119832.wav",
        "ref_text": "We asked over twenty different people, and they all said it was his.",
        "response_format": "wav"
    }' --output cloned.wav
```

### CLI client

The Fish Speech client works unchanged with `--model fishaudio/drama-3`:

```bash
cd examples/online_serving/text_to_speech/fish_speech
python speech_client.py --model fishaudio/drama-3 --text "<|speaker:0|> Hi. <|speaker:1|> Hello."
python speech_client.py --model fishaudio/drama-3 --text "Hello world" --stream --output output.pcm
```

### Notes

- Output: 44.1 kHz mono. Streaming PCM players must use `-r 44100`.
- `ref_audio` needs `ref_text` (the transcript of the reference audio).

---

## Fish Speech S2 Pro

4B dual-AR TTS at 44.1 kHz. Server uses the DAC codec, which is vendored in
vLLM-Omni (no extra packages required).

### Launch

```bash
vllm serve fishaudio/s2-pro --omni --port 8091
# or:
./fish_speech/run_server.sh
```

The deploy config auto-loads from `vllm_omni/deploy/fish_qwen3_omni.yaml` (the HF `model_type` on the fishaudio checkpoint is `fish_qwen3_omni`).

### Voice cloning

```bash
curl -X POST http://localhost:8091/v1/audio/speech \
    -H "Content-Type: application/json" \
    -d '{
        "input": "Hello, this is a cloned voice.",
        "voice": "default",
        "ref_audio": "https://example.com/reference.wav",
        "ref_text": "Transcript of the reference audio."
    }' --output cloned.wav
```

### CLI client

```bash
cd examples/online_serving/text_to_speech/fish_speech
python speech_client.py --text "Hello, how are you?"
python speech_client.py --text "Hello world" --stream --output output.pcm
```

### Gradio demo

```bash
./fish_speech/run_gradio_demo.sh             # launches server + Gradio
python fish_speech/gradio_demo.py --api-base http://localhost:8091  # if server already running
```

### Notes

- Output: 44.1 kHz mono.
- Streaming PCM player command must use `-r 44100`.

---

## Gepard-1.0

Single-stage native AR TTS at 22.05 kHz mono. Zero-shot only: omit `voice` or pass `"default"`. Voice cloning from reference audio is not available yet.

### Prerequisites

Same NeMo NanoCodec install as the [offline Gepard section](https://github.com/vllm-project/vllm-omni/tree/main/examples/offline_inference/text_to_speech/README.md#gepard-10). On a host whose CUDA toolkit cannot build kernels — no `nvcc`/`ninja`, or a consumer Blackwell (`sm_120`) card — also `export VLLM_USE_FLASHINFER_SAMPLER=0` before launch. That env is not a deploy-YAML field.

### Launch

```bash
vllm-omni serve nineninesix/gepard-1.0 --omni --port 8091 --trust-remote-code \
    --stage-init-timeout 900 \
    --deploy-config vllm_omni/deploy/gepard.yaml
# or:
./gepard/run_server.sh
```

`--stage-init-timeout 900` matches the online e2e fixture and the offline example. Serve defaults to 300s, which is often too short for a cold download of the talker plus NanoCodec.

The packaged `vllm_omni/deploy/gepard.yaml` must be passed with `--deploy-config`. The checkpoint self-identifies as `qwen3_5_text`, so omitting the YAML launches a diffusion fallback instead of the Gepard pipeline. The YAML sets `async_chunk: false`, `max_num_seqs: 4`, and currently pins `seed: 42`, so serving is deterministic by default until that YAML seed is removed. Pass an explicit per-request `seed` in tests and clients rather than depending on either default.

### Sending requests

```bash
python examples/online_serving/text_to_speech/gepard/speech_client.py \
    --text "Hello, this is Gepard speaking."

python examples/online_serving/text_to_speech/gepard/speech_client.py \
    --text "Hello, this is Gepard speaking." --seed 7 --stream --output output.pcm
```

Gepard accepts `input` (required), `voice` (`"default"`), `response_format`, `stream` / `stream_format`, `max_new_tokens`, and `seed`. Unsupported fields include `speed`, `language`, `instructions`, `task_type`, `ref_audio`, `ref_text`, `extra_params`, and `word_timestamps`.

```bash
curl -X POST http://localhost:8091/v1/audio/speech \
    -H "Content-Type: application/json" \
    -d '{
        "input": "Hello, this is Gepard speaking.",
        "voice": "default",
        "seed": 7
    }' --output output.wav
```

### Notes

- Output: 22.05 kHz mono. `max_new_tokens` is a **frame** budget (1 token = 1 frame = 1024 samples ≈ 46.4 ms at 21.5 fps; adapter bounds 1..4096).
- Supported request fields: `input` (required), `voice` (`default` only), `response_format` (`wav` default; `wav/pcm/flac/mp3` non-streaming; `opus` 400 because 22.05 kHz is not an Opus sample rate; streaming `pcm/wav` only), `stream` / `stream_format`, `max_new_tokens`, `seed`.
- Unsupported: `speed`, `extra_params` (including `temperature`/`top_p`/`top_k`), `ref_audio`, `ref_text`, `speaker_embedding`, `task_type`, `instructions`, `language`, and `word_timestamps`.
- Concurrent requests at `max_num_seqs: 4` are supported. Native-AR recompute preemption is a known limitation of this architecture (a request that is preempted mid-generation can resume incorrectly); keep concurrency at or below `max_num_seqs` and treat preemption as out of scope until the platform fix lands.
- Optional comparison against the upstream Gepard reference server needs Blackwell/Hopper + CUDA 13 + Postgres and is not part of CI.
- For the request-field table, see the [Speech API Gepard section](https://github.com/vllm-project/vllm-omni/blob/main/docs/serving/speech_api.md#gepard-10).

---

## higgs-audio v2

2-stage TTS at 24 kHz: a vLLM-native Llama-3.2-3B talker with a DualFFN audio expert (Stage 0) feeding a HiggsAudio codec decoder (Stage 1) that streams chunks back to the client.

### Prerequisites

Voice clone uses HF's `HiggsAudioV2TokenizerModel` loaded from `k2-fsa/OmniVoice/audio_tokenizer/` (~806 MB subdir; the boson-ai standalone tokenizer Hub repo's `model.safetensors` is the 3B talker LM, not the codec):

```bash
pip install -U "transformers>=5.3.0"
```

### Launch

```bash
GPUS=6,7 PORT=8094 bash examples/online_serving/text_to_speech/higgs_audio_v2/run_server.sh
```

Deploy config auto-loads from `vllm_omni/deploy/higgs_audio_v2.yaml`.

The default talker uses eager execution. To opt into CUDA graph replay for
single-GPU MRv2 audio decode, replace the corresponding **stage 0** fields
in a copy of the deploy config. This example uses the default four requests:

```yaml
attention_backend: TRITON_ATTN
enforce_eager: false
async_scheduling: false
compilation_config:
  mode: 0
  cudagraph_mode: FULL_DECODE_ONLY
  cudagraph_capture_sizes: [1, 2, 3, 4]
  cudagraph_num_of_warmups: 1
```

Save the edited copy as `higgs_audio_v2_graph.yaml`. The launch script above
always uses the original YAML, so start the server directly with the copy.

```bash
CUDA_VISIBLE_DEVICES=0 VLLM_USE_DEEP_GEMM=0 VLLM_MOE_USE_DEEP_GEMM=0 \
  vllm-omni serve bosonai/higgs-audio-v2-generation-3B-base \
  --deploy-config ./higgs_audio_v2_graph.yaml \
  --host 0.0.0.0 --port 8094 --trust-remote-code --omni
```

Use a backend that supports full decode
graphs on your GPU. Capturing more batch sizes trades startup time and GPU
memory for coverage. The talker stages the last codec frame for each request
before replay. Prefill, mixed batches and requests without audio feedback
keep the ordinary forward path. This opt-in path excludes LoRA, speculative
decoding and async scheduling. Code2Wav and sampling run outside the graph.

### Sending requests

```bash
# Plain TTS
python higgs_audio_v2/batch_speech_client.py \
    --base-url http://localhost:8094 \
    --output-dir /tmp/higgs_out \
    --prompts "Hello world." "The quick brown fox jumps over the lazy dog."

# Voice cloning — pass a reference clip and its transcript together
python higgs_audio_v2/batch_speech_client.py \
    --base-url http://localhost:8094 \
    --output-dir /tmp/higgs_clone \
    --ref-audio /path/to/reference.wav \
    --ref-text  "Exact transcript spoken in reference.wav." \
    --prompts "Hello, this is a cloned voice."
```

### Notes

- Output: 24 kHz mono.
- `--ref-text` must be the real transcript of `--ref-audio`; mismatched text degrades cloned-voice quality.
- Out of scope (rejected with explicit 4xx): multi-speaker `[SPEAKERn]` tags inside `input`, `profile:` text-only speaker descriptions, the `ref_audio_in_system_message` system-block variant, chunked long-form generation, and per-request `voice` / `instructions` / `task_type` / `language` / `speed != 1.0` / `x_vector_only_mode` / `speaker_embedding`.

## GLM-TTS

2-stage TTS (AR + DiT flow-matching) at 24 kHz. Every request requires `ref_audio` + `ref_text`.

### Launch

```bash
vllm serve zai-org/GLM-TTS --omni --trust-remote-code --port 8091
# or:
bash examples/online_serving/text_to_speech/glm_tts/run_server.sh /path/to/GLM-TTS
```

### Sending requests

```bash
# Voice cloning (required)
python examples/online_serving/text_to_speech/glm_tts/openai_speech_client.py \
    --text "你好，这是语音克隆测试。" \
    --ref-audio file:///path/to/ref.wav \
    --ref-text "这是参考音频的文本内容。"

# Custom format
python examples/online_serving/text_to_speech/glm_tts/openai_speech_client.py \
    --text "Hello, this is a voice cloning test." \
    --ref-audio file:///path/to/ref.wav \
    --ref-text "Transcript of the reference audio." \
    --response-format mp3 -o output.mp3
```

### Gradio demo

```bash
bash examples/online_serving/text_to_speech/glm_tts/run_gradio_demo.sh
```

### Notes

- Output: 24 kHz mono WAV via HiFT vocoder.
- `ref_audio` + `ref_text` are **required** together on every request. Reference audio should be 3-10 seconds.
- Voice cloning feature extraction (WhisperVQ, CampPlus, mel) runs on the model side — no external dependency on the serving layer.

---

## OmniVoice

OmniVoice creates speech in more than 600 languages. It supports text-to-speech without a reference clip, voice cloning, and voice design.

### Prerequisites

```bash
huggingface-cli download k2-fsa/OmniVoice
```

Voice cloning needs `transformers>=5.3.0`. When `ref_text` is omitted, OmniVoice loads `openai/whisper-large-v3-turbo` on the worker device to transcribe the reference audio. Set `additional_config.omnivoice_asr.load_asr_on_startup` to `true` to load Whisper during worker startup, or set `additional_config.omnivoice_asr.asr_device` to use another GPU or the CPU.

### Launch

```bash
vllm serve k2-fsa/OmniVoice --omni --port 8091 --trust-remote-code
# or:
./omnivoice/run_server.sh
```

### CLI client

```bash
cd examples/online_serving/text_to_speech/omnivoice
python speech_client.py --text "Hello, how are you?"
python speech_client.py --text "Bonjour, comment allez-vous?" --language French
python speech_client.py --text "hello" --ref-audio /path/to/ref_audio.wav
```

The client supports `--api-base`, `--model`, `--text`, `--response-format`,
`--language`, `--voice`, `--ref-audio`, `--ref-text`, `--instructions`,
`--seed`, and `--output`.

### Notes

- The explicit `--ref-text` path is faster because it does not load Whisper.
- By default, the first request with reference audio and no reference text loads
  `openai/whisper-large-v3-turbo` on the worker device, which adds latency and
  device memory use. Set `additional_config.omnivoice_asr.load_asr_on_startup` to
  `true` to move that load to worker startup. Generated audio is mono at 24 kHz.

### Reference audio and output processing

When a request includes `ref_audio`, OmniVoice prepares the reference clip before it transcribes the clip or builds the voice cloning input. It performs these steps:

- It converts the clip to mono and resamples it to 24 kHz.
- It measures the original root mean square (RMS) level. When the RMS is greater than zero and below `0.1`, it raises the waveform level to `0.1` and keeps the original RMS for output volume control.
- When `ref_text` is omitted, it trims a clip longer than 20 seconds at a detected silence.
- It removes middle silence and trims silence at both edges whether the transcript is automatic or supplied by the caller.
- It aligns the sample count down to the audio tokenizer hop size.
- When `ref_text` is omitted, it sends the prepared waveform to Whisper.
- It adds a final period for English text or a Chinese full stop for Chinese text when the reference text has no ending punctuation.
- It sends the same prepared waveform to the audio tokenizer.

After decoding, OmniVoice processes voice cloning output by removing middle gaps of at least 500 milliseconds and trimming edge silence while keeping 100 milliseconds at each edge. It uses the original reference RMS when the RMS is below `0.1`, and it leaves the level unchanged when the RMS is at least `0.1`. It fades the first and last 100 milliseconds, then adds 100 milliseconds of silence at both edges. Text only output returns the decoder tensor without this processing.

---

## Qwen3-TTS

Three model variants exposed via separate checkpoints:

| Variant | HF repo | Use |
| --- | --- | --- |
| CustomVoice | `Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice` | Predefined speakers (`vivian`, `ryan`, …) with optional style instructions |
| VoiceDesign | `Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign` | Natural-language voice style description |
| Base | `Qwen/Qwen3-TTS-12Hz-1.7B-Base` | Voice cloning from a reference audio |

Each variant ships smaller `0.6B` companions where available.

### Launch

```bash
vllm serve Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --omni --port 8091
# or:
./qwen3_tts/run_server.sh                # default: CustomVoice
./qwen3_tts/run_server.sh VoiceDesign
./qwen3_tts/run_server.sh Base
```

For a local deployment with multiple API frontend processes sharing one set
of TTS stage engines, add `--api-server-count`:

```bash
vllm serve Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
    --omni --api-server-count 2 --port 8091
```

This mode supports local EngineCore stages with one local process group per
replica, including stages configured with multiple `num_replicas`. Headless,
remote, intra-replica data-parallel, and Ray stage deployments are not
supported. Built-in voices, inline `ref_audio`, voices restored from
`custom_voice_dir` at startup, and runtime voice upload and deletion are
supported: all API frontends share the uploaded-voice directory.

### Executor backend

Single-GPU serves now default to the uniproc executor (lower IPC overhead, the Base cloning use case from [#2603](https://github.com/vllm-project/vllm-omni/issues/2603) / [#2604](https://github.com/vllm-project/vllm-omni/pull/2604)). `vllm_omni/deploy/qwen3_tts.yaml` is the only Qwen3-TTS deploy config; pass `--deploy-config <path>` to override.

To opt out of chunked streaming, pass `--no-async-chunk` — the pipeline auto-dispatches to the end-to-end codec processor.

### Tuning stage 1 `max_num_seqs` per task type

The bundled `qwen3_tts.yaml` ships stage 1 (Code2Wav) at `max_num_seqs: 10`, tuned for Base voice cloning: stage-1 lifetimes are long (~3 s/req), so admitting up to 10 concurrent codec sequences lets requests progress in parallel in the scheduler — ~2× TTFA p95 at c=4 / c=8 (1× H100, 1.7B-Base, seed-tts) at an 8–12 % audio-throughput cost.

CustomVoice / VoiceDesign have much shorter stage-1 lifetimes (~50–200 ms) and are TTFA-optimal at `max_num_seqs: 1`. Override the default when serving those task types:

```bash
vllm serve Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --omni \
    --stage-overrides '{"1": {"max_num_seqs": 1}}'
```

### Sending requests

```bash
# CustomVoice with a predefined speaker
python qwen3_tts/openai_speech_client.py \
    --model Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice \
    --text "今天天气真好" \
    --speaker ryan \
    --instructions "用开心的语气说"

# VoiceDesign with a style description
python qwen3_tts/openai_speech_client.py \
    --model Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign \
    --task-type VoiceDesign \
    --text "哥哥，你回来啦" \
    --instructions "体现撒娇稚嫩的萝莉女声，音调偏高"

# Base voice cloning
python qwen3_tts/openai_speech_client.py \
    --model Qwen/Qwen3-TTS-12Hz-1.7B-Base \
    --task-type Base \
    --text "Hello, this is a cloned voice" \
    --ref-audio /path/to/reference.wav \
    --ref-text "Original transcript of the reference audio"
```

### Voices endpoint

List available voices, or upload a custom one for Base cloning:

```bash
# List
curl http://localhost:8091/v1/audio/voices

# Upload
curl -X POST http://localhost:8091/v1/audio/voices \
    -F "audio_sample=@/path/to/voice_sample.wav" \
    -F "consent=user_consent_id" \
    -F "name=custom_voice_1" \
    -F "ref_text=The exact transcript of the audio sample." \
    -F "speaker_description=warm narrator"
```

For Qwen3-TTS, uploaded voices are Base voice-cloning inputs and require a Base
checkpoint. When a request names an uploaded voice, the server infers
`task_type="Base"`. Built-in presets such as `vivian` and `ryan` remain
CustomVoice speakers and require a CustomVoice checkpoint.

Uploaded voices live in `SPEAKER_SAMPLES_DIR`; with `--api-server-count > 1`
every API process shares that directory, so a voice uploaded or deleted through
one process is used or rejected consistently by all of them.

### Precomputed custom voices

For reused Base voice-cloning speakers, precompute the reference artifacts once
and load them at server startup. Precomputed voices use the same Base task and
checkpoint-matching rules as uploaded voices:

```bash
python qwen3_tts/precompute_custom_voice.py \
    --model Qwen/Qwen3-TTS-12Hz-1.7B-Base \
    --voice-name alice \
    --ref-audio /path/to/reference.wav \
    --ref-text "Original transcript of the reference audio" \
    --mode icl \
    --output-dir /path/to/custom_voices
```

`--mode icl` stores both `speaker_embedding` and `ref_code`; `--mode xvec` stores only the speaker embedding. Add the output directory to a deploy config:

```yaml
custom_voice_dir: /path/to/custom_voices
```

Then start the server with that config and call the Speech API with only the voice name:

```bash
vllm serve Qwen/Qwen3-TTS-12Hz-1.7B-Base --omni --deploy-config /path/to/qwen3_tts_custom_voice.yaml

curl -X POST http://localhost:8091/v1/audio/speech \
    -H "Content-Type: application/json" \
    -d '{"input":"Hello from a precomputed voice.","voice":"alice","task_type":"Base"}' \
    --output alice.wav
```

### Streaming PCM

```bash
curl -X POST http://localhost:8091/v1/audio/speech \
    -H "Content-Type: application/json" \
    -d '{
        "input": "Hello, how are you?",
        "voice": "vivian",
        "language": "English",
        "stream": true,
        "stream_format": "audio",
        "response_format": "pcm"
    }' --no-buffer | play -t raw -r 24000 -e signed -b 16 -c 1 -
```

Raw PCM streaming requires `stream_format="audio"`, `response_format="pcm"`, and `async_chunk: true` in the deploy config (default in `qwen3_tts.yaml`). `speed` is not supported when streaming.

### Streaming WebSocket

The `/v1/audio/speech/stream` endpoint accepts text incrementally and synthesizes the buffered text as one continuous request on `input.done`:

```bash
python qwen3_tts/streaming_speech_client.py --text "Hello world. How are you? I am fine."
python qwen3_tts/streaming_speech_client.py --text "..." --simulate-stt --stt-delay 0.1
```

`input.done` flushes without closing, so repeating `--text` synthesizes several utterances over one connection:

```bash
python qwen3_tts/streaming_speech_client.py \
    --text "First utterance." \
    --text "Second utterance, same connection."
```

### Gradio demos

```bash
./qwen3_tts/run_gradio_demo.sh                              # CustomVoice (default)
./qwen3_tts/run_gradio_demo.sh --task-type VoiceDesign
./qwen3_tts/run_gradio_demo.sh --task-type Base

# FastRTC variant (gapless WebRTC streaming):
pip install fastrtc
python qwen3_tts/gradio_fastrtc_demo.py --api-base http://localhost:8000
```

### Speaker embedding interpolation

`qwen3_tts/speaker_embedding_interpolation.py` blends two predefined speakers' embeddings to produce intermediate voices. See the script for usage.

### Batch client

`qwen3_tts/batch_speech_client.py` issues many concurrent requests for throughput measurement.

### INT8 speculative decoding

`qwen3_tts_int8` is an opt-in Stage 0 Marlin W8A16 self-drafter for two-stage CUDA SM80+ deployments (`BF16` target weights, `FLASH_ATTN`, `async_scheduling: true`, `enable_prefix_caching: false`, and `VLLM_BATCH_INVARIANT=1`). The INT8 drafter proposes one 16-codebook frame and the BF16 Talker verifies all 16 codebooks with the request's seeded sampling stream, committing up to two frames per forward while preserving seeded output parity; pass an explicit `seed` in the request payload (unseeded or logprobs requests stay on single-step decoding).

```bash
VLLM_BATCH_INVARIANT=1 vllm serve Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice --omni --port 8091 \
    --deploy-config vllm_omni/deploy/qwen3_tts_int8.yaml

curl -X POST http://localhost:8091/v1/audio/speech \
    -H "Content-Type: application/json" \
    -d '{"input":"Hello from speculative Qwen3-TTS.","voice":"vivian","seed":42}' \
    --output spec_vivian.wav
```

### Notes

- Base voice cloning has uniproc-vs-mp tradeoffs depending on per-request reference audio cost; see the executor-backend section above.
- With async chunking, Qwen3-TTS Base voice cloning sends the full reference context in the first Code2Wav packet, then caches that prefix on the Code2Wav stage for follow-up chunks in the same request.
- `vllm_omni/deploy/qwen3_tts.yaml` is the default deploy config (loaded by HF `model_type`); per-stage runtime overrides are available via `--stage-N-<field> <value>`.
- Under vocoder-bound overload (single-stream `rtf_p99 ≥ 1` at the target concurrency), set `active_stream_window: 2` at the top of the deploy yaml to cap simultaneously active Stage 1 streams. Off by default; trades TTFP for streaming continuity. See [#3592](https://github.com/vllm-project/vllm-omni/pull/3592) for the mechanism and tradeoff numbers.

---

---

## VoxCPM2

Single-stage native AR TTS at 48 kHz.

### Launch

```bash
vllm serve openbmb/VoxCPM2 --omni --host 0.0.0.0 --port 8000
```

Deploy config auto-loads from `vllm_omni/deploy/voxcpm2.yaml`. Pass `--deploy-config <path>` to override or `--stage-N-<field> <value>` for per-stage runtime tweaks.

On CUDA, the default uses Model Runner V2 with incremental VAE decoding (`vae_decode_every: 1`, `audio_emit_every: 3`). Other platforms retain their existing runner and audio settings.

### Sending requests

```bash
# Zero-shot synthesis
python voxcpm2/openai_speech_client.py --text "Hello, this is VoxCPM2."

# Voice cloning
python voxcpm2/openai_speech_client.py \
    --text "This should sound like the reference speaker." \
    --ref-audio /path/to/reference.wav
```

The `ref_audio` field accepts local file paths (auto-base64), HTTP URLs, or `data:audio/wav;base64,...` data URIs.

### Precomputed custom voices

For repeated VoxCPM2 speakers, precompute the prompt cache and load it through `custom_voice_dir`:

```bash
python voxcpm2/precompute_custom_voice.py \
    --model openbmb/VoxCPM2 \
    --voice-name alice \
    --ref-audio /path/to/reference.wav \
    --mode ref_continuation \
    --prompt-text "Original transcript of the reference audio" \
    --output-dir /path/to/custom_voices
```

Add the output directory to the deploy config:

```yaml
custom_voice_dir: /path/to/custom_voices
```

After startup, `/v1/audio/voices` lists `alice`, and `/v1/audio/speech` can use `voice="alice"` without sending `ref_audio`.

### Gradio demo (gapless streaming via AudioWorklet)

```bash
python voxcpm2/gradio_demo.py
```

Uses an AudioWorklet-based player adapted from the Qwen3-TTS demo for gap-free playback. Raw PCM audio is streamed from the OpenAI Speech endpoint with `stream=true` and `stream_format="audio"`.

---

## Voxtral TTS

Voxtral-4B-TTS (Mistral). Uses the `mistral_common` `SpeechRequest` protocol; voice presets are model-specific.

### Prerequisites

Latest `mistral_common` with `SpeechRequest` support:

```bash
pip install -e /path/to/mistral-common  # or upgrade from PyPI when available
```

### Launch

```bash
vllm serve mistralai/Voxtral-4B-TTS-2603 --omni --port 8091
```

Deploy config auto-loads from `vllm_omni/deploy/voxtral_tts.yaml`.

### Gradio demo

```bash
python voxtral_tts/gradio_demo.py
```

The demo handles voice-preset selection and reference-audio upload. `voxtral_tts/text_preprocess.py` provides the text-normalization helpers used by the demo (also available for other clients).

### Notes

- Voice presets are listed on the HF model card (`mistralai/Voxtral-4B-TTS-2603`).
- Voice cloning is gated upstream and may require a recent `mistral_common`.
- A standalone CLI client is not yet shipped; the gradio demo is the canonical reference for now.

## Example materials

??? abstract "cosyvoice3/run_server.sh"

    --8<-- "examples/online_serving/text_to_speech/cosyvoice3/run_server.sh"

??? abstract "cosyvoice3/speech_client.py"

    --8<-- "examples/online_serving/text_to_speech/cosyvoice3/speech_client.py"

??? abstract "fish_speech/gradio_demo.py"
    ``````py
    --8<-- "examples/online_serving/text_to_speech/fish_speech/gradio_demo.py"
    ``````
??? abstract "fish_speech/run_gradio_demo.sh"
    ``````sh
    --8<-- "examples/online_serving/text_to_speech/fish_speech/run_gradio_demo.sh"
    ``````
??? abstract "fish_speech/run_server.sh"
    ``````sh
    --8<-- "examples/online_serving/text_to_speech/fish_speech/run_server.sh"
    ``````
??? abstract "fish_speech/speech_client.py"
    ``````py
    --8<-- "examples/online_serving/text_to_speech/fish_speech/speech_client.py"
    ``````
??? abstract "higgs_audio_v2/batch_speech_client.py"
    ``````py
    --8<-- "examples/online_serving/text_to_speech/higgs_audio_v2/batch_speech_client.py"
    ``````
??? abstract "higgs_audio_v2/run_server.sh"
    ``````sh
    --8<-- "examples/online_serving/text_to_speech/higgs_audio_v2/run_server.sh"
??? abstract "glm_tts/gradio_demo.py"
    ``````py
    --8<-- "examples/online_serving/text_to_speech/glm_tts/gradio_demo.py"
    ``````
??? abstract "glm_tts/openai_speech_client.py"
    ``````py
    --8<-- "examples/online_serving/text_to_speech/glm_tts/openai_speech_client.py"
    ``````
??? abstract "glm_tts/run_gradio_demo.sh"
    ``````sh
    --8<-- "examples/online_serving/text_to_speech/glm_tts/run_gradio_demo.sh"
    ``````
??? abstract "glm_tts/run_server.sh"
    ``````sh
    --8<-- "examples/online_serving/text_to_speech/glm_tts/run_server.sh"
    ``````
??? abstract "omnivoice/run_server.sh"
    ``````sh
    --8<-- "examples/online_serving/text_to_speech/omnivoice/run_server.sh"
    ``````
??? abstract "omnivoice/speech_client.py"
    ``````py
    --8<-- "examples/online_serving/text_to_speech/omnivoice/speech_client.py"
    ``````
??? abstract "qwen3_tts/batch_speech_client.py"
    ``````py
    --8<-- "examples/online_serving/text_to_speech/qwen3_tts/batch_speech_client.py"
    ``````
??? abstract "qwen3_tts/gradio_demo.py"
    ``````py
    --8<-- "examples/online_serving/text_to_speech/qwen3_tts/gradio_demo.py"
    ``````
??? abstract "qwen3_tts/openai_speech_client.py"
    ``````py
    --8<-- "examples/online_serving/text_to_speech/qwen3_tts/openai_speech_client.py"
    ``````
??? abstract "qwen3_tts/run_gradio_demo.sh"
    ``````sh
    --8<-- "examples/online_serving/text_to_speech/qwen3_tts/run_gradio_demo.sh"
    ``````
??? abstract "qwen3_tts/run_server.sh"
    ``````sh
    --8<-- "examples/online_serving/text_to_speech/qwen3_tts/run_server.sh"
    ``````
??? abstract "qwen3_tts/speaker_embedding_interpolation.py"
    ``````py
    --8<-- "examples/online_serving/text_to_speech/qwen3_tts/speaker_embedding_interpolation.py"
    ``````
??? abstract "qwen3_tts/streaming_speech_client.py"
    ``````py
    --8<-- "examples/online_serving/text_to_speech/qwen3_tts/streaming_speech_client.py"
    ``````
??? abstract "qwen3_tts/tts_common.py"
    ``````py
    --8<-- "examples/online_serving/text_to_speech/qwen3_tts/tts_common.py"
    ``````
??? abstract "voxcpm2/gradio_demo.py"
    ``````py
    --8<-- "examples/online_serving/text_to_speech/voxcpm2/gradio_demo.py"
    ``````
??? abstract "voxcpm2/openai_speech_client.py"
    ``````py
    --8<-- "examples/online_serving/text_to_speech/voxcpm2/openai_speech_client.py"
    ``````
??? abstract "voxtral_tts/gradio_demo.py"
    ``````py
    --8<-- "examples/online_serving/text_to_speech/voxtral_tts/gradio_demo.py"
    ``````
??? abstract "voxtral_tts/text_preprocess.py"
    ``````py
    --8<-- "examples/online_serving/text_to_speech/voxtral_tts/text_preprocess.py"
    ``````
