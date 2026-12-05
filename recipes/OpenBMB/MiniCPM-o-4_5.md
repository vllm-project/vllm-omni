# MiniCPM-o 4.5

> Online full-duplex and chat-completions serving, and offline inference, for omni multimodal chat
> (text / image / audio / video → text + 24 kHz speech)

## Summary

- Vendor: OpenBMB
- Model: [`openbmb/MiniCPM-o-4_5`](https://huggingface.co/openbmb/MiniCPM-o-4_5)
- Task: Omni multimodal chat — accepts text / image / audio / video input;
  emits text and 24 kHz mono speech in the same response
- Mode: Online full-duplex serving over the OpenAI Realtime protocol
  (`/v1/realtime?duplex=1`, alias `/v1/duplex`), the OpenAI-compatible
  `/v1/chat/completions` API (plus Gradio demo) on the same server, and
  offline turn-based inference via `Omni.generate`. Besides those the server
  exposes only `/v1/models` and `/health`; the other turn-based HTTP routes
  are not available on a duplex deployment.
- Maintainer: [`@tc-mb`](https://github.com/tc-mb) (MiniCPM-V / MiniCPM-o team)

## When to use this recipe

Use this recipe as a known-good starting point for serving
`openbmb/MiniCPM-o-4_5` on vLLM-Omni. MiniCPM-o 4.5 is the omni member
of the MiniCPM-o family — it runs a multimodal thinker, a streaming
MiniCPMTTS codec talker, and a separate batched Code2Wav stage, so a live
duplex session streams text and 24 kHz speech while it keeps listening, and a
single `/v1/chat/completions` call returns both in one shot. The
recommended batching deploy isolates the Thinker on GPU 0 and
co-locates Talker and Code2Wav on GPU 1; 1-GPU, 3-GPU, and 8x4090 layouts are
also provided.

## Seed-TTS defaults

Seed-TTS optimization settings are included in the default
[`minicpmo_4_5.yaml`](../../vllm_omni/deploy/minicpmo_4_5.yaml)
deployment. It places all three stages and two Code2Wav replicas
on logical GPU 0, enables grouped reference setup and Flow FP16, and disables
Thinker prefix caching for ngram speculation. Measurements used private CUDA
MPS and one large-memory L20X; this is not a qualified production preset.
The CUDA profile also drops unused upstream CFM attention buffers before
placing Code2Wav on the device; its batched backend owns the active caches.

```bash
vllm serve openbmb/MiniCPM-o-4_5 --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/minicpmo_4_5_turn.yaml
```

See the [performance contract](../../docs/design/minicpm_o45_mrv2_performance.md#seed-tts-experimental-optimization-bundle)
for controls and performance-evidence limits. CPU background
reference extraction remains disabled because it regressed the C16 screen.

## Single-GPU CUDA turn tuning

The following opt-in overlay targets the Seed-TTS C64 workload. All four
Code2Wav processes share one physical GPU through the inherited CUDA MPS
configuration; these are stage replicas, not tensor parallelism. Keep the
default deployment for other workloads. This configuration was measured on
a large-memory L20X; it has not been qualified on an 80 GB H100 or other GPUs.
It preserves 25-frame chunks, three frames of left context and five CFM steps.

From the repository root, set `MODEL` to the checkpoint snapshot used by both
the service and benchmark, then create a local overlay:

```bash
cat > minicpmo-turn-c64.yaml <<'YAML'
base_config: vllm_omni/deploy/minicpmo_4_5_turn.yaml
async_chunk: true
session_mode: turn
stages:
  - stage_id: 0
    max_num_seqs: 64
  - stage_id: 1
    max_num_seqs: 64
  - stage_id: 2
    max_num_seqs: 64
platforms:
  cuda:
    connectors:
      connector_of_shared_memory:
        extra:
          codec_chunk_frames: 25
          micro_batch_size: 4
          token2wav_runtime_prompt_cache_size: 16
          token2wav_ref_cpu_prefetch_workers: 0
    stages:
      - stage_id: 0
        enable_prefix_caching: false
        speculative_config:
          method: ngram
          num_speculative_tokens: 7
          prompt_lookup_min: 1
          prompt_lookup_max: 4
      - stage_id: 1
        additional_config:
          minicpmo_talker_refill_coalesce: true
          ar_prefill_admission_min_batch: 4
          ar_prefill_admission_max_wait_ms: 100
          ar_prefill_admission_min_running: 1
      - stage_id: 2
        num_replicas: 4
        devices: "0,0,0,0"
        max_num_seqs: 64
        additional_config:
          generation_min_batch_size: 4
          generation_max_wait_ms: 25
          generation_max_regular_batch: 16
YAML

vllm serve "$MODEL" --omni --trust-remote-code \
  --served-model-name MiniCPM-o-4_5 --deploy-config minicpmo-turn-c64.yaml \
  --stage-init-timeout 1200 --init-timeout 1500 --log-stats
```

Thinker uses seven-token ngram speculation with prefix caching disabled;
Talker retains the inherited K16 codec loop. The existing
`test_minicpmo_4_5_async_prefix` performance case instead removes Thinker
speculation and enables prefix caching. Results from this overlay do not
establish that case's performance.

To reproduce the request sequence, prepare the English
`zhaochenyang20/seed-tts-eval` dataset and the dependencies used by the
[Seed-TTS evaluator](../../vllm_omni/benchmarks/data_modules/seed_tts_eval.py).
Set `SEED_TTS_DATA` to the dataset directory and give the evaluator the same
GPU visibility as the service.
Run all four phases against the same freshly started service, with no extra
requests between phases. C64 scoring starts after the timed request phase.

```bash
RESULTS=results-r1
export SEED_TTS_EVAL_DEVICE=cuda:0
export SEED_TTS_SIM_EVAL=1 SEED_TTS_SIM_DEVICE=cuda:0
export SEED_TTS_UTMOS_EVAL=1 SEED_TTS_UTMOS_DEVICE=cuda:0
export SEED_TTS_WER_SAVE_AUDIO_DIR="$RESULTS/c64-audio"

for phase in '1 32 2' '16 256 16' '32 512 32' '64 1088 0'; do
  read -r concurrency prompts warmups <<< "$phase"
  quality=()
  if [ "$concurrency" -eq 64 ]; then
    quality=(--seed-tts-wer-eval --seed-tts-wer-save-items)
  fi
  vllm bench serve --omni --model MiniCPM-o-4_5 --tokenizer "$MODEL" \
    --trust-remote-code --host 127.0.0.1 --port 8000 \
    --backend openai-chat-omni --endpoint /v1/chat/completions \
    --dataset-name seed-tts --dataset-path "$SEED_TTS_DATA" --seed-tts-locale en \
    --no-oversample --disable-shuffle --seed 0 --request-rate inf \
    --num-prompts "$prompts" --max-concurrency "$concurrency" \
    --num-warmups "$warmups" --omni-fail-fast-on-timeout \
    --ready-check-timeout-sec 0 \
    --extra-body '{"modalities":["text","audio"],"chat_template_kwargs":{"enable_thinking":false,"use_tts_template":true}}' \
    --percentile-metrics ttft,tpot,e2el,audio_ttfp,audio_rtf,audio_duration \
    --save-result --save-detailed --result-dir "$RESULTS" \
    --result-filename "c${concurrency}-n${prompts}.json" "${quality[@]}"
done
```

Repeat with a fresh service and a separate results directory. Each complete
sweep submits 1,938 HTTP requests, including warmups, and scores all 1,088
C64 utterances. Preserve every repeat and inspect request/scoring failures
alongside RTF, WER and SIM.

## References

- [Two-card Ascend features and serving](MiniCPM-o-4_5-Ascend.md).

- Default deploy configs (auto-loaded by HF `model_type=minicpmo` +
  `hf_config.version="4.5"`):
    - Default single-GPU compatibility layout (auto-loaded):
    [`vllm_omni/deploy/minicpmo_4_5.yaml`](../../vllm_omni/deploy/minicpmo_4_5.yaml)
    - Recommended 2-GPU continuous-batching layout:
    [`vllm_omni/deploy/minicpmo_4_5_2gpu.yaml`](../../vllm_omni/deploy/minicpmo_4_5_2gpu.yaml),
    - 3-GPU layout:
    [`vllm_omni/deploy/minicpmo_4_5_3gpu.yaml`](../../vllm_omni/deploy/minicpmo_4_5_3gpu.yaml)
    - 8x RTX 4090 layout:
    [`vllm_omni/deploy/minicpmo_4_5_8x4090.yaml`](../../vllm_omni/deploy/minicpmo_4_5_8x4090.yaml)
- Online examples (Realtime CLI demo, browser client, barge-in client,
  chat-completions client, curl script, Gradio demo):
  [`examples/online_serving/minicpmo/`](../../examples/online_serving/minicpmo/)
- Duplex API and Python client docs:
  [`docs/serving/realtime_duplex_api.md`](../../docs/serving/realtime_duplex_api.md)
- Offline end-to-end example:
  [`examples/offline_inference/minicpmo/`](../../examples/offline_inference/minicpmo/)
- Pipeline / talker source:
  [`vllm_omni/model_executor/models/minicpmo_4_5/`](../../vllm_omni/model_executor/models/minicpmo_4_5/)
- Stage-input processors (thinker → talker and talker → Code2Wav):
  [`vllm_omni/model_executor/stage_input_processors/minicpmo_4_5_omni.py`](../../vllm_omni/model_executor/stage_input_processors/minicpmo_4_5_omni.py)
- Upstream model card:
  [`openbmb/MiniCPM-o-4_5`](https://huggingface.co/openbmb/MiniCPM-o-4_5)
- Integration PR:
  [vllm-project/vllm-omni#3642](https://github.com/vllm-project/vllm-omni/pull/3642)

## Hardware Support

Four hardware layouts ship with deploy configs. Every layout uses the
same strict three-stage topology. The Talker emits codec chunks only;
Code2Wav consumes them through a shared-memory async connector.

| Layout | Thinker | Talker | Code2Wav | Typical hardware |
| --- | --- | --- | --- | --- |
| 1-GPU (default) | GPU 0 | GPU 0 | GPU 0 | 1x large-memory GPU |
| 2-GPU | GPU 0 | GPU 1 | GPU 1 | 2x large-memory GPU |
| 3-GPU | GPU 0 | GPU 1 | GPU 2 | 3x GPU |
| 8x RTX 4090 24GB | GPU 0–3 (TP=4) | GPU 4 | GPU 5 | 8x RTX 4090 consumer |
| 3x Intel XPU 32GB (overlay) | XPU 0 | XPU 1 | XPU 2 | 3x Intel Arc Pro B70 |

### Default model runner

The default CUDA deployment runs all three stages on Model Runner V2. The
Talker uses FlashAttention and decodes up to sixteen codec frames per K-step.
`minicpmo_4_5_turn.yaml` inherits these settings for ordinary HTTP serving.

CUDA turn serving inherits Thinker ngram speculation and disabled prefix
caching, and passes the completed Thinker payload to the Talker. The Talker
streams codec chunks to Code2Wav. Model Runner V2 is the only supported runner
with vLLM 0.34; a custom overlay that selects V1 is rejected.

Stage-0 speculative decoding (including n-gram) cannot be combined with the
stage-output prefix cache. Existing CUDA turn overlays that enable speculation
must also set stage 0 `enable_prefix_caching: false` under `platforms.cuda`;
otherwise initialization raises an error asking to disable prefix caching.
Setting it only at stage level does not override an explicit platform entry.

The output cache also needs host RAM: its persistent CPU mirror has the same
number of blocks as the Thinker KV pool, with no independent block limit.
It stores hidden states, `latent`, token ids and positions. Temporary GPU rows
awaiting a host copy use a 512 MiB flush threshold, not a hard allocation cap.
The H200 turn profile's 4 GiB Talker KV reservation does not budget these buffers.
See [cache memory sizing](../../docs/design/minicpm_o45_mrv2_performance.md#turn-prefix-cache-memory)
before enabling large Thinker KV pools or increasing concurrency.

### Migration from the fused deployment

MiniCPM-o 4.5 now requires the three-stage topology: the Talker owns
request-local codec generation and Code2Wav owns waveform state and
reference-voice prompt features. `minicpmo_4_5.yaml` remains the stable
single-GPU entry point; `minicpmo_4_5_2gpu.yaml` is the recommended
two-GPU profile. The removed fused two-stage implementation is not retained as
a fallback because it would duplicate state machines and correctness paths.

### Graph execution

Graph boundaries follow each stage's state model:

| Stage | Graph mode on Ascend | Eager boundary |
| --- | --- | --- |
| 0 Thinker | vLLM `PIECEWISE` | multimodal preprocessing and output routing |
| 1 Talker | vLLM `PIECEWISE` | conditioning preprocessing, codec sampling, request-state updates |
| 2 Code2Wav | inner exact-shape NPUGraph for the CFM DiT estimator | encoder, timestep embedding, HiFT/RNG, request parsing, stream-state commit |

Stage 2 keeps `enforce_eager: true` for the generation runner because its
Python request metadata and per-request cache dictionaries are not valid
outer-graph inputs. The backend captures only the deterministic CFM DiT
estimator, with an exact graph key for each tensor shape. Timestep embedding
stays eager because the upstream implementation creates a CPU frequency tensor;
HiFT stays eager because it generates random phase. The graph cache stores up
to 32 entries by default, after which unseen shapes run eagerly.

An ACL graph capture failure is fatal to that Stage-2 process because older
torch-npu releases can leave allocator and RNG capture state invalid. Restart
the service after a capture failure. To run without capture, set
`code2wav_enable_npu_graph: false` under the Stage-2
`platforms.npu.stages[].additional_config` block before startup. Tune the cache
limit there with `code2wav_max_npu_graphs`. Graph mode also requires
`ASCEND_LAUNCH_BLOCKING` to be unset or set to `0`.

The inner NPUGraph is independent of the outer runner setting. Leave
`enforce_eager` disabled on stages 0 and 1 to use `PIECEWISE` replay there.

## GPU

### 1 x GPU (default — single command)

The default
[`vllm_omni/deploy/minicpmo_4_5.yaml`](../../vllm_omni/deploy/minicpmo_4_5.yaml)
co-locates Thinker, codec-only Talker, and Code2Wav on GPU 0. Their
`gpu_memory_utilization` budgets are 0.55, 0.15, and 0.15. The remaining
device memory is left available for runtime workspaces such as the HiFi-GAN
vocoder's cuDNN kernels. All stages admit
up to four sequences. Startup video profiling is bounded to 32 frames per
video. Use the two-GPU profile for production throughput.

#### Environment

- OS: Linux
- Python: 3.10+
- vLLM / vLLM-Omni: >= 0.21.0 (or current `main`)
- Code2Wav dep: `step-audio2==1.0.0` (see Notes for why this is
  required and how to install it)

#### Command

```bash
vllm serve openbmb/MiniCPM-o-4_5 --omni \
    --trust-remote-code \
    --chat-template vllm_omni/transformers_utils/chat_templates/minicpmo45_native.jinja \
    --chat-template-content-format openai \
    --host 0.0.0.0 --port 8099
```

Run these commands from the repository root. The bundled chat template
matches the Hugging Face `chat(omni_mode=True)` content layout: media and text
parts are concatenated without adding separators, while whitespace explicitly
included in a text part is preserved. This matters for speech generation because
an inserted newline changes the Thinker condition passed to Talker. For image
questions, place the image before the question, as in the native image-chat
layout. Continue to request `use_tts_template: true` and
`enable_thinking: false` for spoken answers.

The deploy config is auto-loaded by the model registry — no
`--deploy-config` flag needed for this default single-GPU layout.

For the recommended two-GPU layout, add:

```bash
--deploy-config vllm_omni/deploy/minicpmo_4_5_2gpu.yaml
```

#### Performance comparison

Compare text-only and text+audio separately. Text-only isolates Thinker
generation; text+audio also schedules Talker and Code2Wav. The following full
Daily-Omni runs used the same two GPUs, 1197 samples, concurrency 10, and
identical `enable_thinking=false` / `use_tts_template=true` request settings.
The `origin/main` fused Talker ran eager because its graph capture copied an
unpinned CPU metadata tensor.

| Metric | `origin/main` two-stage | Three-stage batching |
| --- | ---: | ---: |
| Accuracy | 64.83% | 64.83% |
| Throughput | 0.62 req/s | 1.97 req/s |
| Mean E2EL | 16.17 s | 5.07 s |
| Mean serving TTFT | 0.92 s | 1.28 s |
| Mean audio TTFP | 16.17 s | 3.24 s |
| Mean audio RTF | 5.97 | 2.11 |
| Stage 0 mean TPOT / ITL | 8.27 / 8.27 ms | 40.08 / 40.11 ms |
| Stage 0 median TPOT / ITL | 7.23 / 7.24 ms | 7.43 / 7.53 ms |

The split pipeline improves throughput 3.19x and lowers audio TTFP by 80%.
Isolating the Thinker on GPU 0 also removes the prior single-GPU TPOT
regression: 40.08 ms is slightly better than the pre-rebase report (~44 ms).
Its median TPOT is effectively the same as main; the higher mean is queueing
tail latency because this profile bounds each stage to four sequences while
main's Thinker admits 16. Global TPOT/ITL remains zero when serving emits text
as one aggregated chunk, so the table reports Stage 0 metrics.

#### Verification

**Health and model listing**:

```bash
curl http://localhost:8099/health
curl http://localhost:8099/v1/models
```

**Quick smoke test (text-only output)**:

```bash
curl http://localhost:8099/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "openbmb/MiniCPM-o-4_5",
        "messages": [{"role": "user", "content": "Briefly introduce yourself."}],
        "modalities": ["text"]
    }'
```

**One duplex turn over the Realtime WebSocket** (text + speech stream back
while the session keeps listening):

```bash
python examples/online_serving/minicpmo/realtime_duplex_demo.py \
    --url ws://localhost:8099/v1/realtime?duplex=1 \
    --model openbmb/MiniCPM-o-4_5 \
    --input-wav /path/to/input_16k_mono_pcm16.wav \
    --ref-audio /path/to/MiniCPM-o-Demo/assets/ref_audio/ref_minicpm_signature.wav \
    --output-dir /tmp/minicpmo_realtime_duplex_demo
```

`--ref-audio` is optional for serving: omitting it uses the model-bundled
`assets/HT_ref_audio.wav`; pass a WAV path to override the assistant voice.
The Omni-DuplexEval generation CLI intentionally requires an explicit
reference WAV to keep the assistant voice fixed across benchmark samples.

The demo prints transcript deltas as they arrive and saves the streamed
24 kHz audio to WAV files. The same session shape is available from Python
through `vllm_omni.clients.duplex.DuplexClient` (over the server) or
`vllm_omni.clients.inline_duplex.InlineDuplexClient` (in-process, no server;
`examples/online_serving/barge_in_client.py --inline`).

**Barge-in**: `examples/online_serving/barge_in_client.py` plays a question,
interrupts the answer with a second WAV and checks that the first response is
cancelled and the second one is answered.

**Text + speech in one response over `/v1/chat/completions`** (the headline
4.5 feature, served by the ordinary chat service on the duplex engine). The
model bridge conditions the Talker from the generated assistant span, so the
generic serving layer does not inject MiniCPM-specific template defaults.
`use_tts_template=true` remains supported when explicitly requested:

```bash
curl http://localhost:8099/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "openbmb/MiniCPM-o-4_5",
        "messages": [{"role": "user", "content": "Say hello, then introduce vLLM in one sentence."}],
        "modalities": ["text", "audio"],
        "chat_template_kwargs": {"use_tts_template": true}
    }'
```

When using the OpenAI Python SDK, the same flag can also be sent as
`extra_body={"chat_template_kwargs": {"use_tts_template": True}}`
because the client merges `extra_body` into the request root.

Response carries text in one choice's `message.content` and base64 WAV
in another choice's `message.audio.data` (24 kHz mono, see Notes). With
`modalities: ["text", "audio"]` you typically get two `choices` entries
(one text, one audio).

**Streaming text + speech** (use `--stream`):

```bash
python examples/online_serving/minicpmo/openai_chat_completion_client_for_multimodal_generation.py \
    --query-type text \
    --prompt "Say hello, then introduce vLLM in one sentence." \
    --port 8099 \
    --stream
```

The client prints text deltas as they arrive and saves streamed audio chunks
to WAV files.

**Gradio demo (text + image + audio + video UI)**:

```bash
bash examples/online_serving/minicpmo/run_gradio_demo.sh
# or run the python entry point directly:
python examples/online_serving/minicpmo/gradio_demo.py \
    --minicpmo45-api-base http://localhost:8099/v1 \
    --minicpmo45-model openbmb/MiniCPM-o-4_5 \
    --port 7862
```

Open `http://<host>:7862` and try a text prompt with the **"Generate
speech output (TTS)"** checkbox on / off.

**Turn-based generation** is also available offline
(`examples/offline_inference/minicpmo/`, `Omni.generate`).

The Daily-Omni numbers above were measured on the `/v1/chat/completions`
route.

#### Notes

- Memory budget: Thinker, Talker, and Code2Wav reserve 0.55, 0.15, and
  0.15 of GPU 0. The larger Thinker share protects its multimodal KV cache,
  while the unreserved memory remains available to runtime kernels; all three
  model processes still share one CUDA device.
- `--trust-remote-code` is required — the HF repo ships a custom
  `MiniCPMO` config / model class.
- Stage 0 Thinker and Stage 1 Talker enable vLLM CUDA Graphs. Stage 2 keeps its
  request orchestration eager while using inner CFM and HiFT CUDA Graphs. On
  Ascend, the exact-shape CFM DiT estimator instead uses inner NPUGraph replay.
- All default stages use `max_num_seqs: 4` to reduce cross-process GPU
  contention. Talker AR
  state and Code2Wav caches are request-owned; Code2Wav batches only
  exact-shape-compatible chunks and does not fall back to serial decode.
- `limit_mm_per_prompt.video.num_frames: 32` bounds startup dummy profiling,
  not runtime media decoding. Use `media_io_kwargs.video.num_frames` when a
  matching URL/file video sampling limit is required.
- `StageRequestStats.batch_size` is a request-scoped placeholder, not the
  scheduler's execution batch.
- Single-GPU co-location trades throughput for hardware density: Stage 0/1
  CUDA Graph replay and Stage 2 vocoder kernels compete across three CUDA
  contexts. Use the 8x4090 config or a custom multi-GPU mapping for
  throughput-sensitive serving.

### 8 x RTX 4090 24GB (consumer-GPU layout)

Use
[`vllm_omni/deploy/minicpmo_4_5_8x4090.yaml`](../../vllm_omni/deploy/minicpmo_4_5_8x4090.yaml)
on an 8x RTX 4090 host. Thinker uses 4-way TP across GPUs 0–3
(`~85 %` mem each ≈ 20.4 GiB/card), Talker uses GPU 4, and Code2Wav
uses GPU 5. GPUs 6–7 are left free.

#### Command

```bash
vllm serve openbmb/MiniCPM-o-4_5 --omni \
    --deploy-config vllm_omni/deploy/minicpmo_4_5_8x4090.yaml \
    --trust-remote-code \
    --chat-template vllm_omni/transformers_utils/chat_templates/minicpmo45_native.jinja \
    --chat-template-content-format openai \
    --host 0.0.0.0 --port 8099
```

#### Notes

- `max_model_len` is capped at 4096 in this layout — 8192 still OOMs on
  4090s. Raise it if your cards have more headroom (e.g. 4090 D /
  custom 32 GB SKUs), but verify with a long-prompt run before
  promoting.
- All other knobs match the single-GPU section; the only difference is
  the per-card memory pressure on the thinker shards.

## Intel XPU

`minicpmo_4_5.yaml` sets `platforms.xpu.model_runner: v2`, so on XPU all three
stages build on Model Runner V2, as on CUDA. Thinker and Talker capture XPU
graphs (`PIECEWISE` + `FULL`). Code2Wav keeps its HiFT/CFM device graphs
disabled on XPU and runs them eagerly.

### 1 x Intel Arc Pro B70 32GB: default profile does not fit

The unmodified default profile starts on MRv2 on one 32 GB Arc Pro B70, but
Stage 0 runs out of device memory in its encoder profile run. That profile is
sized for one large-memory GPU (0.55 utilization, 64 images / 64 audios per
prompt, 16k batched tokens). No single-card XPU configuration has been
validated.

### 3 x Intel Arc Pro B70 32GB (validated)

This overlay keeps `minicpmo_4_5.yaml` as its base, so the XPU runner
selection comes from the default profile. It puts each stage on its own card
and lowers the Stage-0 limits:

```yaml
# minicpmo_4_5_b70_3card.yaml
base_config: vllm_omni/deploy/minicpmo_4_5.yaml
pipeline: minicpmo_4_5
stages:
  - stage_id: 0
    devices: "0"
    gpu_memory_utilization: 0.92
    max_model_len: 8192
    max_num_batched_tokens: 8192
    limit_mm_per_prompt: {image: 16, audio: 16, video: 1}
  - stage_id: 1
    devices: "1"
    gpu_memory_utilization: 0.5
  - stage_id: 2
    devices: "2"
    gpu_memory_utilization: 0.5
```

```bash
ZE_AFFINITY_MASK=0,1,2 vllm-omni serve openbmb/MiniCPM-o-4_5 --omni \
    --trust-remote-code \
    --deploy-config minicpmo_4_5_b70_3card.yaml --port 8099
```

With vLLM 0.34.0+xpu and torch 2.15.0+xpu, the server became healthy in about
140 s. A realtime duplex session on OmniInteract `1q1a` completed with text and
streamed speech, 100% streaming continuity, and no server errors.

## Notes (applies to all layouts)

- **Code2Wav dependency**: Stage 2 runs the in-tree Step-Audio2 Token2Wav
  core, whose checkpoint `flow.yaml` instantiates `cosyvoice2.*` classes. The
  top-level `cosyvoice2` package comes from PyPI `step-audio2` (the version
  pinned in `pyproject.toml`):

  ```bash
  pip install step-audio2==1.0.0
  ```

  The previously documented `stepaudio2-minicpmo` package is not a
  substitute: it ships `cosyvoice2` only as `stepaudio2.cosyvoice2`, so with
  that package alone Stage 2 fails at load with
  `ImportError: There is no such class as cosyvoice2.flow.flow.CausalMaskedDiffWithXvec`.
  Do not co-install the two; both provide a top-level `stepaudio2` package.

- **TTS conditioning**: the MiniCPM stage bridge can condition speech from
  the generated assistant span without changing shared serving code.
  `chat_template_kwargs.use_tts_template=true` remains supported when an
  explicit `<|tts_bos|>` boundary is desired. For **curl**, put
  `chat_template_kwargs` at the request root; the OpenAI Python SDK may use
  `extra_body` because it flattens those fields into the root.

- **Reference voice**: request audio is carried on the first codec chunk.
  Code2Wav owns the temporary prompt WAV and prompt-feature cache, and removes
  both when the stream ends.

- **Reference prefetch** (turn requests with `async_chunk`): Stage 2 can
  prepare a new reference voice in its idle steps before the first codec
  chunk arrives, which shortens the first audio packet for a reference that
  misses the prompt cache. It is a low-concurrency first-audio optimization,
  not a batching or duplex throughput feature. Set these switches in the
  connector's `extra` block:
    - `token2wav_ref_prefetch` (default `true`): prefetch the reference WAV and
      prompt features. A prefetch step runs only when Stage 2 has no live
      stream and exactly one reference is waiting, so at higher concurrency it
      mostly stays idle. A chunk that becomes ready while a prefetch step runs
      waits for that step (about 0.1 s on an H100 for a cold reference).
      Duplex sessions and resumable requests are not prefetched.
    - `token2wav_ref_prefetch_setup` (default `false`): also warm the
      Token2wav setup state. This saves more first-audio time, but its GPU
      work slows the Stage-0 thinker when all stages share one GPU (about +16%
      text TTFT at concurrency 1 on an H100), so it is off by default.

- **Talker sampling**: codec-token sampling reads the checkpoint `tts_config`
  and defaults to deterministic seed 42. Stage-1 deploy sampling parameters
  control only vLLM's binary continue/stop token.

- **Output audio**: 24 kHz mono. On `/v1/chat/completions` it is base64 WAV
  inside the OpenAI-style `message.audio.data` (the Gradio demo's WAV player
  decodes this automatically); on a duplex session it streams as base64
  `response.audio.delta` events; offline `Omni.generate` returns WAV.
- **Response choices**: on `/v1/chat/completions` text and audio are separate
  choices. SDK clients should select the choice whose `message.audio.data` is
  populated rather than assuming `choices[0]` contains audio.

- **Routing**: MiniCPM-o 4.5 and 2.6 both ship `architectures=
  ["MiniCPMO"]` in HF config; routing is disambiguated by
  `hf_config.version == "4.5"` via the
  `hf_config_predicate` on the 4.5 pipeline. A 2.6 checkpoint loaded
  with this recipe's `--deploy-config` will be rejected at startup
  rather than silently misrouted.

- **Async chunking**: enabled in all deploy configs. Talker sends
  25-code chunks with three-code left context to Code2Wav through
  `SharedMemoryConnector`; terminal chunks flush held lookahead state.
