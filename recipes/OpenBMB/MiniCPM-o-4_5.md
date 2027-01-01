# MiniCPM-o 4.5

> Online full-duplex and chat-completions serving, and offline inference, for omni multimodal chat
> (text / image / audio / video → text + 24 kHz speech)

## Summary

- Vendor: OpenBMB
- Model: [`openbmb/MiniCPM-o-4_5`](https://huggingface.co/openbmb/MiniCPM-o-4_5)
- Task: Omni multimodal chat — accepts text / image / audio / video input;
  emits text and 24 kHz mono speech in the same response
- Mode: Online full-duplex serving over the OpenAI Realtime protocol
  (`/v1/realtime?duplex=1`), the OpenAI-compatible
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
on logical GPU 0, enables grouped reference setup and Flow FP16, and keeps
Thinker prefix caching disabled in Duplex mode. Measurements used private CUDA
MPS and one large-memory L20X; performance on other GPU models requires validation.
The CUDA profile also drops unused upstream CFM attention buffers before
placing Code2Wav on the device; its batched backend owns the active caches.

```bash
vllm serve openbmb/MiniCPM-o-4_5 --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/minicpmo_4_5_turn.yaml
```

See the [performance contract](../../docs/design/minicpm_o45_turn_performance.md#seed-tts-experimental-optimization-bundle)
for controls and performance-evidence limits. CPU background
reference extraction remains disabled because it regressed the C16 screen.

## Single-GPU CUDA defaults

The shared CUDA defaults use two Code2Wav processes on logical GPU 0 through CUDA
MPS, 64 sequences per stage, seven-token Thinker ngram speculation, and the
Talker's K16 codec loop. They retain 25-frame chunks, three frames of left
context and five CFM steps. NPU and other platforms retain their own settings.
Turn serving inherits the two-replica layout. The H200 duplex profile selects
four Code2Wav replicas. GPU-specific capacity and performance still need validation.
The scheduler has no additional regular-batch cap. Both commands run without a tuning overlay.

```bash
# Automatic deployment selection: realtime duplex and ordinary HTTP chat.
vllm serve "$MODEL" --omni --trust-remote-code

# Ordinary turn engine.
vllm serve "$MODEL" --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/minicpmo_4_5_turn.yaml
```

Successful starts in the shared-host L20X screen took 564–736 seconds,
sometimes exceeding the default 600-second global initialization timeout.
If startup reaches this limit, add the existing `--stage-init-timeout 1200
--init-timeout 1500` options to either command. These extend startup waiting
only; they do not change serving performance settings.

On the measured L20X, an earlier four-replica automatic deployment reached a sampled
whole-device serving peak of 82,378 MiB (80.447 GiB), from startup through
generation and excluding later quality scoring. This is not a universal
minimum-memory requirement; deployment on an 80GB GPU has not been qualified.

Set `MODEL` to the same checkpoint snapshot for the service and benchmark.
The realtime session limit remains 16; ordinary HTTP requests use the stage
queues. Streaming-audio graph batch buckets follow that session limit, capped
at 32 unless `duplex_audio_encoder_cuda_graph_batch_sizes` explicitly sets
the buckets. The HTTP benchmark below measures generated-audio RTF, not realtime
`busy_rtf` or `stall_ratio`. The `test_minicpmo_4_5_async_prefix` performance
case explicitly removes Thinker speculation and enables prefix caching, so
its server overrides select a different configuration.

Prepare the English `zhaochenyang20/seed-tts-eval` dataset and set
`SEED_TTS_DATA` to its directory. Run the sweep against one fresh server.
C1, C4, C16 and C32 run in order with 2, 4, 16 and 32 warmup requests.
The two C64 passes then reuse that server with zero additional warmups.
Average `mean_audio_rtf` from `c64-r1.json` and `c64-r2.json` after checking
all 1,088 requests produced audio in each pass.

```bash
RESULTS=results
mkdir -p "$RESULTS"

bench_seed_tts() {
  local concurrency=$1 prompts=$2 warmups=$3 result=$4
  shift 4
  vllm bench serve --omni --model "$MODEL" --tokenizer "$MODEL" \
    --trust-remote-code --host 127.0.0.1 --port 8000 \
    --backend openai-chat-omni --endpoint /v1/chat/completions \
    --dataset-name seed-tts --dataset-path "$SEED_TTS_DATA" --seed-tts-locale en \
    --no-oversample --disable-shuffle --seed 0 --request-rate inf \
    --num-prompts "$prompts" --max-concurrency "$concurrency" \
    --num-warmups "$warmups" --ready-check-timeout-sec 0 \
    --extra-body '{"modalities":["text","audio"],"chat_template_kwargs":{"enable_thinking":false,"use_tts_template":true}}' \
    --percentile-metrics ttft,tpot,e2el,audio_ttfp,audio_rtf,audio_duration \
    --save-result --save-detailed --result-dir "$RESULTS" \
    --result-filename "$result" "$@"
}

bench_seed_tts 1 32 2 c1.json
bench_seed_tts 4 32 4 c4.json
bench_seed_tts 16 256 16 c16.json
bench_seed_tts 32 512 32 c32.json
bench_seed_tts 64 1088 0 c64-r1.json
bench_seed_tts 64 1088 0 c64-r2.json
```

Run quality scoring as a separate pass after the timing sweep. Install the
[Seed-TTS evaluator](../../vllm_omni/benchmarks/data_modules/seed_tts_eval.py)
dependencies and set the evaluation devices to match your GPU visibility.

```bash
(
  export SEED_TTS_EVAL_DEVICE=cuda:0
  export SEED_TTS_SIM_EVAL=1 SEED_TTS_SIM_DEVICE=cuda:0
  export SEED_TTS_UTMOS_EVAL=1 SEED_TTS_UTMOS_DEVICE=cuda:0
  export SEED_TTS_WER_SAVE_AUDIO_DIR="$RESULTS/c64-audio"
  bench_seed_tts 64 1088 0 quality-n1088.json \
    --seed-tts-wer-eval --seed-tts-wer-save-items
)
```

## References

- [Single-card Ascend 950DT serving](MiniCPM-o-4_5-NPU-950DT.md).
- [Two-card Ascend features and serving](MiniCPM-o-4_5-Ascend.md).

- Default deploy configs (auto-loaded by HF `model_type=minicpmo` +
  `hf_config.version="4.5"`):
    - Default single-GPU compatibility layout (auto-loaded):
    [`vllm_omni/deploy/minicpmo_4_5.yaml`](../../vllm_omni/deploy/minicpmo_4_5.yaml)
    - Recommended 2-GPU continuous-batching layout:
    [`vllm_omni/deploy/minicpmo_4_5_2device.yaml`](../../vllm_omni/deploy/minicpmo_4_5_2device.yaml),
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

CUDA Turn enables Thinker Ngram and native KV prefix caching. It passes the
completed Thinker payload to the Talker. The Talker
streams codec chunks to Code2Wav. Model Runner V2 is the only supported runner
with vLLM 0.34.

For streaming chat with audio output, the opt-in
[`minicpmo_4_5_turn_chunked.yaml`](../../vllm_omni/deploy/minicpmo_4_5_turn_chunked.yaml)
starts the Talker on the first 10 reply tokens instead of the completed reply,
so first audio no longer grows with the reply length. It is validated on CUDA
only. The early start needs the reply's `<|tts_bos|>`: send
`"chat_template_kwargs": {"use_tts_template": true}` with the request, or the
whole reply waits for the Thinker. It also drops the Talker's 50-code floor for
every request, non-streaming ones included, so short replies sound different
from `minicpmo_4_5_turn.yaml`.

```bash
vllm serve openbmb/MiniCPM-o-4_5 --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/minicpmo_4_5_turn_chunked.yaml \
  --chat-template vllm_omni/transformers_utils/chat_templates/minicpmo45_native.jinja \
  --chat-template-content-format openai

curl -N http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "openbmb/MiniCPM-o-4_5",
    "messages": [{"role": "user", "content": "Tell me a short story about a lighthouse keeper."}],
    "modalities": ["text", "audio"],
    "stream": true,
    "chat_template_kwargs": {"use_tts_template": true}
  }'
```

Its Talker has 16 GiB of KV, 12 GiB more than `minicpmo_4_5_turn.yaml`, so 64
long replies fit at once. On a smaller GPU lower `max_num_seqs` and
`kv_cache_memory_bytes` of stage 1 together (256 MiB per request); a request
past `max_num_seqs` waits for a slot before its first audio. Many long replies
at once slow each other down: with 12 to 32 on one H100 each took 15-60% longer
to finish than on `minicpmo_4_5_turn.yaml`, and short replies among them got
their first audio 0.1-0.8 s later. See
[the chunked handoff](../../docs/design/minicpm_o45_turn_performance.md#turn-mode-chunked-talker-handoff).

With speculation enabled, the Thinker reuses only native KV blocks. Removing
stage-0 speculation also enables caching of Thinker outputs when prefix caching
is on. To disable both caches, set stage 0 `enable_prefix_caching: false` under
`platforms.cuda`.

The stage-output cache also needs host RAM: its persistent CPU mirror has the same
number of blocks as the Thinker KV pool, with no independent block limit.
It stores hidden states, `latent`, token ids and positions. Temporary GPU rows
awaiting a host copy use a 512 MiB flush threshold, not a hard allocation cap.
The 4 GiB CUDA Talker KV reservation does not budget these Thinker buffers.
See [cache memory sizing](../../docs/design/minicpm_o45_turn_performance.md#turn-prefix-cache-memory)
before enabling large Thinker KV pools or increasing concurrency.

### Migration from the fused deployment

MiniCPM-o 4.5 now requires the three-stage topology: the Talker owns
request-local codec generation and Code2Wav owns waveform state and
reference-voice prompt features. `minicpmo_4_5.yaml` remains the stable
single-GPU entry point; `minicpmo_4_5_2device.yaml` is the recommended
two-GPU profile. The removed fused two-stage implementation is not retained as
a fallback because it would duplicate state machines and correctness paths.

Update launch scripts that used the former `2gpu` filename to the `2device`
path above. For streaming text and audio requests on CUDA and Ascend, Turn
returns Thinker text deltas while preserving the full Talker input. Client
TTFT measures the first text delta in Turn and the completed Thinker text in
Duplex. Compare TTFT within the same mode and use audio TTFP for the first
audio packet.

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
--deploy-config vllm_omni/deploy/minicpmo_4_5_2device.yaml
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

- The CUDA deployment sets explicit Thinker/Talker KV pools of 8/4 GiB and
  places two Code2Wav replicas on the same device (four in turn/H200 profiles).
  Weights, CUDA graphs and
  runtime workspaces also consume memory; see the measured capacity limits above.
- `--trust-remote-code` is required — the HF repo ships a custom
  `MiniCPMO` config / model class.
- Stage 0 Thinker and Stage 1 Talker enable vLLM CUDA Graphs. Stage 2 keeps its
  request orchestration eager while using inner CFM and HiFT CUDA Graphs. On
  Ascend, the exact-shape CFM DiT estimator instead uses inner NPUGraph replay.
- The CUDA deployment uses `max_num_seqs: 64` per stage. Talker AR state and
  Code2Wav caches remain request-owned when compatible chunks are batched.
- Use `media_io_kwargs.video.num_frames` to configure runtime video sampling;
  multimodal profiling limits do not set the runtime decoding limit.
- `StageRequestStats.batch_size` is a request-scoped placeholder, not the
  scheduler's execution batch.
- Single-GPU co-location trades throughput for hardware density: Stage 0/1
  CUDA Graph replay and Stage 2 vocoder kernels compete on the same GPU.
  Use the 8x4090 config or a custom multi-GPU mapping for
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

All three stages in `minicpmo_4_5.yaml` use Model Runner V2 on XPU. Thinker and Talker capture XPU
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
