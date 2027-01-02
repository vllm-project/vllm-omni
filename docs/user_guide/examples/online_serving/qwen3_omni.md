# Qwen3-Omni: Online serving

Source <https://github.com/vllm-project/vllm-omni/tree/main/examples/online_serving/qwen3_omni>.

## 🛠️ Installation

Please refer to [README.md](https://github.com/vllm-project/vllm-omni/tree/main/README.md)

## Run examples (Qwen3-Omni)

### Launch the Server

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091
```

The default two-GPU CUDA launch enables high-concurrency speech tuning.
The Thinker and Code2Wav share GPU 0 through MPS. The Talker runs on GPU 1.
The Thinker uses a 0.92 memory fraction. The decoder keeps 64 streams of
codec history. All stages need a shared Linux `/dev/shm` tmpfs with
`O_TMPFILE` support and access to `/proc/self/fd`.

An overlay can set the Talker's `compilation_config` and Code2Wav's device
and memory budget directly under `stages`. For example, this overlay disables
Talker graphs and moves Code2Wav to GPU 1.

```yaml
base_config: /absolute/path/to/vllm_omni/deploy/qwen3_omni_moe.yaml
stages:
  - stage_id: 1
    compilation_config:
      cudagraph_mode: NONE
      custom_ops: ["+rotary_embedding"]
  - stage_id: 2
    devices: "1"
    gpu_memory_utilization: 0.10
```

An explicit Talker compilation block replaces its default prefill sizes.
Use `platforms.cuda.stages` for CUDA-only overrides. If you raise the Thinker
budget, account for Code2Wav's 0.06 on GPU 0 unless you also move it.

For a single H200, use `--deploy-config vllm_omni/deploy/qwen3_omni_moe_h200.yaml`
with an external MPS daemon. The CUDA memory fractions are 0.60 for the
Thinker, 0.22 for the Talker and 0.06 for Code2Wav.

For a local deployment with multiple API frontend processes sharing one set
of stage engines, add `--api-server-count`:

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni \
    --api-server-count 2 --port 8091
```

This mode supports local EngineCore stages with one local process group per
replica, including stages configured with multiple `num_replicas`. Headless,
remote, diffusion, intra-replica data-parallel, and Ray stage deployments
remain single-frontend.

To reload or reset Talker or Code2Wav weights with multiple API frontends,
set `talker_first_audio: false` in the connector's `extra` configuration at startup.

The default deployment configuration situated at `vllm_omni/deploy/qwen3_omni_moe.yaml` is resolved and loaded
automatically via the model registry, obviating the necessity for the `--deploy-config` flag in standard deployment topologies.
The bundled Qwen3-Omni setup explicitly sets `moe_backend: triton` for the Thinker and Talker stages. This keeps
both stages on vLLM's Triton unquantized MoE path and avoids the unstable FlashInfer CUTLASS unquantized MoE path on
some GPUs.
Asynchronous chunk streaming is **enabled by default** within the bundled configuration.
On CUDA and NPU the same file selects model runner v2 for all three stages. The Thinker prefix cache is enabled on CUDA only; the Talker and Code2Wav keep prefix caching disabled.

All three CUDA stages set `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` to
reduce memory fragmentation as batch sizes change. The duplex and single-H200
profiles inherit this setting. It replaces the same shell variable in each stage.
To use custom allocator options, edit the `env` entries under `platforms.cuda.stages`.

For a three-NPU launch and a speech round trip, see the
[Qwen3-Omni recipe for Ascend A5 (950DT)](https://github.com/vllm-project/vllm-omni/blob/main/recipes/Qwen/Qwen3-Omni-NPU-950DT.md).

The bundled NPU Thinker sets `HCCL_OP_EXPANSION_MODE: AIV` in its stage `env`.
The duplex profile inherits this setting. It takes precedence over the shell environment
for the Thinker at any tensor parallel size. To use another mode, change the value in
`platforms.npu.stages` for stage 0 in your deploy YAML. Remove the key to inherit the shell setting.

On Ascend NPU, the first audio request can stall ongoing text decoding while the Thinker
initializes its audio convolutions. To move that work to startup, save this overlay as
`audio-warmup.yaml`, adjust the base path and add `--deploy-config audio-warmup.yaml` to
the launch command.

```yaml
base_config: /absolute/path/to/vllm_omni/deploy/qwen3_omni_moe.yaml
stages:
  - stage_id: 0
    additional_config:
      npu_audio_warmup: true
```

Each Thinker rank runs one silent mel chunk through its audio encoder after the worker's
standard warmup and before the server accepts requests. This adds startup time and is
disabled by default. Leave it disabled for deployments that never accept audio.

The default two-GPU CUDA deployment sends four codec frames in its first packet and 25 in each continuation. Code2Wav renders the first packet. The single-H200, duplex and non-CUDA profiles use the `[1, 2, 4, 8, 16, 25]` ramp. Eligible CUDA Talkers in the ramped profiles can deliver the first frame directly. See the [codec tuning and opt-out settings](../../../design/qwen3_omni_streaming_performance.md) for platform conditions and overrides.
The NPU Thinker and Talker use an Ascend model state for attention metadata while retaining Omni request lifecycle and M-RoPE handling. Code2Wav uses Ascend input batches and forward context with the shared V2 chunk lifecycle. It runs without outer graph padding and copies audio to host synchronously before publishing each output. Code2Wav captures up to 32 exact-shape NPU graphs at startup for its streaming decode windows; other shapes run eagerly and nothing is captured while serving. Set `enforce_eager: true` on stage 2 to disable them.
All AR and generation stages use Model Runner V2.

On B200/B300-class GPUs (SM100/SM103) with cuDNN 9.20.0, Qwen3-Omni
automatically runs Code2Wav in FP32 when its configured precision resolves to
BF16 or FP16. This avoids incorrect low-precision convolutions that can make
streaming audio quiet or distorted at certain decode window lengths
([#8935](https://github.com/vllm-project/vllm-omni/issues/8935)). The fallback
also covers the optional first-frame decoder inside the Talker; Thinker and
Talker generation retain their configured precision. It takes effect before
weight loading and CUDA Graph capture, and logs a warning at startup.

The automatic guard matches **exactly cuDNN 9.20.0** (runtime version `92000`),
the version reported in the issue. Other versions retain the configured
precision; this is not a claim that all other versions are unaffected. The
issue reports successful tests with 9.21.0.82 and 9.24.0.43, but NVIDIA's
[9.21 release notes](https://docs.nvidia.com/deeplearning/cudnn/backend/v9.21.0/release-notes.html)
do not explicitly identify this Conv1d numerical issue as fixed.

The fallback also overrides an **explicit** BF16/FP16 stage dtype. To retain
the requested precision, set the boolean `codec_cudnn_fp32_fallback: false`
in the connector's `extra` settings. For example, save this as `deploy.yaml`
and launch with `--deploy-config deploy.yaml`:

```yaml
base_config: /absolute/path/to/vllm_omni/deploy/qwen3_omni_moe.yaml
connectors:
  connector_of_shared_memory:
    extra:
      codec_cudnn_fp32_fallback: false
```

The bundled profiles share this connector definition, so the setting reaches
both the Code2Wav stage and the Talker's optional decoder copy. For custom
profiles with different connectors, set it on the incoming connector used by
each of those stages. If the two settings differ, Code2Wav decodes the entire
stream, including the first frame. Disabling the fallback can reintroduce the reported
audio corruption; only do so after validating your stack and decode windows.

FP32 increases Code2Wav memory use; latency depends on the selected kernels.
The Instruct checkpoint's 216,016,577 Code2Wav parameters occupy about 412 MiB
in BF16/FP16 and 824 MiB in FP32, an increase of 412 MiB **per decoder copy**.
When the default profile enables Talker first-frame audio, it loads a second
decoder copy in the Talker process. Deployments using Code2Wav for every
frame load one copy. Activations,
cuDNN workspace and CUDA Graph pools need additional memory; these weight-only
figures do not establish the peak memory or that a deployment fits its budgets.

For releases without this automatic fallback, the default separate Code2Wav
stage can be run in FP32 with
`--stage-overrides '{"2": {"dtype": "float32"}}'`.

For Thinker pipeline parallelism, configure `pipeline_parallel_size` and `devices`
on the Thinker stage. Keep Talker and Code2Wav at `pipeline_parallel_size: 1`. The
default asynchronous scheduling and audio chunk streaming can remain enabled.

To explicitly utilize a custom deployment YAML, specify the configuration path:

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091 \
    --deploy-config /path/to/deploy_config_file
```

To serve **thinker-only** (text output, no talker / code2wav loaded) with Instruct
weights, pass the bundled thinker-only deploy YAML. The `pipeline:` key
`qwen3_omni_moe_thinker_only` overrides the HF `enable_audio_output` resolver:

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091 \
    --deploy-config vllm_omni/deploy/qwen3_omni_moe_thinking.yaml
```

Captioner / Thinking checkpoints (`enable_audio_output=false`) still auto-select
the same single-stage pipeline without `--deploy-config`.

For a live `/v1/realtime` session with text replies, use the Thinker-only duplex
profile. It takes speech, `input_image` items and tools, has no audio output, and
serves one session at a time unless `duplex_session.max_sessions` is raised:

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091 \
    --deploy-config vllm_omni/deploy/qwen3_omni_duplex_thinker_only.yaml
```

The full weights alone take about 60 GiB. A 4-bit checkpoint fits on one 24 GB card
with smaller limits. It needs `moe_backend: auto`, because vLLM refuses `triton`, the
default for Qwen3-Omni, for this checkpoint. Save this as `qwen3_omni_24gb.yaml`:

```yaml
base_config: /path/to/vllm-omni/vllm_omni/deploy/qwen3_omni_duplex_thinker_only.yaml
stages:
  - stage_id: 0
    moe_backend: auto
    gpu_memory_utilization: 0.97
    max_model_len: 16384
    max_num_seqs: 1
    max_num_batched_tokens: 2048
    enforce_eager: true
    mm_processor_cache_gb: 1
    limit_mm_per_prompt: {image: 64, audio: 32, video: 0}
    mm_processor_kwargs:
      size: {shortest_edge: 3136, longest_edge: 1048576}
```

```bash
vllm serve Intel/Qwen3-Omni-30B-A3B-Instruct-int4-AutoRound --omni --port 8091 \
    --trust-remote-code --deploy-config qwen3_omni_24gb.yaml
```

For sessions with tools, `history_policy: incremental` keeps recent finished tool
calls in the prompt, see [history policy](../../../design/fullduplex.md#experimental-qwen-history-policy).

The profile carries the CUDA settings of `qwen3_omni_duplex.yaml` for Stage 0. NPU
and XPU need their own Stage 0 overrides, as in `qwen3_omni_moe.yaml`.

### Thinking checkpoint chat template

Serving `Qwen/Qwen3-Omni-30B-A3B-Thinking` with function tools through
`/v1/chat/completions` or the turn-based `/v1/realtime` endpoint requires the
compatibility chat template bundled with vLLM-Omni. From a source checkout:

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Thinking --omni --port 8091 \
    --chat-template vllm_omni/transformers_utils/chat_templates/qwen3_omni_thinking.jinja \
    --reasoning-parser qwen3 \
    --tool-call-parser hermes \
    --enable-auto-tool-choice
```

For an installed package, substitute the path to `qwen3_omni_thinking.jinja`
inside its `vllm_omni/transformers_utils/chat_templates` directory.

### Launch individual stages (stage-based CLI)

Adopt the stage-based CLI architecture to independently instantiate execution processes per functional stage.
The example below pins stages 0 and 2 to GPU 0 and stage 1 to GPU 1 via
`CUDA_VISIBLE_DEVICES`.

#### 1. Stage 0 (Thinker + API server)

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni \
    --port 8091 \
    --stage-id 0 \
    --omni-master-address 127.0.0.1 \
    --omni-master-port 26000
```

#### 2. Stage 1 (Talker)

```bash
CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni \
    --stage-id 1 \
    --headless \
    --omni-master-address 127.0.0.1 \
    --omni-master-port 26000
```

With the default async chunk configuration, the headless Talker reports each
decode step so the API server can track token counts, time to first token and
inter-token latency. Each process reads its own flags. To disable these
statistics and skip routine Talker step reports, add `--disable-log-stats`
to both the Stage 0 and Stage 1 commands. The Talker still sends completion
and control messages.

#### 3. Stage 2 (Code2Wav)

```bash
CUDA_VISIBLE_DEVICES=0 vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni \
    --stage-id 2 \
    --headless \
    --omni-master-address 127.0.0.1 \
    --omni-master-port 26000
```

Add `--deploy-config /path/to/deploy_config_file` to every command if you want
to override the bundled deploy YAML.

For the regular one-process launch, stage-specific CLI tuning is usually done
with `--stage-overrides`, for example:

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091 \
    --stage-overrides '{"1": {"gpu_memory_utilization": 0.5}}'
```

To experiment with another supported MoE backend, set `moe_backend` in the
deployment YAML for both the Thinker and Talker stages. For the stage-based
CLI, pass `--moe-backend` directly on each stage command.

For other stage settings, pass the option on that stage command. For example,
to change its GPU memory utilization:

```bash
CUDA_VISIBLE_DEVICES=1 vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni \
    --stage-id 1 \
    --headless \
    --gpu-memory-utilization 0.5 \
    --omni-master-address 127.0.0.1 \
    --omni-master-port 26000
```

### Send Multi-modal Request

Get into the example folder

```bash
cd examples/online_serving/qwen3_omni
```

#### Send request via python

```bash
python openai_chat_completion_client_for_multimodal_generation.py --query-type use_image --port 8091 --host "localhost"
```

The Python client supports the following command-line arguments:

- `--query-type` (or `-q`): Query type (default: `use_video`). Options: `text`, `use_audio`, `use_image`, `use_video`
- `--model` (or `-m`): Model name/path (default: `Qwen/Qwen3-Omni-30B-A3B-Instruct`)
- `--video-path` (or `-v`): Path to local video file or URL. If not provided and query-type is `use_video`, uses default video URL. Supports local file paths (automatically encoded to base64) or HTTP/HTTPS URLs. Example: `--video-path /path/to/video.mp4` or `--video-path https://example.com/video.mp4`
- `--image-path` (or `-i`): Path to local image file or URL. If not provided and query-type is `use_image`, uses default image URL. Supports local file paths (automatically encoded to base64) or HTTP/HTTPS URLs and common image formats: JPEG, PNG, GIF, WebP. Example: `--image-path /path/to/image.jpg` or `--image-path https://example.com/image.png`
- `--audio-path` (or `-a`): Path to local audio file or URL. If not provided and query-type is `use_audio`, uses default audio URL. Supports local file paths (automatically encoded to base64) or HTTP/HTTPS URLs and common audio formats: MP3, WAV, OGG, FLAC, M4A. Example: `--audio-path /path/to/audio.wav` or `--audio-path https://example.com/audio.mp3`
- `--prompt` (or `-p`): Custom text prompt/question. If not provided, uses default prompt for the selected query type. Example: `--prompt "What are the main activities shown in this video?"`

For example, to use a local video file with custom prompt:

```bash
python openai_chat_completion_client_for_multimodal_generation.py \
    --query-type use_video \
    --video-path /path/to/your/video.mp4 \
    --prompt "What are the main activities shown in this video?"
```

#### Send request via curl

```bash
bash run_curl_multimodal_generation.sh use_image
```

## Modality control

You can control output modalities to specify which types of output the model should generate. This is useful when you only need text output and want to skip audio generation stages for better performance.

### Supported modalities

| Modalities | Output |
| ------------ | -------- |
| `["text"]` | Text only |
| `["audio"]` | Audio only |
| `["text", "audio"]` | Text + Audio |
| Not specified | Text + Audio (default) |

A request with `["audio"]` can also include function tools. If the model calls one,
the response returns it in `tool_calls` and may contain no audio. Text and reasoning
are still omitted.

### Using curl

#### Text only

```bash
curl http://localhost:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
    "messages": [{"role": "user", "content": "Describe vLLM in brief."}],
    "modalities": ["text"]
  }'
```

#### Text + Audio

```bash
response=$(curl -s http://localhost:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen3-Omni-30B-A3B-Instruct",
    "messages": [{"role": "user", "content": "Describe vLLM in brief."}],
    "modalities": ["text", "audio"]
  }')

echo "$response" | jq -r '.choices[0].message.content'
echo "$response" | jq -r '.choices[0].message.audio.data' | base64 -d > output.wav
```

### Using Python client

```bash
python openai_chat_completion_client_for_multimodal_generation.py \
    --query-type use_image \
    --modalities text
```

### Using OpenAI Python SDK

#### Text only

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8091/v1", api_key="EMPTY")

response = client.chat.completions.create(
    model="Qwen/Qwen3-Omni-30B-A3B-Instruct",
    messages=[{"role": "user", "content": "Describe vLLM in brief."}],
    modalities=["text"]
)
print(response.choices[0].message.content)
```

#### Text + Audio

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8091/v1", api_key="EMPTY")

response = client.chat.completions.create(
    model="Qwen/Qwen3-Omni-30B-A3B-Instruct",
    messages=[{"role": "user", "content": "Describe vLLM in brief."}],
    modalities=["text", "audio"]
)
# Text and audio are merged into a single choice
print(response.choices[0].message.content)  # Text response
print(response.choices[0].message.audio)    # Audio response
```

## Streaming Output

If you want to enable streaming output, please set the argument as below. The final output will be obtained just after generated by corresponding stage. We support both text streaming output and audio streaming output. Other modalities can output normally.

```bash
python openai_chat_completion_client_for_multimodal_generation.py \
    --query-type use_image \
    --stream
```

## Run Local Web UI Demo

!!! note "Gradio is an optional dependency"
    The Gradio demo requires the `[demo]` extras. Install them first:

    ```bash
    pip install 'vllm-omni[demo]'
    ```

    For this 0.34 source checkout, follow the
    [source demo dependency instructions](https://docs.vllm.ai/projects/vllm-omni/en/latest/getting_started/installation/#source-development-and-demo-dependencies)
    from the repository root. Build the temporary Gradio wheel and include it
    with `.[demo]` in the same normal install command.

This Web UI demo allows users to interact with the model through a web browser.

### Running Gradio Demo

The Gradio demo connects to a vLLM API server. You have two options:

#### Option 1: One-step Launch Script (Recommended)

The convenience script launches both the vLLM server and Gradio demo together:

```bash
./run_gradio_demo.sh --model Qwen/Qwen3-Omni-30B-A3B-Instruct --server-port 8091 --gradio-port 7861
```

This script will:

1. Start the vLLM server in the background
2. Wait for the server to be ready
3. Launch the Gradio demo
4. Handle cleanup when you press Ctrl+C

The script supports the following arguments:

- `--model`: Model name/path (default: Qwen/Qwen3-Omni-30B-A3B-Instruct)
- `--server-port`: Port for vLLM server (default: 8091)
- `--gradio-port`: Port for Gradio demo (default: 7861)
- `--deploy-config`: Path to custom deploy config YAML file (optional)
- `--server-host`: Host for vLLM server (default: 0.0.0.0)
- `--gradio-ip`: IP for Gradio demo (default: 127.0.0.1)
- `--share`: Share Gradio demo publicly (creates a public link)

#### Option 2: Manual Launch (Two-Step Process)

##### Step 1: Launch the vLLM API server

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091
```

If you have a custom deploy config file:

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091 --deploy-config /path/to/deploy_config_file
```

##### Step 2: Run the Gradio demo

In a separate terminal:

```bash
python gradio_demo.py --model Qwen/Qwen3-Omni-30B-A3B-Instruct --api-base http://localhost:8091/v1 --port 7861
```

Then open `http://localhost:7861/` on your local browser to interact with the web UI.

The gradio script supports the following arguments:

- `--model`: Model name/path (should match the server model)
- `--api-base`: Base URL for the vLLM API server (default: <http://localhost:8091/v1>)
- `--ip`: Host/IP for Gradio server (default: 127.0.0.1)
- `--port`: Port for Gradio server (default: 7861)
- `--share`: Share the Gradio demo publicly (creates a public link)

## DFlash Thinker decoding

DFlash runs on the Thinker. Talker and Code2Wav use their ordinary execution
paths. Native MRv2 resumable speech uses the standard Qwen3-Omni pipeline
with `async_chunk: true`, `async_scheduling: false` on AR stages, Thinker
prefix caching disabled, and `pipeline_parallel_size: 1`. The
`qwen3_omni_moe_resumable` pipeline key selects the same MRv2 transport and
segment handling.

For DFlash speech, set stage 0 `enforce_eager: true` and
`speculative_config.enforce_eager: true` for eager target and drafter execution.
CUDA Graph DFlash speech has an unresolved generated-speech ASR regression.

The native resumable implementation was validated with vLLM 0.33.0 using
Thinker TP1 and TP2. The current main uses vLLM 0.34, so those hardware
results require revalidation on the updated runtime. See the
[validation report](../../../design/qwen3_omni_dflash_validation.md)
for the measured configurations and quality limitations.

For audiovisual speech requests, the Talker context must accommodate the
user-turn rows transferred from the Thinker. A 60-second Daily-Omni video can
produce roughly 14,000 prompt tokens. Set stage 1 `max_model_len: 32768`
when testing the full dataset. The `max_num_batched_tokens` setting controls
prefill chunk size, while `max_model_len` bounds each request's total context.
A ready stage input exceeding that stage's context limit ends with a
request-local error containing the prompt length and configured limit.

### Optional Ascend graph sizing for DFlash

The default NPU profile uses PIECEWISE with framework-selected graph sizes.
Enabling DFlash alone preserves those defaults. To try the measured TP2
configuration with four draft tokens and 32 sequences, save this separate
deployment overlay and replace both paths. Repeat `cudagraph_mode` because
the overlay replaces the entire `compilation_config` mapping.

```yaml
base_config: /path/to/qwen3_omni_moe.yaml
platforms:
  npu:
    stages:
      - stage_id: 0
        max_num_seqs: 32
        async_scheduling: false
        speculative_config:
          method: dflash
          model: /path/to/dflash-draft
          num_speculative_tokens: 4
        compilation_config:
          cudagraph_mode: PIECEWISE
          cudagraph_capture_sizes: [1, 2, 4, 5, 8, 10, 16, 20, 32, 40, 60, 80, 120, 160]
```

vLLM applies explicit graph sizes independently of speculation. To disable
DFlash and restore framework sizing, remove the entire overlay. Removing
only `speculative_config` leaves the explicit sizes active. To keep DFlash
with framework sizing, omit the `compilation_config` override.

Check output repeatability and first-audio latency on your workload.
This list improved C32 throughput in our tests but reduced throughput at
C1 and C8 and sometimes increased C16 first-audio latency.

## Other Thinker speculation with async_chunk

With `async_chunk: true`, speech supports DFlash and `ngram_gpu` on the
Thinker. `ngram_gpu` forwards each step's accepted tokens to the Talker through
the same committed-span path as DFlash, for turn-mode requests only.
Initialization rejects other methods, and `ngram_gpu` with
`session_mode=duplex`, before loading Thinker weights. Disable `async_chunk`
to use other methods.

Speculation also needs Thinker prefix caching off. The stock
`qwen3_omni_moe.yaml` turns it on for stage 0, and the Thinker then fails at
startup with `OmniPrefixCacheUnmatchError: omni prefix caching is not supported
together with speculative decoding`. To enable `ngram_gpu`, save this overlay as
`ngram.yaml`, adjust the base path and add `--deploy-config ngram.yaml` to the
launch command:

```yaml
base_config: /absolute/path/to/vllm_omni/deploy/qwen3_omni_moe.yaml
stages:
  - stage_id: 0
    enable_prefix_caching: false
    speculative_config:
      method: ngram_gpu
      num_speculative_tokens: 4
      prompt_lookup_min: 2
      prompt_lookup_max: 4
```

## Example materials

??? abstract "gradio_demo.py"
    ``````py
    --8<-- "examples/online_serving/qwen3_omni/gradio_demo.py"
    ``````
??? abstract "openai_chat_completion_client_for_multimodal_generation.py"
    ``````py
    --8<-- "examples/online_serving/qwen3_omni/openai_chat_completion_client_for_multimodal_generation.py"
    ``````
??? abstract "qwen3_omni_moe_thinking.yaml"
    ``````yaml
    --8<-- "vllm_omni/deploy/qwen3_omni_moe_thinking.yaml"
    ``````
??? abstract "run_curl_multimodal_generation.sh"
    ``````sh
    --8<-- "examples/online_serving/qwen3_omni/run_curl_multimodal_generation.sh"
    ``````
??? abstract "run_gradio_demo.sh"
    ``````sh
    --8<-- "examples/online_serving/qwen3_omni/run_gradio_demo.sh"
    ``````

For duplex DFlash, configure the drafter on the Thinker only. Use staged
MRv2 with `session_mode: duplex`, `async_chunk: true`, Thinker
`async_scheduling: false` and `pipeline_parallel_size: 1`. Each committed
utterance starts a fresh Thinker request. The Talker consumes the first
sampled token once and then receives the verified continuation.
