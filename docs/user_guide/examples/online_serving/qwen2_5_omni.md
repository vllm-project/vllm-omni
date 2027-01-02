# Qwen2.5-Omni: Online serving

Source <https://github.com/vllm-project/vllm-omni/tree/main/examples/online_serving/qwen2_5_omni>.

## 🛠️ Installation

Please refer to [README.md](https://github.com/vllm-project/vllm-omni/tree/main/README.md)

## Run examples (Qwen2.5-Omni)

### Launch the Server

```bash
vllm serve Qwen/Qwen2.5-Omni-7B --omni --port 8091
```

To use a custom deploy config, launch the server with the command below:

```bash
vllm serve Qwen/Qwen2.5-Omni-7B --omni --port 8091 --deploy-config /path/to/deploy_config.yaml
```

Omni keeps soundfile as the first automatic audio decoder to preserve input
waveforms with vLLM 0.34. Switching decoders can change BF16 audio
features and mixed-media answers. Formats unsupported by soundfile continue
through upstream's torchcodec/PyAV fallback. To select a decoder, set
`media_io_kwargs` on the Thinker (stage 0) with
`--stage-overrides '{"0":{"media_io_kwargs":{"audio":{"audio_backend":"torchcodec"}}}}'`.
The other decoder choices are `soundfile` and `pyav`.

### Optional BF16 projections for Code2Wav

On NVIDIA GPUs with compute capability 8.0 or later, you can enable BF16
matrix multiplication in the DiT attention and feed-forward projections.
In a copy of `vllm_omni/deploy/qwen2_5_omni.yaml`, merge the following
settings into the existing Code2Wav stage and pass the file to
`--deploy-config`.

```yaml
- stage_id: 2
  engine_extras:
    additional_config:
      qwen25_dit_bf16: true
```

The option defaults to `false`. It keeps the original weights and caches
BF16 copies (352 MiB extra on Qwen2.5-Omni-7B). The projections return FP32
and add bias in FP32. Generated waveforms can change. The option leaves
the attention score calculation, solver, vocoder and batching settings
unchanged. Unsupported devices use the original projections.

### Send Multi-modal Request

Get into the example folder

```bash
cd examples/online_serving/qwen2_5_omni
```

#### Send request via python

```bash
python openai_chat_completion_client_for_multimodal_generation.py --query-type mixed_modalities --port 8091 --host "localhost"
```

The Python client supports the following command-line arguments:

- `--query-type` (or `-q`): Query type (default: `mixed_modalities`). Options: `mixed_modalities`, `use_audio_in_video`, `multi_audios`, `text`
- `--video-path` (or `-v`): Path to local video file or URL. If not provided and query-type uses video, uses default video URL. Supports local file paths (automatically encoded to base64) or HTTP/HTTPS URLs. Example: `--video-path /path/to/video.mp4` or `--video-path https://example.com/video.mp4`
- `--image-path` (or `-i`): Path to local image file or URL. If not provided and query-type uses image, uses default image URL. Supports local file paths (automatically encoded to base64) or HTTP/HTTPS URLs and common image formats: JPEG, PNG, GIF, WebP. Example: `--image-path /path/to/image.jpg` or `--image-path https://example.com/image.png`
- `--audio-path` (or `-a`): Path to local audio file or URL. If not provided and query-type uses audio, uses default audio URL. Supports local file paths (automatically encoded to base64) or HTTP/HTTPS URLs and common audio formats: MP3, WAV, OGG, FLAC, M4A. Example: `--audio-path /path/to/audio.wav` or `--audio-path https://example.com/audio.mp3`
- `--prompt` (or `-p`): Custom text prompt/question. If not provided, uses default prompt for the selected query type. Example: `--prompt "What are the main activities shown in this video?"`

For example, to use mixed modalities with all local files:

```bash
python openai_chat_completion_client_for_multimodal_generation.py \
    --query-type mixed_modalities \
    --video-path /path/to/your/video.mp4 \
    --image-path /path/to/your/image.jpg \
    --audio-path /path/to/your/audio.wav \
    --prompt "Analyze all the media content and provide a comprehensive summary."
```

#### Send request via curl

```bash
bash run_curl_multimodal_generation.sh mixed_modalities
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

A reply has no speech when it has at most one token, for example with `"max_tokens": 1` or a `stop` string that matches the first token. The end-of-sequence token counts, so a one-token word followed by it is eligible for speech. The request then ends without starting the Talker. Like any speech request, it fails if no Talker replica is attached. Otherwise the reply is:

- Non-streaming: `message.content` has the text and `message.audio` is `null`. With `["audio"]` there is no text to return, so the request gets a 400 error, `Audio generation completed but no audio was produced.` Request `["text", "audio"]` to get the text.
- Streaming: the text, then an audio chunk with empty `content`, and `[DONE]`. With `["audio"]`, only the empty chunk and `[DONE]`.

With `--forced-aligner`, a request for audio that ends at the timestamps stage, such as one without `modalities`, gets the same response. In its stream, the `finish_reason` comes in an extra chunk without content after the empty audio chunk. A stream for `["text", "timestamps"]` has no audio chunk, only the text and the `finish_reason`.

If a `stop` string ends the reply before the Thinker reports that it has finished, the frontend requests an abort of the Thinker and the request skips speech:

- Non-streaming: `message.content` has the text up to the stop string and `message.audio` is `null`. With `["audio"]` there is no text to return, so the request gets a 400 error, `Audio generation completed but no audio was produced.` Request `["text", "audio"]` to get the text.
- Streaming: the text up to the stop string, then an audio chunk with empty `content`, and `[DONE]`. With `["audio"]`, only the empty chunk and `[DONE]`.

With `--forced-aligner`, a request for audio that ends at the timestamps stage, such as one without `modalities`, gets the same response. `["audio", "timestamps"]` gets the 400 error too, because its audio was skipped and there is no matching text choice. In a stream, the `finish_reason` comes in an extra chunk without content after the empty audio chunk. This is only for requests for audio: a stream for `["text", "timestamps"]` has no audio chunk, only the text and the `finish_reason`.

This doesn't depend on `include_stop_str_in_output`. A `stop` string that completes on the last token allowed by `max_tokens` needs no abort, and neither does a `stop_token_ids` match, so those replies don't skip speech for this reason.

### Using curl

#### Text only

```bash
curl http://localhost:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-Omni-7B",
    "messages": [{"role": "user", "content": "Describe vLLM in brief."}],
    "modalities": ["text"]
  }'
```

#### Text + Audio

```bash
curl http://localhost:8091/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen/Qwen2.5-Omni-7B",
    "messages": [{"role": "user", "content": "Describe vLLM in brief."}],
    "modalities": ["text", "audio"]
  }'
```

### Using Python client

```bash
python openai_chat_completion_client_for_multimodal_generation.py \
    --query-type mixed_modalities \
    --modalities text
```

### Using OpenAI Python SDK

#### Text only

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8091/v1", api_key="EMPTY")

response = client.chat.completions.create(
    model="Qwen/Qwen2.5-Omni-7B",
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
    model="Qwen/Qwen2.5-Omni-7B",
    messages=[{"role": "user", "content": "Describe vLLM in brief."}],
    modalities=["text", "audio"]
)
message = response.choices[0].message
print(message.content)
if message.audio is not None:
    print(message.audio.id)
```

Text and audio are merged into a single choice. The WAV data is in `message.audio.data`, base64-encoded.

## Streaming Output

If you want to enable streaming output, please set the argument as below. The text is streamed as it is generated. The audio is not: it arrives in one chunk after the text, when all of the speech has been generated.

```bash
python openai_chat_completion_client_for_multimodal_generation.py \
    --query-type mixed_modalities \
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
./run_gradio_demo.sh --model Qwen/Qwen2.5-Omni-7B --server-port 8091 --gradio-port 7861
```

This script will:

1. Start the vLLM server in the background
2. Wait for the server to be ready
3. Launch the Gradio demo
4. Handle cleanup when you press Ctrl+C

The script supports the following arguments:

- `--model`: Model name/path (default: Qwen/Qwen2.5-Omni-7B)
- `--server-port`: Port for vLLM server (default: 8091)
- `--gradio-port`: Port for Gradio demo (default: 7861)
- `--deploy-config`: Path to a custom deploy config YAML file (optional)
- `--server-host`: Host for vLLM server (default: 0.0.0.0)
- `--gradio-ip`: IP for Gradio demo (default: 127.0.0.1)
- `--share`: Share Gradio demo publicly (creates a public link)

#### Option 2: Manual Launch (Two-Step Process)

##### Step 1: Launch the vLLM API server

```bash
vllm serve Qwen/Qwen2.5-Omni-7B --omni --port 8091
```

To use a custom deploy config:

```bash
vllm serve Qwen/Qwen2.5-Omni-7B --omni --port 8091 --deploy-config /path/to/deploy_config.yaml
```

##### Step 2: Run the Gradio demo

In a separate terminal:

```bash
python gradio_demo.py --model Qwen/Qwen2.5-Omni-7B --api-base http://localhost:8091/v1 --port 7861
```

Then open `http://localhost:7861/` on your local browser to interact with the web UI.

The gradio script supports the following arguments:

- `--model`: Model name/path (should match the server model)
- `--api-base`: Base URL for the vLLM API server (default: <http://localhost:8091/v1>)
- `--ip`: Host/IP for Gradio server (default: 127.0.0.1)
- `--port`: Port for Gradio server (default: 7861)
- `--share`: Share the Gradio demo publicly (creates a public link)

## Thinker speculative decoding

Thinker (Stage 0) supports opt-in speculative decoding on Model Runner V2 while
keeping Talker (Stage 1) and Code2Wav (Stage 2) on their standard execution
paths. Only accepted Thinker hidden-state rows are accumulated for the Talker
full-payload handoff, including under async scheduling.

Launch with the bundled EAGLE-3 overlay for `Qwen/Qwen2.5-Omni-7B`:

```bash
vllm serve Qwen/Qwen2.5-Omni-7B --omni --port 8091 \
    --deploy-config vllm_omni/deploy/qwen2_5_omni_eagle3.yaml
```

For a zero-extra-weight alternative (`ngram_gpu`), override Stage 0's
`speculative_config`:

```bash
vllm serve Qwen/Qwen2.5-Omni-7B --omni --port 8091 \
    --stage-overrides '{"0":{"speculative_config":{"method":"ngram_gpu","num_speculative_tokens":5,"prompt_lookup_min":1,"prompt_lookup_max":4}}}'
```

The default `qwen2_5_omni.yaml` leaves speculative decoding disabled. Set
`VLLM_BATCH_INVARIANT=1` when checking deterministic same-seed greedy parity
against non-speculative decoding.

## Example materials

??? abstract "gradio_demo.py"
    ``````py
    --8<-- "examples/online_serving/qwen2_5_omni/gradio_demo.py"
    ``````
??? abstract "run_curl_multimodal_generation.sh"
    ``````sh
    --8<-- "examples/online_serving/qwen2_5_omni/run_curl_multimodal_generation.sh"
    ``````
??? abstract "run_gradio_demo.sh"
    ``````sh
    --8<-- "examples/online_serving/qwen2_5_omni/run_gradio_demo.sh"
    ``````
