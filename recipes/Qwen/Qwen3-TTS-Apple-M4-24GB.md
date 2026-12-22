# Qwen3-TTS 0.6B CustomVoice on Apple M4 (24 GB)

## Summary

- Vendor: Qwen
- Model: [`Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice`](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice)
- Task: Text-to-speech
- Mode: Online serving with the OpenAI-compatible `/v1/audio/speech` API
- Hardware: MacBook Pro (`Mac16,1`), Apple M4, 24 GB unified memory
- Maintainer: Community

## When to use this recipe

Serve Qwen3-TTS locally on a base M4 Mac through the PyTorch MPS backend of
[vLLM-Metal](https://github.com/vllm-project/vllm-metal). On the tested Mac the
server used up to 6.8 GiB of memory and generated speech faster than real time.

## Supported model contract

See [`Qwen3-TTS.md`](./Qwen3-TTS.md) for the tasks, voices, and languages shared
by all Qwen3-TTS profiles. This profile was tested with:

| Item | Tested |
| --- | --- |
| Checkpoint | 0.6B CustomVoice, revision `85e237c12c027371202489a0ec509ded67b5e4b5` |
| Voices | `ryan` for English, `vivian` for Chinese |
| Input length | Up to 318 characters in English and 80 in Chinese, about 21 s of audio each |
| Output | 24 kHz mono PCM16, as a WAV file or a raw PCM stream |

## References

- [Omni on Apple Silicon](https://github.com/vllm-project/vllm-metal/blob/v0.35.0/docs/omni.md) in the vLLM-Metal documentation
- [Deploy profile `qwen3_tts_mps.yaml`](https://github.com/vllm-project/vllm-metal/blob/v0.35.0/vllm_metal/pytorch_backend/deploy/qwen3_tts_mps.yaml), included in the vLLM-Metal wheel
- [Speech API](../../docs/serving/speech_api.md)
- [Online TTS examples](../../examples/online_serving/text_to_speech/README.md#qwen3-tts)
- Related issues: [#2645](https://github.com/vllm-project/vllm-omni/issues/2645) (recipes) and [#10009](https://github.com/vllm-project/vllm-omni/issues/10009) (Apple Silicon)

## Hardware

- Accelerator: Apple M4 with a 10-core CPU and a 10-core GPU
- Number of devices: 1
- Memory: 24 GB, shared by the CPU and GPU
- Qualification scope: runtime-tested with single requests and with four short
  requests at once

## Software environment

| Component | Tested version |
| --- | --- |
| OS | macOS 15.6.1, arm64 |
| Python | 3.12.14 |
| vLLM | `0.35.0+cpu`, macOS arm64 wheel |
| vLLM-Metal | `0.35.0` |
| vLLM-Omni | `v0.35.0rc1` (`3c25397fae0dad53c8c6fbadc8b569dfaf830af4`), source installation |
| PyTorch | `2.16.0.dev20261130` |
| torchvision / torchaudio | `0.30.0.dev20261130` / `2.11.0.dev20261130` |
| Transformers | `5.25.1` |

In the same environment, vLLM-Omni `main` at
`53c3c40b1575b59122ffaa7b645276b4b7ecbf79` returned identical audio.

## Command

### Install

You need macOS 15 or later, [uv](https://docs.astral.sh/uv/), and Git. These
commands install the tested releases into a new environment. They will stop
working around the end of January 2027, because PyTorch deletes nightly builds
after about 60 days. After that, use a newer vLLM-Metal release with the vLLM and
vLLM-Omni versions it supports.

```bash
uv venv --python 3.12 qwen3-tts-mps
source qwen3-tts-mps/bin/activate
uv pip install "https://github.com/vllm-project/vllm/releases/download/v0.35.0/vllm-0.35.0%2Bcpu-cp38-abi3-macosx_11_0_arm64.whl"
uv pip install "https://github.com/vllm-project/vllm-metal/releases/download/v0.35.0/vllm_metal-0.35.0-cp312-cp312-macosx_15_0_arm64.whl"
uv pip install -r "$VIRTUAL_ENV/lib/python3.12/site-packages/vllm_metal/requirements-torch.txt"
git clone --depth 1 --branch v0.35.0rc1 https://github.com/vllm-project/vllm-omni.git
VLLM_OMNI_TARGET_DEVICE=cpu uv pip install -e ./vllm-omni
```

- Do not skip `requirements-torch.txt`. It replaces the PyTorch 2.14.0 that vLLM
  installs with the nightly build that the vLLM-Metal wheel was compiled against.
  Without it, the server exits with this error:
  `The MPS extension was built against PyTorch 2.16.0.dev20261130, but 2.14.0 is installed`.
- Install vLLM-Omni from the tag, not through the `omni` extra of vLLM-Metal
  0.35.0. That extra pins vLLM-Omni 0.34.0rc1, which does not start with vLLM
  0.35.0 ([fixed after the release](https://github.com/vllm-project/vllm-metal/pull/1565)).
- `VLLM_OMNI_TARGET_DEVICE=cpu` only selects dependencies without CUDA. The
  launch command below selects the MPS backend.

### Start the server

Download the tested checkpoint revision (about 2.5 GB), then start the server
from that copy:

```bash
hf download Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --revision 85e237c12c027371202489a0ec509ded67b5e4b5
HF_HUB_OFFLINE=1 VLLM_METAL_BACKEND=mps PYTORCH_ENABLE_MPS_FALLBACK=0 \
vllm serve Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice --omni \
  --revision 85e237c12c027371202489a0ec509ded67b5e4b5 \
  --deploy-config "$VIRTUAL_ENV/lib/python3.12/site-packages/vllm_metal/pytorch_backend/deploy/qwen3_tts_mps.yaml" \
  --host 127.0.0.1 --port 8091
```

The server is ready when it logs `Application startup complete`. A normal start
also logs three `[ERROR]` lines about an undocumented `past_key_values` argument.
You can ignore them.

## Verification

Run these commands in a second terminal.

**English synthesis:**

```bash
curl --fail http://127.0.0.1:8091/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello, this is Qwen3-TTS running on an Apple M4.","voice":"ryan","language":"English","response_format":"wav"}' \
  --output english.wav
```

**Chinese synthesis:**

```bash
curl --fail http://127.0.0.1:8091/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"你好，这是在苹果 M4 上运行的语音合成测试。","voice":"vivian","language":"Chinese","response_format":"wav"}' \
  --output chinese.wav
```

**Streaming:**

```bash
curl --fail --no-buffer http://127.0.0.1:8091/v1/audio/speech \
  -H 'Content-Type: application/json' \
  -d '{"input":"Hello, this is Qwen3-TTS running on an Apple M4.","voice":"ryan","language":"English","response_format":"pcm","stream":true,"stream_format":"audio"}' \
  --output english.pcm
```

On the tested Mac, `english.wav` is 5.52 s long and `chinese.wav` is 5.12 s.
`english.pcm` contains the same samples as `english.wav`, without the WAV header.
Play a WAV file with `afplay english.wav`.

### Observed results

Measured on 2026-12-16 after the requests above, sending one request at a time
from the same Mac. Each row covers five requests. RTF is the request time divided
by the audio length. These runs used the same checkpoint revision, but the launch
command did not yet set `HF_HUB_OFFLINE=1` and `--revision`. With them, the three
requests above returned the same bytes.

| Request | Audio length | Request time, median (range) | RTF |
| --- | ---: | ---: | ---: |
| English WAV | 5.52 s | 3.54 s (3.52-3.57) | 0.64 |
| Chinese WAV | 5.12 s | 3.34 s (3.32-3.36) | 0.65 |
| English WAV, 318 characters | 21.28 s | 13.58 s (13.49-13.71) | 0.64 |
| Chinese WAV, 80 characters | 20.88 s | 13.38 s (13.27-13.98) | 0.64 |
| English PCM stream | 5.52 s | 3.56 s (3.53-3.64) | 0.64 |
| Chinese PCM stream | 5.12 s | 3.34 s (3.32-3.36) | 0.65 |

- All requests returned HTTP 200. Repeated requests returned identical bytes, also
  after a server restart, because the deploy profile uses greedy decoding.
- The four WAV clips were checked by listening.
- With the checkpoint already downloaded, startup took 88 s right after
  installation and 54-71 s on later starts. The first request after a start
  took 4.4-4.9 s.
- When streaming, the first 80 ms of audio arrived 0.10-0.23 s after the request
  (44 streams of 5-21 s). Start playback once 2 s of audio (96,000 bytes of PCM)
  has arrived, and count bytes rather than reads, because a client can receive
  the stream in smaller or merged reads. In the 24 streams whose chunk arrival
  times were all recorded, 2 s of audio had arrived 1.36-1.54 s after the
  request. Playback from that point had no gaps, while playback from the first
  80 ms stopped for 1.16-1.32 s.
- Four short requests sent at once (about 16 s of audio) finished in 4.8-5.0 s.
  In the 12 clips checked, the length varied by up to 0.48 s for the same text, but
  the Whisper transcripts matched the input text.

The Mac was on battery power with other applications open, and swap use rose from
11.9 to 14.7 GiB during the run. Apart from the first request after a start, single
requests in other runs that day took up to 16% longer. Treat these times as
observations, not a benchmark.

## Notes

- Memory usage: during the measured run, including the concurrent requests, the
  server processes peaked at 6.8 GiB in total: 3.5 GiB for the Talker, 2.1 GiB for
  Code2Wav, and 1.2 GiB for the API server. This is the sum of the macOS physical
  footprints, which include CPU and MPS memory, sampled every 0.5 s. The minimum
  memory requirement was not measured.
- Key flags:
    - `VLLM_METAL_BACKEND=mps` selects PyTorch MPS. vLLM-Metal uses MLX by default.
    - `PYTORCH_ENABLE_MPS_FALLBACK=0` keeps PyTorch's CPU fallback off, so an
      operation that MPS does not support fails instead of running on the CPU.
    - `HF_HUB_OFFLINE=1` with `--revision` loads every file from the downloaded
      revision, even if the model repository changes later. With `--revision`
      alone, vLLM-Omni v0.35.0rc1 still reads some `speech_tokenizer` files from
      the latest revision.
    - `--deploy-config` selects the vLLM-Metal profile, which runs both stages in
      BF16 with eager execution, greedy decoding, and a 512 MiB Talker KV cache.

### Known issue: `vivian` can misread numbers in English text

With the English sentence above, the `vivian` voice leaves out the "3" in
"Qwen3-TTS", and the "4" in "M4" sounds close to the Chinese word for four. It also
misreads the numbers in "I bought 4 apples and 3 pears." When the first sentence is
written with `Qwen three TTS` and `M four`, `vivian` reads it correctly. The `ryan`
voice reads the original correctly. These clips were checked by listening.

For English text, use `ryan` or write numbers as words. The
[model card](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice) also
recommends using each voice in its native language.

This was not compared with a CUDA run. A
[similar report](https://github.com/QwenLM/Qwen3-TTS/issues/151) about voice
cloning with the 1.7B Base checkpoint used the official implementation on an
NVIDIA GPU, so the MPS backend may not be the cause.

## Supported features

| Feature | Status on this profile | Guide |
| --- | --- | --- |
| WAV output and raw PCM streaming | Tested in English and Chinese | [Speech API](../../docs/serving/speech_api.md) |
| Concurrent requests | Tested with four short requests. The deploy profile sets `max_num_seqs: 8` | [Deploy profile](https://github.com/vllm-project/vllm-metal/blob/v0.35.0/vllm_metal/pytorch_backend/deploy/qwen3_tts_mps.yaml) |
| Style `instructions` | Not evaluated. The server accepts the field, but the sources disagree: the model card describes style control, while Qwen's own package ignores the field for 0.6B checkpoints | [Official package](https://github.com/QwenLM/Qwen3-TTS/blob/022e286b98fbec7e1e916cb940cdf532cd9f488e/qwen_tts/inference/qwen3_tts_model.py#L799-L800) |
| 1.7B checkpoints, VoiceDesign, and Base voice cloning | Not tested | [Shared recipe](./Qwen3-TTS.md) |
| Quantized models and distributed serving | Not supported by the vLLM-Metal Omni integration | [Omni on Apple Silicon](https://github.com/vllm-project/vllm-metal/blob/v0.35.0/docs/omni.md) |
