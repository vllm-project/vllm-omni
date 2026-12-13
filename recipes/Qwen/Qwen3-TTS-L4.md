# Qwen3-TTS 0.6B CustomVoice on one NVIDIA L4

## Summary

- Vendor: Qwen
- Model: [Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice/tree/85e237c12c027371202489a0ec509ded67b5e4b5)
- Task: Online text-to-speech with the Vivian preset
- Hardware: 1x NVIDIA L4 (23,034 MiB), no CPU offload
- Maintainer: Community

## When to use this recipe

Start with the bundled deployment on one L4. For a streaming client, compare
how soon it receives enough audio to start playback at two buffer sizes.

## Supported model contract

| Tested path | Input | Output |
| --- | --- | --- |
| [Speech API](../../docs/serving/speech_api.md) | English and Chinese text | 24 kHz mono PCM16 in WAV |
| [Streaming benchmark](../../benchmarks/tts/README.md) | Short English text, concurrency 1 and 4 | Raw 24 kHz mono PCM16 |

See the [speech client](../../examples/online_serving/text_to_speech/qwen3_tts/openai_speech_client.py),
[supported models](../../docs/models/supported_models.md) and
[shared Qwen3-TTS recipe](./Qwen3-TTS.md) for related examples and other
checkpoints. This profile covers only 0.6B CustomVoice.

## Software environment

- Debian 13 (x86-64), Python 3.12.14
- NVIDIA driver 550.163.01 with [CUDA forward compatibility](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)
  (`cuda-compat-13-0` 580.196.11), CUDA 13.0
- PyTorch 2.14.0+cu130, FlashInfer 0.7.3, vLLM 0.34.0
- vLLM-Omni [v0.34.0](https://github.com/vllm-project/vllm-omni/tree/06a28821a7f72bdb436c3df656b10f67fded0846)

All measurements below apply to these release wheels. Performance on
current main may differ.

## Command

Follow the [GPU installation guide](../../docs/getting_started/installation/gpu.md)
for CUDA prerequisites. Use a fresh environment outside the source checkout.

```bash
uv venv --python 3.12
source .venv/bin/activate
uv pip install vllm==0.34.0 --torch-backend=cu130
uv pip install vllm-omni==0.34.0
uv pip check
```

This host used the CUDA 13.0 compiler and headers for FlashInfer JIT, with
the forward compatibility libraries on `LD_LIBRARY_PATH`. Download the
tested snapshot and expose its usual model ID to clients.

```bash
model=Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice
revision=85e237c12c027371202489a0ec509ded67b5e4b5
snapshot=$(hf download "$model" --revision "$revision" --quiet)
export CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=1 MAX_JOBS=2
vllm serve "$snapshot" --omni --served-model-name "$model" --host 127.0.0.1 --port 18091
```

The [release deployment](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/vllm_omni/deploy/qwen3_tts.yaml)
ran unchanged. The talker and Code2Wav stages shared GPU 0, each with
`gpu_memory_utilization: 0.3`, Model Runner V2, BF16, no quantization
and TP, PP and DP all set to 1.

## Verification

In a second terminal, wait for a healthy server and request one WAV per language.

```bash
url=http://127.0.0.1:18091
curl -fsS --retry 180 --retry-delay 2 --retry-connrefused "$url/health"
curl -fsS "$url/v1/audio/speech" -H 'Content-Type: application/json' \
    -d '{"input":"The library opens at nine in the morning and closes at six.","voice":"vivian","language":"English","response_format":"wav"}' \
    -o en.wav
curl -fsS "$url/v1/audio/speech" -H 'Content-Type: application/json' \
    -d '{"input":"今天天气很好，我们一起去公园散步吧。","voice":"vivian","language":"Chinese","response_format":"wav"}' \
    -o zh.wav
python3 - <<'PY'
import wave

for path in ("en.wav", "zh.wav"):
    with wave.open(path) as audio:
        print(path, audio.getparams(), audio.getnframes() / audio.getframerate(), "seconds")
PY
```

Both requests returned HTTP 200. The files had one channel, two bytes per
sample and 24,000 samples/s. English lasted 3.68 s and Chinese 3.84 s in
this run. Durations can vary with sampling.

With weights and compiled kernels cached, the server reached HTTP 200 on
`/health` in 88 s (one launch). Whole-device NVML usage was 7,769 MiB
idle and peaked at 7,943 MiB across startup, verification and streaming.
Samples were taken approximately every 100 ms and can miss shorter peaks.

## Streaming benchmark

Use the same virtual environment outside the checkout. Set `OMNI_SRC` to the
path of a [v0.34.0 checkout](https://github.com/vllm-project/vllm-omni/tree/v0.34.0).
The client reuses the first 20 [English smoke prompts](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/benchmarks/build_dataset/seed_tts_smoke/en/meta.lst)
in order with default sampling. The server stays up throughout.

Prime both profiles at concurrency 4 to exercise any new JIT shapes, then
run two passes in opposite order. Exclude the two priming runs and the
eight warmup requests in each invocation.

<details>
<summary>Run both profiles in Bash from a fresh directory</summary>

Export `OMNI_SRC`, save the following as `bench.sh` and run `bash bench.sh`.

```bash
set -euo pipefail
bench() {
    local pass=$1 c=$2 profile=$3 count=${4:-20}
    local body='{"voice":"Vivian","language":"English","task_type":"CustomVoice"}'
    if [[ $profile == ic8 ]]; then
        body='{"voice":"Vivian","language":"English","task_type":"CustomVoice","initial_codec_chunk_frames":8}'
    fi
    local out="results/$pass-$c-$profile"
    mkdir -p results
    mkdir "$out"
    vllm bench serve --omni --host 127.0.0.1 --port 18091 \
        --model Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice \
        --backend openai-audio-speech --endpoint /v1/audio/speech \
        --dataset-name seed-tts-text --dataset-path "$OMNI_SRC/benchmarks/build_dataset/seed_tts_smoke" \
        --seed-tts-locale en --disable-shuffle --num-prompts "$count" --num-warmups 8 \
        --extra-body "$body" --max-concurrency "$c" --request-rate inf \
        --percentile-metrics e2el,audio_rtf,audio_ttfp,audio_duration,audio_underrun \
        --metric-percentiles 50,95,99 --save-result --save-detailed --result-dir "$out" \
        2>&1 | tee "$out/bench.log"
}

bench prime 4 default 8
bench prime 4 ic8 8
bench a 1 default
bench a 4 default
bench a 1 ic8
bench a 4 ic8
bench b 4 ic8
bench b 1 ic8
bench b 4 default
bench b 1 default
```

</details>

### Results

Each row pools 40 measured requests from both passes on loopback.
Read times start at request dispatch. The 0.5 s and 1 s columns measure
when the client had received at least that much audio. The real-time factor (RTF)
is time to the last PCM read divided by audio duration.

| Concurrency | Initial frames | First read | 0.5 s buffered | 1 s buffered | RTF | Deficit P50 / P95 | Within 100 ms |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | Default (1) | 40 ms | 505 ms | 505 ms | 0.240 | 384 / 386 ms | 0/40 |
| 1 | 8 | 39 ms | 205 ms | 650 ms | 0.245 | 86 / 88 ms | 40/40 |
| 4 | Default (1) | 69 ms | 636 ms | 636 ms | 0.298 | 486 / 511 ms | 0/40 |
| 4 | 8 | 60 ms | 286 ms | 829 ms | 0.305 | 149 / 219 ms | 0/40 |

Timings and RTF are medians unless marked otherwise. The
[continuity metric](https://github.com/vllm-project/vllm-omni/blob/v0.34.0/vllm_omni/benchmarks/audio_continuity.py)
models playback starting at the first read. It measures the largest
shortfall in received audio per request. The last column counts requests
within the benchmark's 100 ms threshold.

Both profiles first delivered 80 ms of audio. With the default
`talker_first_audio: true`, the talker can send one frame early. The
second read contained 2 s of audio by default and 560 ms with eight
initial frames. A client waiting for half a second of audio could start
sooner with eight frames. A client waiting for one second had to wait
longer. Median RTF also increased slightly.

At concurrency 4, neither profile met the 100 ms threshold on any of the
40 requests per profile. Test the startup buffer with your own player.
The first PCM bytes can include silence, so these timings do not measure
when speech becomes audible.

As a separate completeness check, both settings produced the same sample
counts for three serial streams with `seed=42` and Vivian. The two texts
above lasted 4.40 s (English) and 4.00 s (Chinese), and a 100-word English
passage lasted 34.00 s. These six streams are excluded from the table.

<details>
<summary>Reproduce the table from the saved client reads</summary>

At 24 kHz mono PCM16, 48 bytes represent one millisecond. HTTP reads can
split or combine server chunks. Run this in the benchmark directory.

```python
import json
from itertools import accumulate
from pathlib import Path
from statistics import median, quantiles

for group in ("1-default", "1-ic8", "4-default", "4-ic8"):
    rows = []
    for run in ("a", "b"):
        path, = Path(f"results/{run}-{group}").glob("*.json")
        result = json.loads(path.read_text())
        assert result["completed"] == 20 and result["failed"] == 0
        for stream in result["audio_stream_details"]:
            t = [s * 1000 for s in stream["chunk_arrival_times_s"]]
            ms = [n / 48 for n in stream["chunk_sizes_bytes"]]
            received = list(accumulate(ms, initial=0))
            gap = max(x - t[0] - b for x, b in zip(t, received[:-1]))
            half = next(x for x, b in zip(t, received[1:]) if b >= 500)
            one = next(x for x, b in zip(t, received[1:]) if b >= 1000)
            rows.append((t[0], half, one, t[-1] / received[-1], gap))
    gaps = [row[-1] for row in rows]
    print(group, *map(median, zip(*rows)), quantiles(gaps, n=20, method="inclusive")[-1],
          sum(g <= 100 for g in gaps))
```

</details>
