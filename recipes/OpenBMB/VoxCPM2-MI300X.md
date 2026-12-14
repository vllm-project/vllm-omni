# VoxCPM2 speech synthesis on one AMD Instinct MI300X

Run OpenBMB's [VoxCPM2](https://huggingface.co/openbmb/VoxCPM2) on one MI300X
with vLLM-Omni's bundled native AR profile. The recipe covers local synthesis,
OpenAI-compatible speech serving, reference-audio voice cloning, and raw PCM
streaming. Community maintains this recipe.

## Supported model contract

| Path | Input | Output |
| --- | --- | --- |
| Offline zero-shot synthesis | One text prompt | 48 kHz mono WAV |
| Offline voice cloning | One text prompt, one reference WAV, and its transcript for continuation | 48 kHz mono WAV |
| Online zero-shot synthesis | One English or Mandarin text prompt in `input` | 48 kHz mono WAV |
| Online voice cloning | One text prompt and one `ref_audio` URI | 48 kHz mono WAV |
| Online raw streaming | One text prompt with `stream_format="audio"` and `response_format="pcm"` | 48 kHz mono signed 16-bit little-endian PCM |

The [bundled profile](../../vllm_omni/deploy/voxcpm2.yaml) uses one native AR
stage on logical device 0 in BF16, with tensor, pipeline, and data parallel
sizes of 1. The context budget is 4,096 tokens including any reference
conditioning. See the [offline example](../../examples/offline_inference/text_to_speech/README.md#voxcpm2),
[online client guide](../../examples/online_serving/text_to_speech/README.md#voxcpm2),
and [speech API reference](../../docs/serving/speech_api.md#voxcpm2) for the
input and output contracts. The [supported models table](../../docs/models/supported_models.md)
and [feature overview](../../docs/features/README.md) cover the wider project.

## Hardware

| Component | Qualified configuration |
| --- | --- |
| Accelerator | 1× AMD Instinct MI300X VF (`gfx942`), 192 GB HBM3 nominal, 191.69 GiB visible in the test VM |
| Topology | One exposed accelerator on one host, with all model computation on that device |
| Runtime profile | Bundled VoxCPM2 profile, exercised with sequential requests |

## Software environment

| Component | Tested version |
| --- | --- |
| Host | Ubuntu 24.04.5 LTS, Linux 6.8.0-149-generic, Docker 29.10.0 |
| Container | Ubuntu 22.04.5 LTS, `vllm/vllm-openai-rocm:v0.34.0` |
| Python | 3.12.16 |
| ROCm build and HIP | PyTorch `2.13.0+rocm10.0.0`, HIP `7.15.26333` |
| vLLM | `0.34.0+rocm100` |
| vLLM-Omni | `0.34.0rc2.dev454+gf94dce606.rocm` from [`f94dce606`](https://github.com/vllm-project/vllm-omni/commit/f94dce606566fa91c6ad237e2c48b515212a2813) |
| Model dependencies | Transformers 5.22.0, voxcpm 2.0.3, soundfile 0.14.0, httpx 0.27.2, ninja 1.13.0 |
| Checkpoint | [`7936080b41163874f38610f46f438e2c0757f9fd`](https://huggingface.co/openbmb/VoxCPM2/tree/7936080b41163874f38610f46f438e2c0757f9fd) |

## Prepare the container and checkpoint

Follow the [ROCm installation guide](../../docs/getting_started/installation/gpu.md)
for host requirements. Start the pinned container from the vLLM-Omni checkout.

```bash
git clone https://github.com/vllm-project/vllm-omni.git
cd vllm-omni
git checkout --detach f94dce606566fa91c6ad237e2c48b515212a2813

image=vllm/vllm-openai-rocm:v0.34.0@sha256:3cb773d23f063afa86291ef75773cdd486154ddea94c213300f4ed7cc42b7af1
docker pull "$image"
mkdir -p "$HOME/.cache/huggingface"

docker run --rm -it --network=host --ipc=host --group-add=video \
  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined \
  --device /dev/kfd --device /dev/dri \
  -v "$PWD:/workspace/vllm-omni" \
  -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -w /workspace/vllm-omni --entrypoint bash "$image"
```

Inside the container, keep the base image's ROCm PyTorch and vLLM packages
when installing Omni and the speech dependencies. Use the same interpreter
for the editable build and runtime.

```bash
apt-get update
apt-get install -y --no-install-recommends ffmpeg espeak-ng git jq
git config --global --add safe.directory /workspace/vllm-omni

python_bin=$(python3 -c 'import sys; print(sys.executable)')
"$python_bin" - <<'PY' > /tmp/voxcpm2-rocm-constraints.txt
from importlib.metadata import PackageNotFoundError, version

for name in ("torch", "torchaudio", "torchvision", "triton", "pytorch-triton-rocm", "vllm"):
    try:
        print(f"{name}=={version(name)}")
    except PackageNotFoundError:
        pass
PY

uv pip install --python "$python_bin" 'setuptools>=77.0.3,<81.0.0' wheel 'setuptools-scm>=8.0'

VLLM_OMNI_TARGET_DEVICE=rocm uv pip install --python "$python_bin" \
  --no-build-isolation --constraint /tmp/voxcpm2-rocm-constraints.txt \
  -e . 'transformers==5.22.0' 'voxcpm==2.0.3' \
  'soundfile==0.14.0' 'httpx==0.27.2' 'ninja==1.13.0'

checkpoint=$(hf download openbmb/VoxCPM2 \
  --revision 7936080b41163874f38610f46f438e2c0757f9fd)
```

## Run offline synthesis

```bash
python3 examples/offline_inference/text_to_speech/voxcpm2/end2end.py \
  --model "$checkpoint" \
  --text 'Hello, this is VoxCPM2 native AR synthesis running on vLLM-Omni and one AMD MI300X.' \
  --output-dir outputs/offline
```

The example writes `outputs/offline/output.wav`. To reproduce continuation
mode, pass this WAV with `--ref-audio` and pass its input sentence with
`--ref-text` while setting `--text` to the new sentence.

## Serve and verify speech

```bash
vllm serve "$checkpoint" --omni \
  --served-model-name voxcpm2 --host 127.0.0.1 --port 8000
```

From a second shell in the same container, run the requests below from the
repository root. The zero-shot client output also serves as the cloning
reference. A successful model-list response includes `voxcpm2`.

```bash
api=http://127.0.0.1:8000
client=examples/online_serving/text_to_speech/voxcpm2/openai_speech_client.py
mkdir -p outputs
curl --fail --silent --show-error "$api/v1/models"

curl --fail --silent --show-error "$api/v1/audio/speech" \
  -H 'Content-Type: application/json' \
  -d '{"model":"voxcpm2","input":"The weather is nice today, perfect for a walk in the park.","voice":"default","response_format":"wav"}' \
  --output outputs/t1.wav

python3 "$client" --api-base "$api" --model voxcpm2 \
  --text 'Good morning everyone. Today we are testing clear and natural speech synthesis on a single server.' \
  --output outputs/t2.wav

python3 "$client" --api-base "$api" --model voxcpm2 \
  --text 'The last train leaves the station at nine, so please arrive a few minutes early.' \
  --ref-audio outputs/t2.wav --output outputs/t3.wav

curl --fail --silent --show-error --no-buffer "$api/v1/audio/speech" \
  -H 'Content-Type: application/json' \
  -d '{"model":"voxcpm2","input":"This audio is being streamed from the server in real time.","voice":"default","stream":true,"stream_format":"audio","response_format":"pcm"}' \
  --dump-header outputs/t4.headers --output outputs/t4.pcm

python3 "$client" --api-base "$api" --model voxcpm2 \
  --text '你好，这是语音合成测试。今天天气很好，适合出去散步。' \
  --output outputs/t5.wav
```

Check each WAV for a nonempty 48 kHz mono stream. The PCM response has
`Content-Type: audio/pcm`, `x-audio-sample-rate: 48000`, and
`x-audio-channels: 1`. Its payload has two bytes per sample. Listen to
`outputs/t2.wav` and `outputs/t3.wav` to compare the reference and cloned
voices.

```bash
ffprobe -v error -select_streams a:0 -show_entries stream=sample_rate,channels \
  -of default=noprint_wrappers=1 outputs/t3.wav
wc -c < outputs/t4.pcm
```

Expect `sample_rate=48000`, `channels=1`, and a positive even PCM byte count.

## Qualification evidence

This qualification run is pinned to vLLM-Omni commit
[`f94dce606`](https://github.com/vllm-project/vllm-omni/commit/f94dce606566fa91c6ad237e2c48b515212a2813)
and its listed container and checkpoint revisions, so these measured hardware
and quality results do not establish acceptance for the current checkout (see
[the recipes README](../README.md)).

This run used one MI300X at the listed source and checkpoint revisions and
concurrency 1. The bundled profile selected `TRITON_ATTN`. A new service
process reached application startup in 53.45 s with the checkpoint and
compilation caches already present.

| Offline workload | Observed result |
| --- | --- |
| Official example, one request | 7.20 s of audio in 16.55 s of generation |
| Zero-shot, five sequential requests | Mean RTF 0.184 for requests 3–5 |
| Reference-audio continuation, five sequential requests | Mean RTF 0.190 for requests 3–5 |

Both five-request sequences used the same Omni engine. RTF is generation
wall time divided by output duration for each request.

| Online request | Client wall time | Audio duration |
| --- | ---: | ---: |
| T1 curl zero-shot WAV | 6.50 s | 4.48 s |
| T2 Python client reference WAV | 1.32 s | 5.76 s |
| T3 Python client cloned WAV | 3.17 s | 5.12 s |
| T4 curl PCM stream | 0.56 s | 3.04 s |
| T5 Mandarin zero-shot WAV | 1.27 s | 5.76 s |

These timings are single requests in sequence on loopback. The Python client
times include client startup. T4 delivered its first PCM bytes at about
125 ms and returned 291,840 bytes in total.

`rocm-smi --showmeminfo vram --csv` sampled whole-device VRAM once per second
across offline and serving runs. The peak among 201 samples was 14.09 GiB
during the repeated offline requests.

All 16 original outputs were nonempty 48 kHz mono audio with zero clipped
PCM samples. The five online outputs matched their English or Mandarin
input after transcript normalization. A playback check confirmed
intelligible speech and resemblance between the T2 reference and T3 clone.
