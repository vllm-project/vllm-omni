# MiniCPM-o 5.5 duplex speech on two Ascend 910C NPUs

Two 64 GiB Ascend 910C NPUs can serve short audio-only duplex sessions
with the existing [910B2 audio profile](MiniCPM-o-5_5-910B2.yaml). The BF16
Thinker uses TP2 across logical devices 0 and 1. The Talker shares device 0
and Code2Wav shares device 1. Start with the profile's 8192-token context
and two-session limit.

## Requirements

Follow the [NPU installation guide](../../docs/getting_started/installation/npu/npu.inc.md)
and the [Ascend speech prerequisites](../../docs/serving/realtime_duplex_api.md#ascend-duplex-recipes).
The smoke tests used `minicpmo-utils[tts]` 2.0.2 with the StepAudio2 patch
below and ONNX Runtime 1.32.0 in an image built from
`quay.nju.edu.cn/atlas-ci/vllm-ascend:v0.36.0rc0-a3` (aarch64).
Prepare a trusted local OpenBMB MiniCPM-o 5.5 snapshot with its reference
audio and vocoder assets. The tested snapshot was
`b2edea784972888c43d42ce5c76d97ea5814d4b9`.

To reproduce the smoke-test stack, use a separate vLLM-Omni checkout at
`053e2b07b117e1a3dd679d972981ed09a396d3f9` and use vLLM 0.36.0 built
from `770a0d5eab903ce8c34f7fd24334cb190dabae94` with the
[MiniCPM-o 5.5 implementation](https://github.com/vllm-project/vllm/pull/76852)
and a compatible vLLM-Ascend build.

## Apply the StepAudio2 NPU patch

The [patch](patches/minicpmo-utils-2.0.2-stepaudio2-npu.patch) replaces the
CUDA-only device placement in StepAudio2 with NPU-aware placement and
loads reference audio with `soundfile`.
Prepare the NPU serving environment and its speech dependencies first,
including `torchaudio`, `onnx`, `onnxruntime`, `hyperpyyaml` and `soundfile`.
The smoke-test environment used ONNX Runtime from the
`quay.nju.edu.cn/ascend/vllm-omni:v0.35.0rc1-a3` image. Install the utility
package without resolving dependencies because its `tts` extra caps ONNX
Runtime at 1.21.0, below the version required by vLLM-Omni.
Run these commands in the serving Python environment from the checkout
that contains this recipe and patch:

```bash
(
  set -e
  python -c 'import onnxruntime, soundfile; print("ONNX Runtime:", onnxruntime.__version__)'
  python -m pip install --no-deps --no-build-isolation 'minicpmo-utils==2.0.2'
  package_root=$(python -c '
from importlib.metadata import distribution

package = distribution("minicpmo-utils")
if package.version != "2.0.2":
    raise SystemExit(f"Expected minicpmo-utils 2.0.2, found {package.version}")
print(package.locate_file(""))
')
  patch_file=recipes/OpenBMB/patches/minicpmo-utils-2.0.2-stepaudio2-npu.patch
  patch --dry-run --batch --forward -p1 -d "$package_root" < "$patch_file"
  patch --batch --forward -p1 -d "$package_root" < "$patch_file"
  python -c 'from stepaudio2 import Token2wav'
)
```

## Serve

Run from the pinned vLLM-Omni checkout with exactly two visible devices.

```bash
export MODEL_PATH=/path/to/MiniCPM-o-5_5
export VLLM_WORKER_MULTIPROC_METHOD=spawn
python -c 'import torch, torch_npu; assert torch.npu.device_count() == 2'
vllm-omni serve "$MODEL_PATH" --omni --trust-remote-code \
  --deploy-config recipes/OpenBMB/MiniCPM-o-5_5-910B2.yaml \
  --host 127.0.0.1 --port 8099 --parallel-stage-init \
  --stage-init-timeout 650 --init-timeout 750
```

## Streaming audio graph profile

To reproduce the 16-session benchmark on two 64 GiB 910C NPUs, serve from a
checkout containing the NPU streaming audio graph implementation and pass
`--deploy-config recipes/OpenBMB/MiniCPM-o-5_5-910C-duplex-graph.yaml`.
This profile batches the Thinker's steady streaming audio units and captures
NPU graphs for batch sizes 1, 2, and 4. Irregular units use eager execution.
Set `duplex_audio_encoder_cuda_graph: false` under stage 0 `hf_overrides`
to measure the eager audio encoder with the rest of the profile held fixed.

Use the eager audio encoder as the starting point for the 16-session profile.
In a same-commit dual-910C run of 120 Omni-DuplexEval correction samples,
eager and graph both returned audio for every request. Eager scored 112/120
with 31.07 s median stream-to-first-audio latency. The graph scored 107/120
with 32.50 s median latency. The 13 disjoint warmup samples were identical
for both arms. See [the same-commit run in PR #13446](https://github.com/vllm-project/vllm-omni/pull/13446)
for the configuration and measured memory.

## Verify

In a second shell, set `MODEL_PATH` to the same snapshot and follow the
[duplex client check](../../docs/serving/realtime_duplex_api.md#ascend-duplex-recipes)
with `TAIL=2`. Check for the expected answer to the spoken question, a
successful `result.json` and a playable `output.wav`.

On the tested revision, the service returned text and nonempty audio for
a short Mandarin question and for two concurrent sessions. A separate
smoke test with server VAD enabled interrupted a response and received
text and audio for the follow-up question. These checks cover basic
operation. FDB v1.5 model-card score parity remains unverified.
