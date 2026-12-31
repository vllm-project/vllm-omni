# MiniCPM-o 5.5 realtime duplex — A100

> Online full-duplex speech serving for MiniCPM-o 5.5 on two NVIDIA A100 GPUs.

## Summary

- Vendor: OpenBMB
- Model: [`openbmb/MiniCPM-o-5_5`](https://huggingface.co/openbmb/MiniCPM-o-5_5)
- Task: Realtime duplex with Listen/Speak decisions, text, and optional 24 kHz speech
- Mode: Online serving over `/v1/realtime?duplex=1`
- Hardware: 2x NVIDIA A100-SXM4-80GB
- Maintainer: MiniCPM-o model code

## When to use this recipe

Use this recipe to serve MiniCPM-o 5.5 realtime duplex on a pair of
NVIDIA A100 GPUs. The recommended speech launch splits the BF16
Thinker across both GPUs with TP2, places the Talker on GPU 0, and places
the causal vocoder on GPU 1. A Thinker-only TP2 profile is also available
for text replies.

## Supported model contract

| Task | Input | Output |
| --- | --- | --- |
| Realtime duplex | Mono 16 kHz PCM16 audio in one-second units, optionally paired with a video frame | Listen or Speak decisions and text |
| Realtime duplex with speech | Same input plus an optional reference WAV for the assistant voice | Text and mono 24 kHz PCM16 speech |

| Profile | A100 placement | Settings |
| --- | --- | --- |
| [Thinker](../../vllm_omni/deploy/minicpmo_5_5.yaml) | GPUs 0 and 1 | BF16, TP2, up to eight sessions |
| [Speech](../../vllm_omni/deploy/minicpmo_5_5_audio.yaml) | Thinker on GPUs 0 and 1, Talker on GPU 0, vocoder on GPU 1 | BF16 Thinker, TP2, up to eight sessions |

## References

- [OpenBMB model family](https://github.com/OpenBMB/MiniCPM-o)
- [Supported models](../../docs/models/supported_models.md)
- [Duplex API and session options](../../docs/serving/realtime_duplex_api.md#minicpm-o-55)
- [Shared interruption client](../../examples/online_serving/barge_in_client.py)
- [Thinker duplex demo](../../examples/online_serving/minicpmo/realtime_duplex_demo.py)

## Hardware

- Accelerator model and per-device memory: NVIDIA A100 80 GB
- Number of devices: 2
- Host memory: not material; the qualified profiles keep weights and caches on GPU
- Qualification scope: runtime-qualified TP2 speech launch and one two-turn
  speech client check on two visible GPUs. Launching without the TP2 speech
  YAML or the Thinker selector defaults to a different
  [three-stage deployment](../../docs/serving/realtime_duplex_api.md#minicpm-o-55)
  that needs the unsharded Thinker on GPU 0.
- Attention backend: FlashAttention 2 (`FLASH_ATTN`) for Thinker
  full-attention layers and the Talker; `GDN_ATTN` for Thinker
  linear-attention layers.

The TP2 speech profile sets `gpu_memory_utilization` to 0.67 for each
Thinker rank, 0.15 for the Talker and 0.18 for the vocoder. When running
multiple instances, assign each instance a separate pair of visible GPUs.

## Software environment

- OS: Ubuntu 22.04
- Python: 3.12
- Driver / runtime: CUDA 13.2 runtime with a vLLM CUDA build
- vLLM version: 0.36.0 with `MiniCPMO5_5`
- vLLM-Omni version or commit: `515e397`

Set `MODEL_PATH` to a local snapshot of `openbmb/MiniCPM-o-5_5` at
`360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be`. The configuration must specify
text model type `qwen3_5_moe_text` and 16x vision downsampling. Speech needs
`assets/token2wav_causal_vocoder` and causal StepAudio2 from
`minicpmo-utils[tts]>=2.0.2`.

```bash
python -m pip show vllm vllm-omni
python -c "from vllm.model_executor.models.minicpmo5_5 import MiniCPMO5_5"
```

## Command

Run from the repository root. Use one profile at a time. Allow up to 30
minutes for cold initialization. Reuse a writable FlashInfer cache across
launches with the same CUDA and GPU configuration.

```bash
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-$HOME/.cache/flashinfer}"
export MODEL_PATH=/path/to/MiniCPM-o-5_5
```

Speech launch on two A100 GPUs:

```bash
python -c "from stepaudio2 import Token2wav; import torchaudio; torchaudio.load('$MODEL_PATH/assets/ref_audio_en.wav')"
vllm serve "$MODEL_PATH" --omni --trust-remote-code --port 8099 \
    --stage-init-timeout 1800 --init-timeout 1800 \
    --deploy-config vllm_omni/deploy/minicpmo_5_5_audio.yaml
```

Thinker-only launch:

```bash
VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=thinker \
    vllm serve "$MODEL_PATH" --omni --trust-remote-code --port 8099 \
    --stage-init-timeout 1800 --init-timeout 1800
```

## Verification

Check readiness with `curl -fsS http://127.0.0.1:8099/health`. Then run one
two-turn speech check with two mono 16 kHz PCM16 WAV files. The command
below omits `--ref-audio`, so the server uses the bundled
`assets/ref_audio_en.wav` or, when absent, `assets/ref_audio_zh.wav`.
Pass `--ref-audio reference.wav` to override that voice.

```bash
python examples/online_serving/barge_in_client.py \
    --url ws://127.0.0.1:8099/v1/realtime --model "$MODEL_PATH" \
    --preset minicpmo_4_5 \
    --question-wav question.wav --interrupt-wav follow_up.wav \
    --output-dir ./duplex_out
```

Do not treat a zero client exit code as success by itself. Confirm both
replies from the raw session trace and the follow-up WAV:

```bash
python - <<'PY'
import json
import wave
from pathlib import Path

out = Path("./duplex_out")
events = [json.loads(line) for line in (out / "events.jsonl").read_text().splitlines()]
dones = [event for event in events if event.get("type") == "response.done"]
assert len(dones) >= 2, dones
for event in dones:
    response = event["response"]
    assert response["status"] == "completed", response
wav_path = out / "response_2_completed.wav"
with wave.open(str(wav_path)) as wav:
    assert wav.getframerate() == 24000 and wav.getnchannels() == 1
    assert wav.getnframes() > 0
print("completed", [event["response"]["id"] for event in dones])
PY
```

The qualified check used the bundled voice. Both `response.done` events had
`status: completed`. The second reply returned
`Seven plus five equals twelve.` as a nonempty 24 kHz mono WAV
(3.28 s, peak amplitude 0.96). A Listen decision alone produces no waveform.

Qualification artifacts for that two-turn check:

- [Follow-up WAV](https://github.com/Elivis-AI/vllm-omni/raw/3872622ebd8198281ce0bb2e2bcf1be806e06bf5/two-turn/response_2_completed.wav)
- [Session trace `events.jsonl`](https://github.com/Elivis-AI/vllm-omni/blob/3872622ebd8198281ce0bb2e2bcf1be806e06bf5/two-turn/events.jsonl)
- [Session summary `summary.json`](https://github.com/Elivis-AI/vllm-omni/blob/3872622ebd8198281ce0bb2e2bcf1be806e06bf5/two-turn/summary.json)

Qualified raw timing from five two-turn speech sessions, using
`stage_gen_time_ms` on listen units after the first unit of each session.
The per-unit values are in
[`listen_stage_gen_time_ms.csv`](https://github.com/Elivis-AI/vllm-omni/blob/3872622ebd8198281ce0bb2e2bcf1be806e06bf5/timing-sessions/listen_stage_gen_time_ms.csv);
the five session traces are under
[`timing-sessions/`](https://github.com/Elivis-AI/vllm-omni/tree/3872622ebd8198281ce0bb2e2bcf1be806e06bf5/timing-sessions).

| Record | Value |
| --- | --- |
| Warm listen units | 58 |
| Median | 136.1 ms |
| Min | 129.9 ms |
| Max / P100 | 146.0 ms |
| Argmax | session 2, listen unit 4 |
| Graph-capture stall | none; the TP2 speech profile sets `enforce_eager: true` |

## Notes

- Memory usage: after speech startup, `nvidia-smi` reported 61.5 GiB on
  GPU 0 and 52.5 GiB on GPU 1. During one two-turn speech session sampled
  every second, peak memory was 61.8 GiB on GPU 0 and 56.9 GiB on GPU 1.
  The startup sample, per-second series and peak row are in
  [`memory/`](https://github.com/Elivis-AI/vllm-omni/tree/3872622ebd8198281ce0bb2e2bcf1be806e06bf5/memory).
- Prefill latency: the short input is one duplex unit of mono 16 kHz audio
  (1.0 s). The first unit of a session is a 170-token Thinker prefill.
  Later one-second units are the warm short-prefill samples in the table
  above. This is qualification evidence from a bounded run, not a
  throughput benchmark.
- Key flags: `--omni`, `--deploy-config vllm_omni/deploy/minicpmo_5_5_audio.yaml`
  for speech, and `VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=thinker` for text.
- Stage placement: Thinker TP2 on GPU 0 and GPU 1, Talker on GPU 0, vocoder
  on GPU 1.
- Known limitations: 80 GB cards cannot use the default unsharded Thinker
  graph profile. HTTP chat completions need a turn deployment, which this
  recipe does not qualify.

## Supported features

| Feature | Status |
| --- | --- |
| [Realtime duplex](../../docs/serving/realtime_duplex_api.md) | Both profiles use the realtime WebSocket endpoint |
| [Canvas positions and turn policy](../../docs/design/fullduplex.md#minicpm-o-55-duplex) | Unsliced frames, fixed slot protocol per session, sliding window off |
| Function calling | Declare tools at session creation and return each result before sending the next observation |
| Speech synthesis | Three-stage profile only, with a 4,096-position Talker budget per turn |
| Offline inference, HTTP chat completions and action capture | Outside these profiles |
