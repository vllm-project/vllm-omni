# MiniCPM-o 5.5 realtime duplex on one NVIDIA B200

## Summary

| Vendor | Model | Task | Mode | Hardware | Maintainer |
| --- | --- | --- | --- | --- | --- |
| OpenBMB | MiniCPM-o 5.5 | Spoken question to text | Online duplex | 1 × NVIDIA B200 | Community |

## When to use this recipe

Stream a recorded question to a single B200 over a realtime WebSocket
and check that the Thinker returns text. The client reads a WAV file.

## Supported model contract

| Component | Configuration |
| --- | --- |
| Pipeline | `thinker_tp1`, one BF16 Thinker on one GPU, TP=1 |
| Input | Mono 16 kHz PCM16 audio in one-second units |
| Output | Text when the model chooses to speak |
| Session limits | 32,768 tokens per context, eight configured slots, one active session tested at a time |

The Thinker includes the audio and vision encoders. This check uses audio only.
The Talker and vocoder do not run in this profile.

## References

- [Public checkpoint](https://huggingface.co/openbmb/MiniCPM-o-5_5)
- [Deployment profiles](../../vllm_omni/deploy/minicpmo_5_5.yaml)
- [Realtime client example](../../examples/online_serving/barge_in_client.py)
- [B200 recipe request](https://github.com/vllm-project/vllm-omni/issues/13382#issuecomment-8226593605)

## Hardware

One NVIDIA B200 with 183,359 MiB reported by the driver. This single-device
run requires no inter-GPU communication.

## Software environment

| Component | Tested version |
| --- | --- |
| OS | Ubuntu 24.04.3 LTS |
| Python | 3.12.13 |
| NVIDIA driver | 580.126.20 with CUDA 13.2 forward compatibility (595.112.13) |
| PyTorch | 2.14.0+cu130 (CUDA 13.0) |
| vLLM | 0.36.0 |
| vLLM-Omni | [683a56f9](https://github.com/vllm-project/vllm-omni/commit/683a56f9c8809318a6e90453ea559507f8092214) |
| Transformers | 5.25.1 |
| Hugging Face CLI (`huggingface_hub`) | 2.9.0 |

On this driver the vLLM 0.36.0 wheel hit an unsupported PTX error in
FlashAttention 2 during vision encoder warmup. The tested run used
[`cuda-compat-13-2`](https://docs.nvidia.com/deploy/cuda-compatibility/forward-compatibility.html)
in the server process. If you use that package, point the loader to its
`compat` directory before launching the server. For example, with the
standard installation path, run

```bash
export LD_LIBRARY_PATH="/usr/local/cuda-13.2/compat${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
```

## Command

Run from the repository root in an environment with the CUDA build of
vLLM-Omni installed. Use a single visible B200. Set `MODEL_PATH` to the
same local snapshot in both terminals by running the first three lines
of the Bash script in each. Review the checkpoint code before
enabling remote code execution.

```bash
MODEL_PATH="$(hf download --quiet openbmb/MiniCPM-o-5_5 --revision 360ce87c6f5b6d88a0744d1cf1c5e267f2ca91be)" || exit 1
test -f "$MODEL_PATH/config.json" || exit 1
export MODEL_PATH
export VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=thinker_tp1
vllm serve "$MODEL_PATH" --omni --trust-remote-code \
    --host 127.0.0.1 --port 8099 --stage-init-timeout 1800 --init-timeout 1800
```

## Verification

In the second terminal, check readiness with `curl -fsS http://127.0.0.1:8099/health`.
Then run this Python script from the repository root. The 4.5 client preset
provides the shared PCM transport for the 5.5 model.

```python
import asyncio
import os
from pathlib import Path

from vllm_omni.clients.duplex import DuplexClient, read_pcm16_wav
from vllm_omni.clients.minicpmo_4_5 import create_duplex_session_config


async def check():
    wav = Path("tests/assets/minicpmo_4_5/response_required_16k.wav")
    config = create_duplex_session_config(
        modalities=("text",),
        temperature=0.0,
        extra_body={"force_listen_count": 5, "ls_speak_threshold": 0.0},
    )
    async with DuplexClient(
        "ws://127.0.0.1:8099/v1/realtime",
        model=os.environ["MODEL_PATH"],
        config=config,
        reconnect=None,
    ) as client:
        await client.stream_pcm(read_pcm16_wav(wav), chunk_ms=1000)
        await client.commit(create_response=False)
        async for response in client.responses():
            if response.decision == "listen":
                continue
            await response.wait()
            assert response.done_event.raw["response"]["status"] == "completed"
            assert response.text.strip()
            print(response.text)
            return
        raise RuntimeError("Session closed without a reply")


asyncio.run(asyncio.wait_for(check(), timeout=120))
```

The script checks for a completed response with nonempty text. It uses the
same five-unit listening period and zero Speak threshold as the
[duplex test](../../tests/e2e/online_serving/test_minicpmo_5_5_duplex.py).
These settings exercise the response path without testing natural turn-taking.
With the default decision settings, an earlier attempt reached the client
timeout without a completed text reply.

For normal conversation, omit the `extra_body` overrides to use the default
turn policy. If the session stays in Listen, check that the input contains
audible speech in mono 16 kHz PCM16 and that audio units reach the server.
Run the recorded check above to isolate the response path.

## Notes

The summed GPU memory of the serving processes peaked at 158,408 MiB
(154.7 GiB) in NVML samples taken about every 100 ms during startup and
the client checks. This includes cache reservations at the default
`gpu_memory_utilization=0.9`. Other processes on the device were excluded.
Allow extra time for the initial FlashInfer build and kernel downloads.

The [deployment YAML](../../vllm_omni/deploy/minicpmo_5_5.yaml) selects the
Thinker-only pipeline through the profile selector. Leave it in the server environment. Without it, the
default duplex configuration also starts speech generation stages.

## Supported features

| Feature | Scope |
| --- | --- |
| [Realtime duplex](../../docs/serving/realtime_duplex_api.md) | Single-session audio input and text output |
| [Hybrid context](../../docs/design/fullduplex.md#minicpm-o-55-duplex) | Keep the session within the context limit. Sliding-window eviction is disabled. |
| [Speech output](../../docs/serving/realtime_duplex_api.md#minicpm-o-55) | Requires a different deployment profile. Excluded from this check. |
