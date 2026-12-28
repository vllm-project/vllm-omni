# MiniCPM-o 4.5 on one Ascend 950DT

Serve [OpenBMB MiniCPM-o 4.5](https://huggingface.co/openbmb/MiniCPM-o-4_5)
with Thinker, Talker and Code2Wav on logical NPU 0. The
[default deployment](../../vllm_omni/deploy/minicpmo_4_5.yaml) uses one
replica per stage and supports both endpoints on the same server.

| Endpoint | Input exercised | Expected output |
| --- | --- | --- |
| [Chat Completions](../../docs/serving/chat_completions_api.md) | One text prompt, optionally with a reference voice | Text and mono 24 kHz speech |
| [Realtime duplex](../../docs/serving/realtime_duplex_api.md) | Streaming video and question audio | Duplex session events and a completed response |

## Tested environment

| Component | Version or configuration |
| --- | --- |
| Hardware | One Ascend 950DT (A5), 84 GiB visible HBM |
| Host | Linux aarch64, Python 3.12.16 |
| Driver and CANN | 25.6.rc3 and 9.3.0.P253 |
| PyTorch and torch-npu | 2.13.0+cpu and 2.13.0.post1+dev20261216 |
| Triton-Ascend and Transformers | 3.6.0+dev20261215 and 5.19.0 |
| vLLM and vLLM-Ascend | 0.36.0 (`770a0d5ea`) and the A5 build (`3f7a35b5c`) |
| vLLM-Omni | `main` (including [PR #13116](https://github.com/vllm-project/vllm-omni/pull/13116)) |

Follow the [NPU installation guide](../../docs/getting_started/installation/npu/npu.inc.md)
and install the [Code2Wav dependencies](../../examples/online_serving/minicpmo/README.md#installation).
Set `MODEL` to a local `OpenBMB/MiniCPM-o-4_5` checkpoint with the tokenizer,
processor and `assets/token2wav` directory. The test used ModelScope weight
shards at revision `57e2a63b47677b063558c717054de405d88a43d1`.

## Start the server

Expose one NPU (for example via `ASCEND_RT_VISIBLE_DEVICES=0`) and run from the
repository root. The timeouts allow for first-start compilation. With `--omni`,
vLLM delegates to the same CLI as the tested `vllm-omni serve` entry point.

```bash
export ASCEND_RT_VISIBLE_DEVICES=0
export MODEL=/path/to/MiniCPM-o-4_5

vllm serve "$MODEL" --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/minicpmo_4_5.yaml \
  --host 127.0.0.1 --port 19356 --stage-init-timeout 1200 --init-timeout 1600 --log-stats
```

Keep graph capture enabled. Code2Wav limits FP32 CFM residual LayerNorm
tiles to 16 rows on Ascend 950 to fit the unified buffer. The Talker uses a
boolean attention mask for fixed-KV graph replay because the TND layout on
this device rejects `pse_shift`. Other models keep updatable decode graphs.

## Verify text and speech

Wait for `/health` to return HTTP 200. In another shell with the same
`MODEL` value, request both output modalities.

```bash
curl -fsS http://127.0.0.1:19356/health
curl -fsS http://127.0.0.1:19356/v1/chat/completions \
  -H 'Content-Type: application/json' -d @- <<EOF_REQUEST
{
  "model": "$MODEL",
  "messages": [{"role": "user", "content": "Say only the words 'Good morning. The sky is blue.'"}],
  "modalities": ["text", "audio"],
  "chat_template_kwargs": {"use_tts_template": true, "enable_thinking": false},
  "temperature": 0, "seed": 42, "max_tokens": 128, "stream": false
}
EOF_REQUEST
```

Check the response choices for `message.content` and base64 WAV data in
`message.audio.data`. The smoke test returned “Good morning. The sky is blue.”
and 2.64 seconds of audio. Audio duration can vary. A separate streaming
check completed 32 requests at client concurrency 32 and two realtime
sessions. These checks cover one card and the default deployment.
