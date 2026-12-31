# SherryOmni 1.0 on RTX PRO 6000 Blackwell Server Edition

## Summary

Serve a local Valendra SherryOmni 1.0 checkpoint for spoken dialogue with
optional function calls. This development recipe uses a complete local copy
of [`valendra/sherryomni-1.0`](https://huggingface.co/valendra/sherryomni-1.0).

Use the configuration shipped with the weights. The public BF16 snapshot sets
`acoustic_adapter_rank` to `0` and stores dense attention projections. The
loader also accepts earlier snapshots that retain rank-eight acoustic residuals
with their matching configurations.

## Supported model contract

| Interface | Contract |
| --- | --- |
| Chat Completions | Text and interleaved mono WAV clips at 16 kHz, 20 ms to 30 s per clip |
| Output | Text and optional 24 kHz speech. Dave is the default speaker. |
| Tools | One automatic call per turn in this recipe. Return its ID with the result. |

## Hardware and software

Use the vLLM-Omni checkout containing this recipe and its
[CUDA installation guide](../../docs/getting_started/installation/gpu.md).
The [deployment profile](../../vllm_omni/deploy/sherry_omni.yaml)
targets one 96 GB GPU, BF16 and a 32,768-token context. Reserve at least
38.2 GiB of host RAM for the n-gram table plus runtime overhead.

## Command

Set `SNAPSHOT` to the directory described in the
[serving guide](../../docs/serving/sherry_omni.md). From the repository root:

```bash
HF_HUB_OFFLINE=1 vllm serve "${SNAPSHOT:?Set SNAPSHOT first}" --omni \
  --host 127.0.0.1 --served-model-name "SherryOmni 1.0" \
  --deploy-config vllm_omni/deploy/sherry_omni.yaml \
  --chat-template-content-format openai --enable-auto-tool-choice \
  --tool-call-parser qwen3_xml --reasoning-parser qwen3
```

## Verification

```bash
curl -fsS http://127.0.0.1:8000/health
curl -fsS http://127.0.0.1:8000/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"SherryOmni 1.0","messages":[{"role":"user","content":"Say hello in Spanish."}],"modalities":["text","audio"],"audio":{"voice":"dave","format":"pcm16"},"reasoning_effort":"low"}' \
  | jq -e '.choices[0].message | (.content | length > 0) and (.audio.data | length > 0)'
```

The check inspects the response without playing audio. See the
[async chunk guide](../../docs/design/feature/async_chunk.md) for silent
tool turns. Earlier hardware checks used a vLLM 0.35.0 environment; they
do not establish accelerator results for vLLM 0.36.0.
