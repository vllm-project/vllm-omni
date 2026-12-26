# SocialOmni

[SocialOmni](https://github.com/MAC-AutoML/SocialOmni) evaluates speaker
attribution (Level 1, Who). This runner sends video with embedded audio to a
vLLM-Omni chat completions endpoint and requests a text answer.

## Setup

Install vLLM-Omni following the [installation guide](../../docs/getting_started/installation/README.md).
The standalone client requires only `aiohttp` in addition to Python.

Download the [MIT-licensed dataset](https://huggingface.co/datasets/alexisty/SocialOmni)
at the pinned revision:

```bash
uvx --from huggingface-hub hf download alexisty/SocialOmni \
    --repo-type dataset --revision 3b76009b45090eaa54007454c93a831f3cc8e1e6 \
    --local-dir /path/to/socialomni
```

The runner expects `data/level_1/dataset.json` and its videos. The metadata
hash checks the annotations only. The server receives inline video and
does not need local dataset access.

Start a text-output server.

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni \
    --host 127.0.0.1 --port 8091 \
    --deploy-config vllm_omni/deploy/qwen3_omni_moe_thinking.yaml \
    --max-model-len 65536
```

The upstream deployment configuration uses two GPUs and text output only,
including when loading Instruct weights. Choose device and context settings
that fit the videos and hardware; see the
[Qwen3-Omni serving guide](../../examples/online_serving/qwen3_omni/README.md).
The request contains one `video_url` and
`mm_processor_kwargs.use_audio_in_video=true`. The video URL contains the
base64-encoded video; no separate audio item is sent.

## Evaluation

From the repository root, run a deterministic selection covering both
visibility groups. Remove `--mini` for the full split.

```bash
uv run --no-project --with aiohttp python -m benchmarks.socialomni.evaluate \
    --dataset-root /path/to/socialomni \
    --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
    --base-url http://127.0.0.1:8091 --mini
```

Inspect the JSON in `benchmarks/results/socialomni` for Who accuracy,
visibility breakdowns, request failures and run provenance.
