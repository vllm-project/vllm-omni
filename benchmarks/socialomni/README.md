# SocialOmni

[SocialOmni](https://github.com/MAC-AutoML/SocialOmni) evaluates speaker
attribution (Level 1) and whether and how a target participant should enter a
conversation (Level 2). This runner sends chat completions to a vLLM-Omni
server with video and embedded audio, requesting text output.

## Who input and scoring

This runner sends the full video and embedded audio for Who and records
`config.who_media_mode` as `full_clip`. The
[hosted Who protocol](https://github.com/MAC-AutoML/SocialOmni/blob/17b87aad16e208d962d7e1770a2b6a0da9d61215/evaluation/hosted-omni/README.md#L48)
cuts both streams at the query point or the end of the marked interval.
Full clips can reveal later context. Report these results separately from
hosted scores.

An empty Who selection fails before inference. A group with no samples keeps
its zero count and reports `null` for accuracy and its 95% confidence interval.
The accuracy gap is `null` unless both groups are present. Failed requests
still count in their group's denominator.

## Setup

Install vLLM-Omni following the [installation guide](../../docs/getting_started/installation/README.md).
The client requires `aiohttp`; Level 2 also needs FFmpeg with H.264 and AAC
encoders. The runner uses `ffmpeg` on `PATH`, falling back to `imageio-ffmpeg`.
For a standalone client without a model installation, run the commands below
with `uv run --no-project --with aiohttp --with imageio-ffmpeg python`.

Download the [MIT-licensed dataset](https://huggingface.co/datasets/alexisty/SocialOmni)
at the pinned revision:

```bash
uvx --from huggingface-hub hf download alexisty/SocialOmni \
    --repo-type dataset --revision 3b76009b45090eaa54007454c93a831f3cc8e1e6 \
    --local-dir /path/to/socialomni
```

The expected layout is `data/level_1/dataset.json` and
`data/level_2/annotations.json`, with videos under each level. Results include
metadata hashes and whether they match this revision; media content is not
verified by those hashes.

The client embeds video bytes in each request, following the shared
multimodal client. The server does not need access to the client's dataset or
prefix cache. Start a text-output server:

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

From the repository root, run a small deterministic selection covering both
Level 1 visibility groups and Level 2 YES/NO decisions:

```bash
uv run --no-sync python -m benchmarks.socialomni.evaluate \
    --dataset-root /data/socialomni \
    --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
    --base-url http://127.0.0.1:8091 --mini \
    --prefix-cache-dir /data/socialomni/prefixes
```

Remove `--mini` for all 2,000 Level 1 and 209 Level 2 samples. Use
`--level level1` or `--level level2` to select one level. The first 200 Level 2
records in source order also produce `first_200` metrics. This selection is
not a verified manifest of the paper's 200-item core set.

`--base-url` may include `/v1` or the complete
`/chat/completions` path. Requests respect `HTTP_PROXY`, `HTTPS_PROXY`, and
`NO_PROXY`. Set `NO_PROXY=localhost,127.0.0.1` for local servers.

## Protocol and results

Level 2 re-encodes video and audio up to the annotated timestamp before model
requests. Model prompts receive neither the reference transcript nor the
reference continuation. Responses are generated for every ground-truth YES,
even when the model predicts NO.

Candidate prompts use questions and options from the pinned dataset.

Level 1 reports accuracy, macro-F1 (the mean F1 score over four answer
positions), and accuracy by speaker visibility. Level 2 reports YES/NO
classification metrics and saves generated responses without scoring them.
Request failures and unparsable decisions remain in the denominator and
make the run exit with status 1.

Each run writes a unique JSON file under `benchmarks/results/socialomni/`,
including configuration, client versions, metadata hashes, per-sample outputs,
failures, and metrics. Client versions do not identify a remote server; retain
its launch command, model revision, and software versions alongside results.
Latency and throughput are client diagnostics.

Progress is written to stderr after warmup, at most once every five seconds
and at the end of each phase. The final stdout JSON contains the result path
and summary. `summary.elapsed_s` includes dataset loading, prefix preparation,
warmup, and model requests. It excludes server startup and result writing.

### Timing

`--max-concurrency` bounds model requests. Each non-empty model phase runs one
warmup request per configured concurrent worker; `--warmup N` overrides this
count. Warmup repeats initial samples and is discarded. Model wall time
excludes prefix encoding and warmup, but includes reading and
base64-encoding the request media. Request latency starts after that media
preparation. The runner makes up to three attempts for transient errors.

## Tests

Run the client tests in the repository development environment:

```bash
uv run --no-sync python -m pytest \
    tests/benchmarks/test_socialomni_dataset.py \
    tests/benchmarks/test_socialomni_metrics.py \
    tests/benchmarks/test_socialomni_protocol.py \
    -m 'core_model and cpu' --run-level core_model
```

The GPU regression test starts the official two-GPU Qwen3-Omni server and
runs the public command on the mini set. Install the benchmark dependencies
above. By default the test downloads the pinned metadata and four mini-set
videos (about 17 MiB) under `HF_HOME` (the Hugging Face cache directory). To use an existing dataset:

```bash
VLLM_SOCIALOMNI_DATASET_ROOT=/path/to/socialomni \
uv run --no-sync python -m pytest -sv \
    tests/e2e/accuracy/test_qwen3_omni_socialomni_expansion.py \
    -m 'full_model and omni and benchmark and cuda' --run-level full_model
```

Set `VLLM_SOCIALOMNI_MODEL` to use a local checkpoint. The test checks parsed
answers, response generation, and successful completion. The two-GPU mini
job runs in the scheduled CUDA
nightly pipeline (`NIGHTLY=1`) without a dataset-path override. Changes to
files in a pull request do not trigger this job. It does not run the full
dataset.

Reference: [SocialOmni paper](https://arxiv.org/abs/2603.16859).
