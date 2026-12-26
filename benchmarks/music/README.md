# Music serving benchmark

`bench_music` is a convenience wrapper around `vllm bench serve --omni`. The `wildsongbench` dataset and `music` backend are also available directly through `vllm bench serve`. The dataset maps lyrics to `input` and style tags to `instructions`. The backend requests a complete WAV through the non-streaming mode supported by YuE2.

Start a YuE2 server, then run from the repository root in the project environment.

```sh
python -m benchmarks.music.bench_music \
  --host localhost --port 8000 --model m-a-p/YuE2-3B \
  --output-dir runs/yue2 --num-prompts 32 --num-warmups 2 \
  --max-concurrency 2 --extra-params '{"cot":"full","cfg_scale":1}'
```

For an HTTPS endpoint or a reverse proxy with a path prefix, pass `--base-url` after `--` to forward the full address to `vllm bench serve`.

```sh
python -m benchmarks.music.bench_music \
  --model m-a-p/YuE2-3B \
  --output-dir runs/yue2-https --num-prompts 32 --num-warmups 2 \
  --max-concurrency 2 --extra-params '{"cot":"full","cfg_scale":1}' \
  -- --base-url https://music.example/bench
```

This sends requests to `https://music.example/bench/v1/audio/speech`. Replace `https://music.example/bench` with your service's base URL.

## Direct CLI usage

```sh
vllm bench serve --omni \
  --backend music --endpoint /v1/audio/speech \
  --host localhost --port 8000 --model m-a-p/YuE2-3B \
  --dataset-name wildsongbench --dataset-path /path/to/wildsong.json \
  --num-prompts 32 --num-warmups 2 --max-concurrency 2 \
  --save-result --result-dir runs/yue2 --result-filename benchmark.json \
  --percentile-metrics e2el,audio_duration,audio_rtf --metric-percentiles 50,95 \
  --candidates-per-prompt 1 \
  --extra-body '{"extra_params":{"cot":"full","cfg_scale":1}}'
```

`--num-prompts` counts source prompts before candidate expansion. Both entry points use the same dataset, request backend, timing, WAV output, and optional PER evaluation. Both accept `--candidates-per-prompt`, `--per-eval`, `--asr-repeats`, and `--asr-timeout`.

Omit `--num-prompts` to run all rows. Use `--dataset-revision` to pin the Hub revision or `--dataset-path` to supply a local JSON/JSONL file with the same `prompt` field. Prompts are taken in dataset order. By default generation requests omit the seed, so YuE2 chooses a random seed for each candidate. Set `--request-seed 831001` to send that exact seed for every candidate and warmup.

Use `--candidates-per-prompt` to set the number of candidates (default 1). `--num-prompts` counts prompts before candidate expansion, and `--max-concurrency` limits in-flight generation requests across all candidates.

Add `--per-eval` for lyric scoring after generation. When using this option, start a separate Qwen3-ASR server before running the benchmark and make sure the benchmark client can reach it.
Neither `bench_music` nor `vllm bench serve` starts the ASR server automatically.

```bash
vllm serve Qwen/Qwen3-ASR-1.7B --host 127.0.0.1 --port 8092
```

Both languages use Qwen3-ASR via `http://127.0.0.1:8092/v1/audio/transcriptions`.
Pass `--asr-url` to override the full transcription URL and set `WILDSONG_ASR_MODEL` to override the served model name.
The ASR server controls device placement. Use the same ASR checkpoint and serving settings across comparisons.

Each ASR request uploads the candidate WAV and sends `model` and a fixed `temperature=0`.
The request omits `language` so the ASR server detects it from the audio.
The ASR server supplies the defaults for all other decoding settings, including the output token limit.

After generation, the client transcribes one WAV at a time, including repeated passes for each candidate.
`--max-concurrency` and `bench_music --request-timeout` (`--omni-request-timeout-s` in `vllm bench serve`) apply only to generation.
`--asr-timeout` sets the ASR HTTP timeout in seconds and defaults to `300`.
The timeout applies to each network operation (connect, read, write, or pool acquisition), not the total scoring time.

Append `--per-eval --candidates-per-prompt 2 --asr-repeats 4` to use two candidates and four ASR passes per candidate.
The evaluator converts English to phonemes and Chinese to tone-marked pinyin syllables. It routes lyrics containing Han characters to Chinese after removing section tags.
It takes the lowest PER across passes for each candidate and then selects the lowest-PER candidate for each prompt.
Ties use the first pass or candidate. The results retain all attempts. A prompt with a failed candidate or ASR pass is excluded from selection.
The summary reports micro PER by language as total edits divided by total reference units across the selected candidates.

Install the evaluator dependencies with `pip install 'vllm-omni[dev]'`.
For English PER, prepare the NLTK resources in the scoring environment before running:

```sh
python -m nltk.downloader cmudict averaged_perceptron_tagger averaged_perceptron_tagger_eng
```

The legacy tagger resource satisfies the import-time check in `g2p-en`.
Recent NLTK versions load the `_eng` resource during tagging.
For offline scoring, also cache the ASR checkpoints in advance.

`bench_music --output-dir` forwards to `vllm bench serve --result-dir`. This directory contains the WAVs, per-candidate `results.jsonl`, and WildSongBench evaluation `summary.json`. On success, `bench_music` also saves the standard serving metrics to `benchmark.json`, including throughput and P50/P95 for E2E latency, WAV duration, and RTF. Use the same save and percentile flags shown above when invoking `vllm bench serve` directly. E2EL measures from HTTP dispatch through receipt of the full response. RTF is E2EL divided by WAV duration. Audio throughput uses total audio seconds divided by the measured batch wall time, which includes client WAV handling. Warmups and scoring are outside the measured window. The summary records scoring time separately. Requests that fail are recorded and cause a nonzero exit status.

## Scope and limitations

The benchmark measures the music-generation model's current semantic output contract. Music generation models are currently evaluated through the complete non-streaming response; this reflects the model serving path used here and does not claim that the shared speech endpoint cannot stream audio for other model families.

RTF is end-to-end response latency divided by returned WAV duration. For YuE2, this latency includes request handling, ABC planning when enabled, AR generation, NAR/VAE decoding, and response handling. When `cot` is set to `melody` or `full`, ABC planning can add latency without increasing the returned audio duration. In addition, the same seed can produce different ABC token lengths, so RTF comparisons should keep the checkpoint, prompt, ABC settings, and workload fixed.

Both English and Chinese PER use `Qwen/Qwen3-ASR-1.7B` by default. The ASR server detects the language from the audio. Keep the ASR checkpoint, decoding settings, and scoring dependencies fixed across comparisons.
