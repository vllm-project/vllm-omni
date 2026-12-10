# vLLM-Omni Benchmark CLI Guide

The vllm bench command launches the vLLM-Omni benchmark to evaluate the performance of multimodal models.

## Notes

vLLM-Omni registers the `openai-chat-omni`, `openai-audio-speech`,
`openai-image-edits-omni`, `daily-omni`, `openai-realtime-duplex`,
`openai-realtime-tts`, and `openai-realtime-chat` serving benchmark backends.
It also adds the `omniinteract` and `full-duplex-bench` datasets.

`openai-chat-omni` retries explicit `ServiceUnavailableError` responses with
code 503 up to three times, provided no text, reasoning, tool, audio, or image
output has arrived. This includes retryable multimodal cache misses reported
inside an HTTP 200 SSE stream. Other server errors and partial responses remain
failed requests. Request latency and time to first output include failed
attempts and retry delays.

## Basic Parameter Description

You can use `vllm bench serve --omni --help=all` to get descriptions of all parameters. The commonly used parameters are described below:

- `--omni`
  Enable Omni (multimodal) mode, supporting multimodal inputs and outputs such as images, videos, and audio.

- `--backend`
  Specify the backend adapter. vLLM-Omni adds `openai-chat-omni`, `openai-audio-speech`, `openai-image-edits-omni`, `daily-omni`, `openai-realtime-duplex`, `openai-realtime-tts`, and `openai-realtime-chat` to the upstream vLLM backend choices.

  The three WebSocket backends all talk to `/v1/realtime`, but they drive different turn shapes:

  | Backend | Turn shape |
  | --- | --- |
  | `openai-realtime-duplex` / `openai-realtime-tts` | One session per utterance; the target text rides the session context (`duplex_initial_user_text`) and the client streams silence so a model-native duplex session has audio units to speak on. Reports server-side `ttft_ms`/`ttfp_ms` when the server returns them, and Stage-0 engine TPOT. |
  | `openai-realtime-chat` | One session per utterance; the target text is a `conversation.item.create` message and real reference speech is streamed as an ordinary audio turn. Reports client-observed timings measured from the end of that speech. Requires `--seed-tts-reference-as-input`. |

  Because those two report from different origins, their TTFT/TTFP/RTF numbers are not comparable with each other.

- `--model`
  The model identifier to load, filled according to the models supported by vLLM-Omni.

- `--endpoint`
  The API endpoint exposed externally, to which clients send their requests.

- `--dataset-name`
  The name of the dataset used; `random-mm` generates random multimodal inputs (images, videos, audio),
  `omniinteract` replays official OmniInteract videos, `full-duplex-bench` replays local
  Full-Duplex-Bench v1.0/v1.5 audio, and `videomme` loads Video-MME MCQ videos
  (`lmms-eval/Video-MME`, MiniCPM OmniEvalKit packing).

- `--num-prompts`
  The total number of requests to send, an integer.

- `--max-concurrency`
  "Maximum number of concurrent requests. This can be used "
        "to help simulate an environment where a higher level component "
        "is enforcing a maximum number of concurrent requests. While the "
        "--request-rate argument controls the rate at which requests are "
        "initiated, this argument will control how many are actually allowed "
        "to execute at a time. This means that when used in combination, the "
        "actual request rate may be lower than specified with --request-rate, "
        "if the server is not processing requests fast enough to keep up."

- `--request-rate`
  "Number of requests per second. If this is inf, "
        "then all the requests are sent at time 0. "
        "Otherwise, we use Poisson process or gamma distribution "
        "to synthesize the request arrival times."

- `--ignore-eos`
  "Set ignore_eos flag when sending the benchmark request."

- `--metric-percentiles`
  Comma-separated list of percentiles for selected metrics. "
        "To report 25-th, 50-th, and 75-th percentiles, use \"25,50,75\". "
        "Default value is \"99\"."
        "Use \"--percentile-metrics\" to select metrics.

- `--percentile-metrics`
        "Comma-separated list of selected metrics to report percentiles."
                    "This argument specifies the metrics to report percentiles."
                    'Allowed metric names are "ttft", "tpot", "itl", "ttfc", "tpoc", "icl", '
                    '"tpop", "e2el", "audio_ttfp", "audio_rtf", "audio_duration", '
                    '"audio_underrun", "audio_max_single_underrun", "total_underrun", "audio_underrun_event_count", '
                    '"audio_underrun_ratio", "audio_underrun_events_per_minute", "audio_continuity_rate". '

### Streaming audio continuity

Add `audio_underrun,audio_continuity_rate` to `--percentile-metrics` for
`openai-chat-omni` (also its `daily-omni` alias), `openai-realtime-duplex`,
or `openai-audio-speech`. For example, append the following to an existing
audio-output benchmark command:

```bash
--percentile-metrics ttft,tpot,itl,e2el,audio_ttfp,audio_rtf,audio_underrun,audio_max_single_underrun,total_underrun,audio_underrun_event_count,audio_underrun_ratio,audio_underrun_events_per_minute,audio_continuity_rate
```

`audio_underrun` preserves its legacy cumulative-deficit meaning and
equals `total_underrun`. The new `audio_max_single_underrun` measures the
largest **individual playback stall** in seconds per response.
Let chunk `i` arrive at `t_i`, contain `d_i` seconds, and let `E_i` be its
scheduled playback end. Start with `E_0 = t_0 + d_0`, then compute:

```text
g_i = max(0, t_i - E_(i-1))
E_i = max(t_i, E_(i-1)) + d_i
audio_max_single_underrun = max(g_i)
audio_underrun = total_underrun = sum(g_i)
audio_underrun_event_count = count(g_i > 0)
audio_underrun_ratio = total_underrun / (sum(d_i) + total_underrun)
audio_underrun_events_per_minute = event_count / (sum(d_i) / 60)
```

Playback starts at the first non-empty audio chunk. First-packet waiting and
waiting for EOF / `response.done` are excluded. This simulates FIFO playback;
it does not measure an actual audio device or detect acoustic artifacts.
Gaps at or below `1e-9` seconds are ignored to avoid roundoff-generated stalls.
All time metrics and their saved statistics use `_s`, in seconds. Counts,
ratios and events/minute have no time suffix. All means and percentiles are
computed from response values with equal response weights; the event sum is
also saved as `total_audio_underrun_events`. Ratios are in the range 0-1.

`audio_continuity_rate` remains the fraction of measured responses whose
**total_underrun**, rather than their largest individual stall, is at most
`VLLM_OMNI_BENCH_AUDIO_CONTINUITY_THRESHOLD_S` (default: `0.1` seconds).
It prints as a percentage; `audio_continuity_ok_rate` is an accepted selector
alias and the saved JSON key (a value from 0 to 1). A rate has no latency
percentiles. Use the same threshold when comparing runs.

Measurement scope:

- Chat: one sample per successful request with decodable WAV audio deltas.
  WAV headers are excluded from audio duration. Non-WAV formats, absent audio,
  or invalid/inconsistent WAV chunks are unmeasured. Request audio output,
  for example with `--extra-body '{"modalities":["text","audio"],"response_format":"wav"}'`.
- Duplex: one sample per completed PCM16 audio reply (`response_id`), including
  OmniInteract sessions. Replies are evaluated independently, so listening
  periods between replies do not count as underruns. Cancelled, failed,
  incomplete, LISTEN-only and invalid-audio replies are excluded. A session
  with multiple replies contributes multiple samples.
- A single audio chunk produces zero underrun because it has no inter-chunk
  gap; use `audio_ttfp` alongside continuity to assess startup latency.

The console reports the measured sample count. With no measured samples the
rate is `N/A`, saved as JSON `null`, rather than 100%. Saved results include
`num_audio_continuity_samples` and `audio_continuity_samples` with request
indices, duplex response IDs where applicable, maximum/total stalls, event count,
ratio, events per minute, audio duration, pass/fail, chunk count and threshold. Failed benchmark requests do not enter this rollup.

### Additional parameters

- `--goodput`
  Specify request-level service objectives as space-separated `KEY:VALUE` pairs, with values in milliseconds.
  Supported metrics are `ttft`, `tpot`, `e2el`, and `audio_ttfp`. When multiple objectives are supplied, a
  request contributes to goodput only when it satisfies every objective, for example
  `--goodput ttft:500 audio_ttfp:1000`.

- `--print-stage`
Print per-stage benchmark metrics for --omni serving when stage metrics are returned by the server. Disabled by default.

- `--save-result`
Specify to save benchmark results to a json file

  Omni results include `benchmark_end_time`, a local ISO 8601 timestamp captured
  at the end of the timed run, before metric computation and optional accuracy
  evaluation. Subtract `duration` (seconds) to locate the measured window when
  aligning device-utilization samples. The legacy `date` records result creation
  after postprocessing and is not the measurement boundary. Client and sampler
  clocks and timezones must agree. Older result files without `benchmark_end_time`
  cannot establish a sampling window from `date` alone.

- `--save-detailed`
"When saving the results, whether to include per request "
        "information such as response, error, ttfs, tpots, etc."

- `--result-dir`
 "Specify directory to save benchmark json results."
        "If not specified, results are saved in the current directory."

- `--result-filename`
"Specify the filename to save benchmark json results."
        "If not specified, results will be saved in "
        "{label}-{args.request_rate}qps-{base_model_id}-{current_dt}.json"

- `--random-prefix-len`
  Number of fixed prefix tokens before the random context in a request.
  The total input length is the sum of random-prefix-len and a random
  context length sampled from [input_len *(1 - range_ratio),
  input_len* (1 + range_ratio)].Only the random and random-mm modes
  support this parameter.

- `--random-input-len`
  Number of input tokens per request.Only the random and random-mm modes support this parameter.

- `--random-output-len`
  Number of output tokens per request.Only the random and random-mm modes support this parameter.

- `--random-range-ratio`
  Range ratio for sampling input/output length,
  used only for random sampling. Must be in the range [0, 1) to define
  a symmetric sampling range
  [length *(1 - range_ratio), length* (1 + range_ratio)].
  Only the random and random-mm modes support this parameter.

- `--random-mm-base-items-per-request`
  Base number of multimodal items per request for random-mm.
  Actual per-request count is sampled around this base using
  --random-mm-num-mm-items-range-ratio.
  Only the random-mm mode supports this parameter.

- `--random-mm-limit-mm-per-prompt`
  Per-modality hard caps for items attached per request, e.g.
  '{"image": 3, "video": 1, "audio": 1}'. The sampled per-request item
  count is clamped to the sum of these limits. When a modality
  reaches its cap, its buckets are excluded and probabilities are
  renormalized.
  Only the random-mm mode supports this parameter.

- `--random-mm-num-mm-items-range-ratio`
  Range ratio r in [0, 1] for sampling items per request.
  We sample uniformly from the closed integer range
  [floor(n*(1-r)), ceil(n*(1+r))]
  where n is the base items per request.
  r=0 keeps it fixed; r=1 allows 0 items. The maximum is clamped
  to the sum of per-modality limits from
  --random-mm-limit-mm-per-prompt.
  An error is raised if the computed min exceeds the max.
  Only the random-mm mode supports this parameter.

- `--random-mm-bucket-config`
  The bucket config is a dictionary mapping a multimodal item
  sampling configuration to a probability.
  Currently allows for 3 modalities: audio, images and videos.
  A bucket key is a tuple of (height, width, num_frames)
  The value is the probability of sampling that specific item.
  Example:
  --random-mm-bucket-config
  "{(256, 256, 1): 0.5, (720, 1280, 16): 0.4, (0, 1, 5): 0.10}"
  First item: images with resolution 256x256 w.p. 0.5
  Second item: videos with resolution 720x1280 and 16 frames
  Third item: audios with 1s duration and 5 channels w.p. 0.1
  OBS.: If the probabilities do not sum to 1, they are normalized.
  Only the random-mm mode supports this parameter

## Usage Examples

### Online Benchmark

<details class="admonition abstract" markdown="1">
<summary>Show more</summary>

First start serving your model:

```bash
vllm serve Qwen/Qwen2.5-Omni-7B --omni
```

Then run the benchmarking for sharegpt:

```bash
# download dataset
# wget https://huggingface.co/datasets/anon8231489123/ShareGPT_Vicuna_unfiltered/resolve/main/ShareGPT_V3_unfiltered_cleaned_split.json
vllm bench serve \
  --omni \
  --port 43845 \
  --model /home/models/Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --endpoint /v1/chat/completions \
  --backend openai-chat-omni \
  --num-prompts 2 \
  --dataset-name sharegpt \
  --dataset-path ShareGPT_V3_unfiltered_cleaned_split.json \
  --percentile-metrics ttft,tpot,itl,e2el
```

If successful, you will see the following output:

```text
============ Serving Benchmark Result ============
Successful requests:                     2
Failed requests:                         0
Benchmark duration (s):                  81.63
Request throughput (req/s):              0.02
Peak concurrent requests:                2.00
----------------End-to-end Latency----------------
Mean E2EL (ms):                          56966.13
Median E2EL (ms):                        56966.13
P99 E2EL (ms):                           81016.80
================== Text Result ===================
Total input tokens:                      36
Total generated tokens:                  5926
Output token throughput (tok/s):         72.60
Peak output token throughput (tok/s):    103.00
Peak concurrent requests:                2.00
Total Token throughput (tok/s):          73.04
---------------Time to First Token----------------
Mean TTFT (ms):                          124.76
Median TTFT (ms):                        124.76
P99 TTFT (ms):                           156.10
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          481.30
Median TPOT (ms):                        481.30
P99 TPOT (ms):                           947.55
---------------Inter-token Latency----------------
Mean ITL (ms):                           25.11
Median ITL (ms):                         0.33
P99 ITL (ms):                            25.17
================== Audio Result ==================
Total audio duration generated(s):       3.95
Total audio frames generated:            94890
Audio throughput(audio duration/s):      0.05
==================================================
```

Or run the benchmarking for random:

```bash
vllm bench serve \
  --omni \
  --port 43845 \
  --endpoint /v1/chat/completions \
  --backend openai-chat-omni \
  --model /home/models/Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --dataset-name random \
  --num-prompts 2 \
  --random-prefix-len 5 \
  --random-input-len 10 \
  --random-output-len 100 \
  --percentile-metrics ttft,tpot,itl,e2el,audio_ttfp,audio_rtf \
  --ignore-eos
```

If successful, you will see the following output:

```text
============ Serving Benchmark Result ============
Successful requests:                     2
Failed requests:                         0
Benchmark duration (s):                  3.89
Request throughput (req/s):              0.51
Peak concurrent requests:                2.00
----------------End-to-end Latency----------------
Mean E2EL (ms):                          3824.76
Median E2EL (ms):                        3824.76
P99 E2EL (ms):                           3888.54
================== Text Result ===================
Total input tokens:                      30
Total generated tokens:                  10101
Output token throughput (tok/s):         2595.57
Peak output token throughput (tok/s):    111.00
Peak concurrent requests:                2.00
Total Token throughput (tok/s):          2603.28
---------------Time to First Token----------------
Mean TTFT (ms):                          117.15
Median TTFT (ms):                        117.15
P99 TTFT (ms):                           142.69
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          0.73
Median TPOT (ms):                        0.73
P99 TPOT (ms):                           0.74
---------------Inter-token Latency----------------
Mean ITL (ms):                           16.47
Median ITL (ms):                         16.19
P99 ITL (ms):                            52.55
================== Audio Result ==================
Total audio duration generated(s):       15.79
Total audio frames generated:            379050
Audio throughput(audio duration/s):      4.06
---------------Time to First Packet---------------
Mean AUDIO_TTFP (ms):                    3701.37
Median AUDIO_TTFP (ms):                  3701.37
P99 AUDIO_TTFP (ms):                     3762.25
-----------------Real Time Factor-----------------
Mean AUDIO_RTF:                          0.47
Median AUDIO_RTF:                        0.47
P99 AUDIO_RTF:                           0.48
==================================================
```

Notes:
For the HTTP chat-omni and audio-speech backends, audio RTF uses client request
start to receipt of the last non-empty audio payload, divided by generated audio
duration. Trailing usage events (chat) or delayed stream EOF (speech) remain in
E2EL but do not increase audio RTF. Mean RTF averages the individual request ratios; aggregate
RTF divides summed audio-completion latencies by summed audio durations.

Saved results include `request_audio_metrics` in input request order. Each
successful audio request carries `audio_latency_s` and `audio_duration_s`;
failed, non-audio or unsupported measurements are `null`. This metadata is
independent of server stage metrics and remains present without `--save-detailed`.
Duplex backends keep their per-response/session clocks described below and do
not synthesize a request audio-completion latency from their mean RTF.

</details>

### Full-Duplex-Bench Native Realtime Replay

`full-duplex-bench` streams the official v1.0 or v1.5 audio into one native
`/v1/realtime` session per benchmark session. It measures serving performance;
it does not run the Full-Duplex-Bench ASR or quality evaluators.

```bash
vllm bench serve --omni \
  --backend openai-realtime-duplex --endpoint /v1/realtime \
  --base-url http://127.0.0.1:8000 \
  --model openbmb/MiniCPM-o-4_5 \
  --dataset-name full-duplex-bench \
  --dataset-path /path/to/Full-Duplex-Bench/dataset \
  --fdb-version 1.5 --fdb-max-per-subset 2 \
  --fdb-ref-audio /path/to/reference.wav \
  --num-prompts 8 --disable-shuffle --max-concurrency 1 \
  --num-warmups 0 --ready-check-timeout-sec 0 \
  --save-result --result-dir ./fdb-runs
```

To replay the identical dataset through an SGLang-Omni native duplex server,
change only the backend and server identity:

```bash
vllm bench serve --omni \
  --backend sglang-realtime-duplex --endpoint /v1/realtime \
  --base-url http://127.0.0.1:30000 \
  --model openbmb/MiniCPM-o-4_5 \
  --dataset-name full-duplex-bench \
  --dataset-path /path/to/Full-Duplex-Bench/dataset \
  --fdb-version 1.5 --fdb-max-per-subset 2 \
  --fdb-ref-audio /path/to/reference.wav \
  --num-prompts 8 --disable-shuffle --max-concurrency 1 \
  --num-warmups 0 --ready-check-timeout-sec 0 \
  --save-result --result-dir ./fdb-sglang-runs
```

`--dataset-path` may point directly at a version directory containing the
subset directories, or at its parent containing `v1.0/` and `v1.5/`.
`--fdb-subsets` and `--fdb-sample-ids subset/sample ...` select exact inputs;
`--fdb-max-per-subset` takes the first N samples in natural numeric order.
`--num-prompts` remains the global session cap over that candidate pool. Unless
`--disable-shuffle` is set, source samples are shuffled with `--seed`.

Every v1.0 source sample produces one session from `input.wav`. Every v1.5
source pair produces two adjacent sessions, first `input.wav` (overlap) and
then `clean_input.wav` (control). Accordingly, `--num-prompts` counts sessions
and must be even for v1.5; `0` selects all complete pairs. Pair selection and
shuffling happen before expansion, so a run never drops one half of a pair.
The default is two sessions and one concurrent session.

Both backends use the same decoded input, realtime pacing, replay lifecycle and
metric collector. The vLLM backend commits input and acknowledges playback;
the SGLang backend uses its native `sglang.input_audio.end` / `drained`
handshake and timestamped image events. Use an SGLang server that reports
`tail_status: "complete"` and `tail_units` on the drain acknowledgement. The
benchmark checks that the entire input was consumed and that every response
and audio stream finished before the acknowledgement, then waits for a
correlated `session.closed`. A verified listen-only session is valid. A legacy
or limited drain, incomplete response, or failed close is not scored; any PCM
already received is retained under `failed_sessions/`.
`--fdb-turn-detection none` is the
default for MiniCPM-o and is required by the SGLang backend. Reference
audio is encoded once and shared by all sessions. Each invocation creates a
new `run-*` artifact directory under `--result-dir`, containing per-session
response metadata and `duplex_metrics.json`. Each successful session that
emits audio also writes a same-stem `.wav` beside its response JSON. The WAV is
mono PCM16 at the negotiated output sample rate. For sessions with multiple
responses, it concatenates emitted audio in response creation order without
inserting synthetic silence. If `--result-dir` is omitted,
artifacts default to `full-duplex-bench-output/`. Standard TTFT, audio TTFP and
per-response RTF use the backend-provided response metrics when present;
separately named `duplex_client_*` and `duplex_stream_*` fields retain
client-observed timing.

Pass `--fdb-save-conversation-audio` to also save three synchronized PCM16 WAVs
for each successful session. The `.user.wav` track starts at input replay time,
and the `.assistant.wav` track queues PCM using client receive timestamps.
The `.conversation.wav` file places the user on the left and the assistant on
the right. The headless replay starts the assistant at its first audio packet
and preserves underrun gaps and overlapping speech. It plays received audio
in order without device buffering or cancellation-driven queue truncation.
Rendering takes place after the benchmark timing window.

The accompanying `.timeline.json` lists decoded audio chunks in receive order.
Each row records the response ID, zero-based chunk index within that response,
client arrival time in seconds from input replay start, and the original PCM
sample rate and frame count. The half-open range
`[playback_start_frame, playback_end_frame)` refers to the rendered assistant
WAV at the timeline's `sample_rate_hz`. Read this range to extract the chunk
without any surrounding underrun silence, then use `arrival_s` to feed it to
another playback policy. The user track starts at zero and `user_frames` ends
where the input ends, before any padding added to match the assistant track.

For a controlled MiniCPM-o comparison, pass one shared sampling object to both
backends:

```bash
--extra-body '{"sampling":{"temperature":0.7,"top_p":0.8,"top_k":20,"repetition_penalty":1.05,"force_listen_count":0}}'
```

The adapters lower this object to each backend's native session shape. A
top-level value in `--extra-body` overrides its same-named nested sampling
value. Both adapters default `force_listen_count` to zero, so model response
eligibility starts at the same input unit even when the object is omitted.
For SGLang, only the common sampling fields may use the top-level shorthand;
put backend-specific settings under `sglang`, and the adapter rejects sampling
fields that the server does not list in its negotiated capabilities.
Every sample metadata file records the requested sampling configuration; the
SGLang adapter also records the configuration echoed by `session.updated` and
the server's supported sampling fields.

For SGLang, standard TTFT and audio TTFP come from its top-level
`response_request_metrics`. Each backend defines its own server timer, so
compare client-observed metrics when evaluating the two deployments.
`duplex_audio_delivery_rtf` uses the same first-to-last PCM receive window
for both backends. Report it alongside playback underrun and session failures.

### Omni-DuplexEval Realtime Benchmark

Omni-DuplexEval uses the same serving-benchmark lifecycle as OmniInteract. Each
selected video is one session/request, not one request per model response:

```bash
vllm bench serve --omni \
  --backend openai-realtime-duplex \
  --dataset-name omni-duplex-eval \
  --dataset-path Hothan/Omni-DuplexEval \
  --model openbmb/MiniCPM-o-4_5 \
  --base-url http://127.0.0.1:8000 --endpoint /v1/realtime \
  --duplex-eval-ref-audio /path/to/reference.wav \
  --duplex-eval-response-root ./duplex-eval-runs \
  --duplex-eval-split PR_correction \
  --num-prompts 3 --disable-shuffle --max-concurrency 1 --num-warmups 0 \
  --ready-check-timeout-sec 0 --save-result
```

The SGLang-Omni form uses the same dataset options:

```bash
vllm bench serve --omni \
  --backend sglang-realtime-duplex --endpoint /v1/realtime \
  --base-url http://127.0.0.1:30000 \
  --model openbmb/MiniCPM-o-4_5 \
  --dataset-name omni-duplex-eval \
  --dataset-path Hothan/Omni-DuplexEval \
  --duplex-eval-ref-audio /path/to/reference.wav \
  --duplex-eval-response-root ./duplex-eval-sglang \
  --duplex-eval-split PR_correction \
  --num-prompts 3 --disable-shuffle --max-concurrency 1 --num-warmups 0 \
  --ready-check-timeout-sec 0 --save-result
```

`--dataset-path` accepts the existing loader's HF dataset ID, local dataset mirror,
Parquet file or JSON/JSONL manifest. It defaults to `Hothan/Omni-DuplexEval`.
Use `--duplex-eval-family`, `--duplex-eval-ids` and `--duplex-eval-media-root` for
filtering and local media. The default is three samples and single concurrency;
`--num-prompts 0` selects all, and oversized counts use every available sample
without repeating it. `--seed` controls shuffling; `--disable-shuffle` preserves
dataset order.

For performance runs without judging, `--duplex-sample-pool-size N` selects a
fixed pool and repeats it to reach `--num-prompts`, with distinct output
identities. With this option, `--num-prompts 0` selects exactly `N` samples,
rather than the full dataset. The same pool behavior applies to OmniInteract;
answer evaluation and oversampling with `--no-oversample` are rejected.

For a Qwen3-Omni server started with `vllm_omni/deploy/qwen3_omni_duplex.yaml`,
use the same entrypoint with server-detected turns and no reference audio:

```bash
vllm bench serve --omni \
  --backend openai-realtime-duplex --endpoint /v1/realtime \
  --base-url http://127.0.0.1:8000 \
  --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --dataset-name omni-duplex-eval --dataset-path Hothan/Omni-DuplexEval \
  --duplex-eval-split PR_correction --duplex-eval-turn-detection server_vad \
  --duplex-eval-instructions "Reply briefly to the user's latest request." \
  --duplex-eval-response-root ./duplex-eval-qwen3 \
  --num-prompts 3 --disable-shuffle --max-concurrency 1 --num-warmups 0 \
  --ready-check-timeout-sec 0 --save-result
```

`--duplex-eval-turn-detection` defaults to `none`, preserving the native duplex
runner's explicit commit. With `server_vad`, the runner sends audio in 32 ms appends
(one 512-sample detector frame at 16 kHz), appends trailing silence, and waits for
observed speech/responses to settle. A larger append can span the end of one turn
and the start of the next, hiding the earlier endpoint. Video sampling still uses
`--duplex-eval-fps`; native duplex retains its 1000 ms default audio units. The
sample metadata records the effective `unit_ms`. Audio pacing uses a cumulative
monotonic deadline so sending and frame processing do not add a full extra sleep
to every append. The standalone `generate` command rejects `server_vad` combined
with `--pace as-fast-as-possible`, which compresses turn and playback timing.
When audio ends before the video, the runner pads it with silence to cover the
clip before applying its existing turn-ending behavior. Each sampled frame goes
into its audio interval `[start, end)`; frames on a boundary belong to the next
interval. Up to two frames fit in an append. A higher density fails explicitly;
reduce `--duplex-eval-fps` (or standalone `--fps`) instead of dropping frames.
To replace standalone responses generated before this correction, use
`generate --overwrite` or a new response directory.
With `server_vad`, the full video continues after speech ends: silent audio and
later frames are still sent before the extra VAD tail silence. Speech can end a
turn before the clip finishes; later image items update the session context but
do not themselves trigger another response. Input coverage therefore does not
guarantee that every post-speech frame contributes to an answer.
Settling is not an acknowledgement
that all final input has been processed. Frames use the transport advertised by
the server: native video frames or bounded image conversation items for Qwen3.
`--duplex-eval-instructions` defaults to the native duplex prompt; passing an empty
string uses the server's default instructions. `--duplex-eval-ref-audio` is optional
for Qwen3 and remains available for models that require a reference voice.

The CUDA nightly configuration
`tests/dfx/perf/tests/test_qwen3_omni_duplex_omni_duplex_eval.json` measures and
judges 120 distinct `PR_correction` sessions at concurrency 8. Two GPUs run
Qwen3-Omni; a third runs the text-only `Qwen/Qwen2.5-7B-Instruct` judge.
Dataset revision `de63329f76daa5e0c604363ef6a2c383dfba45f6` is pinned. The selected
IDs are `0–132` excluding `1, 6, 19, 30, 37, 47, 71, 73, 83, 88, 89, 91, 105`:

- `1, 6, 30, 71, 83, 105` require historical visual or event evidence.
- `19, 47, 73, 88, 89, 91` depend on the original soundtrack.
- `37` uses a spoken cue to locate the visual correction.

The selected statements concern current visual attributes, objects or actions.
This is an annotation-based compatibility selection, not a claim that every
sample has passed model validation. The job streams question audio with video;
RTD, future-event reminders and continuous monitoring are outside this workload.

The `c8_accuracy_response_stats_v5` workload uses `--duplex-metric-aggregation response`
and `--metric-percentiles 50,95` to pool responses for TTFT, audio TTFP and RTF.
Missing measurements are excluded, never substituted with zero. All sessions
must finish, publish artifacts and provide measured text/audio latency. The
judge must evaluate all 120 corrections successfully and produce a finite
correction success rate. Judging runs after the measured replay and does not
enter its duration. No calibrated score floor or hardware latency baseline is
checked in for this expanded workload; establish fresh H100 and B200 baselines.
`--dataset-path repo/id@revision` pins a remote Omni-DuplexEval source; local
directory and parquet paths retain their existing behavior.

Inputs retain the standalone runner's real-time pacing, question audio, media
clock and 1 FPS default (`--duplex-eval-fps`). `--duplex-eval-mix` selects the
session audio: `question` (default) streams only the instruction audio, while
`soundtrack` sums it with the clip's own audio track, sample by sample with int16
clipping. The dataset pads each instruction to the clip length. Clip audio is placed
at its presentation time relative to the video start, including a leading silence
when the track starts later, so the overlay keeps the original timestamps. Use
`soundtrack` for samples that depend on what is said
or heard in the clip, such as the word-repetition prompts in
`PR_post_event_reminder` and `RTD_Omni`; a clip without an audio track keeps the
instruction alone. The standalone `generate` command accepts the same choice as `--mix`.
The MiniCPM-o Omni-DuplexEval nightly (`tests/dfx/perf/tests/test_minicpmo_4_5_omni_duplex_eval.json`)
runs with `soundtrack`; the Qwen3-Omni `server_vad` nightly keeps `question`.
Its DFX config uses `duplex_eval_score_floor_hardware` to enforce calibrated
quality floors on H100, B200 and A3 while ROCm burn-in still requires complete
generation, publication and judging but records scores without a quality floor.

Each session decodes its media in a
worker thread after acquiring a concurrency slot, and releases the decoded input
when the request finishes. `--max-concurrency` therefore bounds the number of
decoded clips held in memory; the reference audio is encoded once and shared.
Preparation is excluded from individual session latency, but any preparation
stalls are included in the total benchmark duration and throughput.
`--omni-request-timeout-s` bounds each complete session after preparation (default
900 seconds). Readiness and warmups replay complete
sessions but do not contribute metrics or judge artifacts; the example disables
both to avoid that extra runtime.

The terminal and `--save-result` output report standard serving metrics plus the
shared `duplex_request_metrics`, `duplex_session_metrics` and `duplex_stream_*`
fields. TTFT/Audio TTFP/RTF follow the same per-response definitions as
OmniInteract; stream metrics include concurrent real-time input. TPOT/ITL require
engine token timings and are unavailable when those timings are absent. E2EL
includes the whole session, including input streaming and drain, so it is not a
model-only generation latency.

A video can produce several responses. Normal barge-in cancellation ends one
response without failing the sample; its collected text remains available to the
judge. The runner drains active responses before closing the session. Responses
created during close are recorded in `unfinished_response_ids` in the metadata;
server errors, failed responses, and drain/close timeouts still fail the sample.
Failed measured sessions write a compact control-state trace under
`failed_sessions/<split>/<id>.json`. These files record the committed event,
response IDs and statuses, listen metadata, open responses, and quiet-window
timing, but are never passed to the judge. When a failed session emitted audio,
its partial PCM is preserved as a same-stem `.wav` in that diagnostics
directory. It remains a failed session and is excluded from published samples
and success metrics.

`--duplex-eval-response-root` is a **parent directory** and may already exist.
Each invocation creates an exclusive `run-*` subdirectory, so repeated runs and
concurrency/QPS sweeps do not overwrite or reuse earlier responses. The actual
run path is logged and returned in `omni_duplex_eval.response_root` in the saved
benchmark result. Only successful measured sessions publish `<split>/<id>.json`
and `<id>.meta.json`; a session with response audio also publishes
`<split>/<id>.wav` with the same PCM16 contract as Full-Duplex-Bench. These
files use the upstream judge format: RTD scoring reads its
`sentences`, and PR scoring places its per-output `chunks` (`text`,
`current_time`) in the 10-second reminder window. A response that is a bare
sentence list is scored by sentence start. The standalone `generate` command
refuses to reuse a proactive-reminder response that has no `chunks`; RTD
responses are reused from their sentences. Publication occurs after benchmark timing, alongside
`duplex_metrics.json`; artifact errors are recorded in the saved result's
`omni_duplex_eval` summary without discarding service measurements.

Accuracy scoring is optional. To score immediately after the performance run,
add these flags to the `vllm bench serve` command above:

```bash
  --duplex-eval-evaluate \
  --duplex-eval-judge-base-url http://127.0.0.1:8001/v1 \
  --duplex-eval-judge-model your-judge-model
```

The judge must already be running; the benchmark does not launch it. Proactive
reminder (PR) tasks use a text judge, while real-time description (RTD) tasks
require a vision-capable judge. The default `--duplex-eval-judge-video-mode video_url`
requires the judge to support video inputs and access the same local video paths.
Use `--duplex-eval-judge-video-mode frame-sample` for a remote image-capable judge;
this changes content evaluation to the existing sampled-frame variant, not full-video judging.

Scoring reuses the standalone evaluator and runs **after performance timing**.
The terminal and saved benchmark result (`omni_duplex_eval.accuracy`) report scores
and coverage: total measured sessions, evaluated sessions, skipped failed/unpublished
sessions, and judge errors. Partial coverage is marked `partial`; no evaluated
sessions is `failed`, not a zero-error accuracy result. Scores are conditional on
the evaluated subset, not an accuracy score for all attempted sessions. Warmups
are never scored. Judge failures do not discard completed performance measurements.
Judge replies must finish with `finish_reason="stop"` and contain the required
scores: `temporal_score` (integer 0–3) and `is_relevant` (0 or 1) for temporal
judging, `content_score` (finite number 0–3) for content judging, or `success_score`
(0 or 1) for PR. A missing or null `finish_reason` fails evaluation even when the
score JSON is valid: a parseable score does not establish that generation finished.
Missing or invalid scores also fail evaluation; a valid zero from a completed
reply still counts as an evaluated sample. Raw judge replies are saved beside each score in
`<sample>.judge.jsonl`. Retrying evaluation archives an existing score as
`<sample>.json.<unique-id>.previous`, which summaries exclude, and resets the
reply trace. A failed retry leaves no active score; a new score is published only
after all required judge calls succeed.

The saved `omni_duplex_eval.published_with_unfinished_responses` counts published
samples with non-empty `unfinished_response_ids` in their metadata. A nonzero count
also emits a warning. These samples remain eligible for scoring using their collected
text, so interpret accuracy alongside this count. It only covers observed responses;
zero does not establish that every final input triggered a completed reply.
Per-sample scores and `evaluation_summary.json` are saved under the run's
`evaluation/` directory. `--duplex-eval-eval-workers` controls scoring concurrency
(default 1), and `--duplex-eval-judge-timeout-s` bounds each judge request (default 600).

The independent scoring commands remain available to retry scoring or change
judges without repeating inference. The `--limit 3` example below matches the
serving command above when `--disable-shuffle` is used and all three measured
samples succeed and publish their artifacts. Replace `run-XXXXXXXX` below with
the reported run directory:

```bash
vllm bench omni-duplex-eval --omni evaluate \
  --dataset Hothan/Omni-DuplexEval --split PR_correction --limit 3 \
  --response-root ./duplex-eval-runs/run-XXXXXXXX --score-root ./duplex-eval-scores-1 \
  --judge-base-url http://127.0.0.1:8001/v1 --judge-model your-judge-model
vllm bench omni-duplex-eval --omni summarize --score-root ./duplex-eval-scores-1
```

`evaluate --limit N` selects the first N matching samples in dataset order. It
does not reproduce the shuffle from `bench serve` or filter out failed or
unpublished sessions. To automatically score the actual successfully published
samples, including shuffled or partially successful runs, use
`--duplex-eval-evaluate` during `bench serve`.

The standalone `generate` command remains available. It still skips an existing
sample unless `--overwrite` is set, and it reuses that sample only when the
recorded mix matches (metadata without a mix counts as `question`). A different
mix is rejected instead of returning the other artifact. This integration does
not add nightly jobs. The MiniCPM-o job above selects `soundtrack`.

For shuffled runs, use `evaluate --ids` with the successful selected sample IDs
instead of `--limit`. Failed sessions have no judge input; do not silently drop
them when reporting coverage or accuracy.

This adapter retains the standalone runner's completion policy. Without
`server_vad`, a session finishes once every created response has its
`response.done`, no commit, listen, or response event has arrived for 2 seconds,
and the residual unit flushed by the commit has decided. That decision is a
`response.done` for a response created after `input_audio_buffer.committed`, or a
`response.listen` with `model_listen` after every reply that was still open at
that commit has finished. A reply already open when the clip ends does not
decide the session: completing it normally is what starts the residual unit, and
that unit can still open a response. A cancelled reply does not decide the
session either: barge-in cancels that turn, and the residual response can still
open afterwards. If the full drain timeout expires with every created response
finished, no completion activity during the same 2-second quiet window, and no
later response open, the runner accepts the settled terminal silence after the
in-flight reply completes or is cancelled instead of reporting a drain timeout.
It never takes this fallback during the normal wait. A failed reply does end the
wait. The server does not promote another unit after a failure, and a failed
response created after the commit is itself the residual. The listening outcome is
a session in which the model never spoke; it publishes empty judge input and
scores 0 instead of failing on the drain timeout. The runner withholds the last
PCM sample when the clip ends on a model-unit boundary, so the commit always
flushes a residual unit and that decision covers the end of the clip. A
successful transport/session result is therefore not proof that every final
input produced a response, nor an accuracy score.

### OmniInteract Realtime Benchmark

OmniInteract runs each video as one native-duplex WebSocket sample in the standard serving-benchmark lifecycle:

```bash
vllm bench serve --omni \
  --backend openai-realtime-duplex \
  --dataset-name omniinteract \
  --dataset-path /path/to/OmniInteract \
  --model openbmb/MiniCPM-o-4_5 \
  --base-url http://127.0.0.1:8000 \
  --endpoint /v1/realtime \
  --omniinteract-ref-audio /path/to/reference.wav \
  --omniinteract-output-dir ./omniinteract-artifacts \
  --num-prompts 3 \
  --num-warmups 0
```

`--dataset-path` accepts an extracted directory, `data.tar[.gz]`, or a Hugging Face dataset ID; omitting it uses
`lucky-lance/OmniInteract`. `--num-prompts` is the total across subsets and defaults to 3 for OmniInteract; explicit `0`
selects all and oversize values use all available cases. OmniInteract uses the `/v1/realtime` endpoint. Pass
`--omniinteract-ref-audio` for models that clone a reference voice (MiniCPM-o); models that refuse one (Qwen3-Omni) run
without it. `--omniinteract-instructions` sets the session system prompt; by default none is sent.

For comparable MiniCPM-o scores, explicitly pass the same reference WAV in every run, even though ordinary sessions
can use the model-bundled default when `ref_audio` is omitted. Pass the model's `assets/HT_ref_audio.wav` to benchmark
that default voice. The Qwen3-Omni examples omit reference audio because that model does not accept it.

#### Turn-based duplex models (Qwen3-Omni)

A model-native duplex model decides on its own when to speak, so each clip is streamed and committed once at the end.
A turn-based model only answers committed turns. `--omniinteract-turn-detection server_vad` lets the server's VAD cut the
soundtrack into turns. It sends 32 ms audio appends so each detector frame's endpoint is processed before the next onset;
native duplex keeps its 200 ms appends, and video sampling is unchanged. The client never commits in `server_vad` mode,
appends 1.5 s of trailing silence so a question at the very end still
closes, and waits until no speech or response is open. Frames follow the session capabilities: a model that does not
accept `video_frames` on audio appends but accepts images gets each frame as an `input_image` conversation item, with the
oldest deleted so at most 8 stay in the session (frames too large for the server's 4 MiB image budget are downscaled).
Serve with the duplex deployment, which needs the Silero VAD artifact in the Hugging Face cache (see
[Qwen3-Omni duplex](https://github.com/vllm-project/vllm-omni/blob/main/examples/online_serving/qwen3_omni/README.md)):

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091 \
  --deploy-config vllm_omni/deploy/qwen3_omni_duplex.yaml

vllm bench serve --omni \
  --backend openai-realtime-duplex \
  --endpoint /v1/realtime \
  --base-url http://127.0.0.1:8091 \
  --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --dataset-name omniinteract \
  --omniinteract-turn-detection server_vad \
  --omniinteract-instructions "You are a real-time video assistant. Reply to the user's latest request briefly, in one or two spoken sentences, in the language the user speaks." \
  --omniinteract-output-dir ./omniinteract-qwen3 \
  --num-prompts 3
```

The deployment serves one session at a time unless `duplex_session.max_sessions` is raised, so keep
`--max-concurrency 1`.

Latency is reported per response in the `Duplex Per-Response Latency` block and as flat result keys
(`num_/mean_/median_/p99_` + name), where every response counts once however many a session had. The standard
`Mean TTFT` / `audio TTFP` rows instead average each session first, and E2EL and request throughput follow the video
length because input is paced in real time.

| Result key suffix | Starts at | Ends at |
| --- | --- | --- |
| `duplex_response_ttft_ms` / `duplex_response_ttfp_ms` | server: request accepted by the engine | first text / audio output |
| `duplex_client_ttft_ms` | client: `response.created` received | first non-empty text delta |
| `duplex_client_ttfp_ms` | client: last non-drain `input_audio_buffer.append` send before this `response.created` (after the previous `response.created` or stream start), when recorded | first audio delta |
| `duplex_client_rtf` | same append-send start as `duplex_client_ttfp_ms` | last audio delta, divided by emitted audio duration |
| `duplex_audio_delivery_rtf` | client: first PCM packet received, for responses with at least two packets | last PCM packet received, divided by emitted audio duration |
| `duplex_busy_rtf` | server: union of the turn's stage work spans (RFC #8325) | that union divided by the turn's emitted audio |
| `duplex_stall_ratio` | server: the turn span minus that union | the stall time divided by the turn's emitted audio |

The server timer starts only after the model plugin prepared the prompt and the engine accepted it, so it leaves out
prompt preparation; for Qwen3-Omni that is decoding the retained images, the chat template, and multimodal
preprocessing. `duplex_client_ttft_ms` starts when `response.created` is received, after the server detects the end of
the turn, so Qwen3-Omni's prompt preparation after that event is included. OmniInteract and Omni-DuplexEval record
append sends, so `duplex_client_ttfp_ms` starts at the last append in that turn window rather than at `response.created`.
On a continuous stream with server VAD, the turn closes after `silence_duration_ms` of trailing silence (500 ms by
default), so that last append is typically the chunk in which server VAD closed the turn, and
`duplex_client_ttfp_ms` is about `response_created_to_first_audio_ms` plus a phase in `[0, chunk_ms)`. The phase
scales with the adapter's chunk size: native OmniInteract uses 200 ms, native Omni-DuplexEval uses ~1 s units, and
`server_vad` sends 32 ms detector frames. Proactive or silence-driven turns still use the last append in the window.
Created-origin audio stays on `response_created_to_first_audio_ms` (and
`audio_output.response_created_to_first_audio_ms`) and is not copied into `client_ttfp_ms`. Both client timers exclude
VAD silence detection and any delay before the last recorded append / `response.created` arrives, so they do not
measure the full user-speech-end to first-output latency. Per-response `client_rtf` uses the same append-send start
through the last audio packet, divided by emitted audio duration, when an append send was recorded. The server start
point differs between model plugins, so compare server keys only within one model; client append keys are only
comparable within one adapter / chunk size.
Native vLLM replay excludes client-generated EOF drain padding from the append clock. Silence present in the
recorded input still counts. If no eligible append was recorded in the reply window, the append-based metrics
are absent. First-to-last audio RTF measures packet delivery after the first packet, independently of the append
and response start clocks. Packet sizes affect this value, so read it alongside playback continuity.
`duplex_busy_rtf` and `duplex_stall_ratio` are not substitutes for `duplex_client_rtf`. They come from
`session.stats` (RFC #8325): OmniInteract and Omni-DuplexEval ask once before close; Seed-TTS asks per turn.
The keys appear only when serve has `duplex_session.collect_stats: true` and the turn is final; otherwise the
flatten keys are omitted. Compare them only on a single-host deployment that collected stats.
Qwen3-Omni duplex reports no per-token timing, so TPOT and ITL are unavailable. A turn-based model acknowledges a proactive request right away but does not speak again when the
event later happens, so proactive and 1QnA scenarios score low by construction.

To replay an existing sample set (for example `sampled_cases.jsonl` from a prior run), pass
`--omniinteract-video-list` instead of discovering cases. List order is preserved; `--num-prompts` takes the prefix of
the list (`0` or a value larger than the list length runs every row). Do not combine video-list mode with `--seed`,
`--dataset-path`, `--omniinteract-scenario-tags`, or `--omniinteract-scenario-focus`.

Use `--omniinteract-scenario-tags` to steer small runs toward paper-table scenarios (`realtime`, `proactive`,
`nested`, `interrupted`, `1qna`). By default the sampler covers each requested tag with at least one matching case
(when available under `--omniinteract-subsets`), then fills the remaining `--num-prompts` budget from other cases.
Add `--omniinteract-scenario-focus` to run only cases that match those tags. Example smoke coverage:

```bash
  --num-prompts 5 \
  --omniinteract-scenario-tags realtime proactive nested interrupted 1qna
```

Audio is replayed as 16 kHz PCM16 in 200 ms chunks and video at 1 FPS with real-time pacing. All selected media is decoded
before timing and remains in client memory for the run, so `--max-concurrency` does not limit media preparation memory; use
explicit `--num-prompts 0` only when the client has enough RAM for the full dataset. Media commands are bounded by
`--omniinteract-media-timeout-s`, and concurrency defaults to 1. Standard request-rate, warmup, result-saving, and summary
options apply. Use `--omniinteract-require-response` only for functional E2E cases; LISTEN is a valid benchmark result.

Each completed case writes `output.wav`, `wav_transcript.json`, `events.json`, `result.json`, and a final `.done` marker under
`--omniinteract-output-dir`. The root also contains `batch_summary.json`, `official_eval_manifest.jsonl` (eligible cases only),
and `sampled_cases.jsonl` (every sampled case as absolute `video_path` / official `output_name` / `subset` rows for Lucky-Lance
OmniInteract `batch_inference_minicpmo.py --video_list`); failed cases write
`.failed.json`. Runs sharing one output root are serialized. Completion validates transport, response lifecycle, and artifacts,
not answer accuracy. Transcript timestamps are serialized playback-queue times. Playback ACKs report cumulative progress
incrementally along that serialized clock, like a live listener; the first ack for a response goes out as soon as its audio
arrives, checkpointing the response's history position so a later committed user input updates it in place. A residual
`playback_ack_too_late` rejection is recorded as an artifact warning rather than failing the case. When a barge-in model
sends `output_audio_buffer.cleared`, the client flushes that response's unplayed audio from the serialized clock, as a live
speaker would. Clipped, cancelled, or cleared-before-played outputs are ineligible and omitted from the official manifest
(`audio_clipped`, `cancelled_response`, `cleared_response`), because their transcript holds more than the listener heard;
`audio_clipped_bytes` records output beyond the rounded video horizon.

Accuracy evaluation is opt-in and requires an already-running text judge with an OpenAI-compatible Chat Completions API. The
benchmark does not launch or stop the judge server. Add the following options to the command above:

```bash
vllm serve Qwen/Qwen2.5-7B-Instruct \
  --served-model-name Qwen2.5-7B-Instruct \
  --port 8001
```

Then add to the benchmark command:

```bash
  --omniinteract-evaluate \
  --omniinteract-judge-base-url http://127.0.0.1:8001 \
  --omniinteract-judge-model Qwen2.5-7B-Instruct
```

`--omniinteract-judge-model` must match that judge process's `--served-model-name` (or its `--model`
string if `--served-model-name` is omitted). It is not a checkpoint path to load, and it is not the
Omni DUT `--served-model-name`. Point `--omniinteract-judge-base-url` at the judge, not at the Omni
realtime endpoint.

The early / core / interrupted-partial judge prompts follow the official English
templates in [Lucky-Lance/OmniInteract](https://github.com/Lucky-Lance/OmniInteract)
`eval/evaluation/llm_judge.py` (commit `de304cef35fd9a50a5caadb5090c34cfbf0dd868`).
They correspond to the OmniInteract paper appendix
([arXiv:2605.26485](https://arxiv.org/abs/2605.26485)) Listing A.1 (early-stage),
Listing A.2 (interrupted partial quality), and Listing A.3 (core-stage).
A local OpenAI-compatible judge is not the paper's GPT-4o judge, so reported
IA-QTF1 numbers are protocol-compatible rather than official paper-table scores.

After artifact publication, the evaluator builds `[start, t_a, end)` slots, judges early and core response text, writes
per-case details plus `evaluation/unified_eval_summary.json`, and prints IA-QTF1 columns
(1Q1A realtime / proactive / nested / Global, 1QnA, All Global), interruption diagnostics (NOR / PAQ / CSM), and nested
metrics (NCCS, inner / outer IA-QTF1, missed outer). Slices and sections with no slots in the evaluated sample are
omitted from the terminal report. The header lists how many evaluated cases carry each scenario tag
(`realtime`, `proactive`, `nested`, `interrupted`, `1qna`). Realtime and proactive
exclude nested inner/outer slots; 1Q1A Global recomputes F1 from those three TP/FP/FN aggregates; All Global includes every
scored slot plus unmatched-chunk false positives. Plain `wav_transcript.json` timestamps provide chunk-level approximate
timing. If transcript chunks include `aligned_words`, the evaluator splits boundary-crossing chunks and derives trigger
timing from word alignment.

Per-response TTFT and TTFP start when the server begins executing the native model-turn request that owns the response. RTF
continues to use client receipt of `response.created` through the last audio packet, divided by emitted audio duration.
When the client recorded non-drain `input_audio_buffer.append` sends, `client_ttfp_ms` / `client_rtf` start at the last such send
before this `response.created` (after the previous `response.created` or stream start). `client_ttft_ms` still starts at
`response.created`. Created-origin audio is `response_created_to_first_audio_ms` and is not copied into `client_ttfp_ms`.
Multi-packet responses also report `audio_delivery_ms` and `audio_delivery_rtf` from the client receive timestamps.
`busy_rtf` / `stall_ratio` are the RFC #8325 server-side ratios above, present when `duplex_session.collect_stats` is on.
Global TTFT, TTFP, and RTF cover the complete input-stream window. TPOT/ITL use engine stage-0 timing; ITL is emitted only when every
token interval is present within a continuous generation segment. Model-unit pacing and gaps between generation segments are
excluded from TPOT/ITL. Raw request metrics retain `response_created_to_first_text_ms` and
`response_created_to_first_audio_ms` as client-envelope diagnostics.

The checked-in local performance configuration measures four deterministic cases from `1q1a`, `1q1a_math`, and
`1qna` (12 videos total), with no benchmark warmups and a maximum concurrency of two. Each subset also sends one readiness request before its
measured cases. The runner starts MiniCPM-o 4.5 on the first visible GPU and a text judge
(`Qwen/Qwen2.5-7B-Instruct`) on the second (`CUDA_VISIBLE_DEVICES=1` relative to the process). After artifacts land it
scores All Global IA-QTF1 through that local judge. This is protocol-compatible with the paper metric, not a GPT-4o
paper-table score. Run it from the repository root with two visible GPUs:

```bash
export HF_HOME=/path/to/persistent/huggingface-cache
export BENCHMARK_DIR=tests/dfx/perf/results
bash tools/nightly/run_nightly_jobs.sh \
  --test-type local \
  --model-type omni \
  --label-substr minicpmo_4_5_omniinteract
```

The first run downloads the pinned OmniInteract archive and the judge weights into `HF_HOME`; later runs reuse that cache.

It requires every case to commit its input, complete any emitted response lifecycles, and publish the expected WAV,
transcript, event, and result artifacts without errors. A valid LISTEN-only case may have no response audio or transcript
chunks. Official-manifest eligibility is reported separately because clipped or cancelled output is a benchmark-quality
signal, not a transport failure. Accuracy must finish with `status=ok` on every subset. After all three subsets finish,
All Global IA-QTF1 is recomputed from pooled `Global_TP` / `Global_FP` / `Global_FN` and must be at or above
`omniinteract_aggregate_min_ia_qtf1` (checked in as `0.2`).

`test_qwen3_omni_duplex_omniinteract.json` runs Qwen3-Omni with server VAD
using the existing `vllm_omni/deploy/qwen3_omni_duplex.yaml` via
`server_params.extra_cli_args`. Inline `server_params.update` values select
`model_runner: v2`, `async_chunk: true`, Thinker prefix caching,
`duplex_session.max_sessions: 8`, and `duplex_session.collect_stats: true`.
The harness applies these settings to a temporary deploy copy, preserving base
inheritance and removing the copy when pytest exits. No test-specific deploy
file is checked in and serving defaults remain unchanged.
Talker and Code2Wav retain prefix caching disabled.
Both Qwen3-Omni duplex jobs use three GPUs: two for the model stages and one for
the `Qwen/Qwen2.5-7B-Instruct` text judge, mapped to allocated device index 2.

The pinned OmniInteract revision is
`e195f75fe2666fcc5fe74f537ae49ca143a79969`. With shuffling disabled, the job
replays all 60 `1q1a_math/0001` through `0060` clips once at concurrency 8.
Each clip contains two spoken questions about the current screen, giving
120 annotated question slots. Full `1q1a` clips mix in proactive tasks, and
`1qna` requires continuous monitoring, so neither subset belongs to this
VAD-triggered workload. The Omni-DuplexEval job likewise uses 120 distinct
correction samples once. Neither job enables `duplex_sample_pool_size`:
repetition is unnecessary and that option is restricted to performance runs
without answer evaluation.

Clips remain unmodified: each math clip lasts about five minutes, with two
questions roughly two and a half minutes apart. This measures intermittent
generation under concurrent realtime input. Both jobs skip the extra endpoint
readiness replay (`ready_check_timeout_sec: 0`) and use `num_warmups: 8`:
one concurrent wave of eight full sessions replays identical first-sample inputs
before measurement. The explicit count pins warmup to C8 even if runner defaults
change; it does not represent the diversity or cache-hit rate of measured inputs.
Warmup outputs enter neither performance statistics nor judging.
Engine startup separately warms kernels and captures configured CUDA Graph
batch sizes; full-session warmup does not establish that every shape is warm.
The runner also supports a warmup list with one non-negative integer per sweep
point; a scalar applies to every point.

At C8, 60 math sessions take approximately eight five-minute waves, or 40 minutes
of formal replay, plus about five minutes of warmup. Startup, response drain,
artifact publication and judge evaluation add to that estimate. Both jobs retain
the 180-minute timeout; validation on the target H100/B200 CI hardware remains outstanding.
OOM, request failures, incomplete artifacts and judge failures fail the job.
For sizing context, the 2026-11-05 local H200 run (reported by the driver as
L20X), with session statistics disabled, took 11.5 minutes for the 120-session Omni-DuplexEval measured replay and
22.7 minutes for the complete pytest job, including startup, warmup and judging.
These are local observations, not an H100/B200 timeout guarantee.

The generic summary also displays E2E latency and generated audio duration.
E2E here spans a complete replayed session, including realtime input; it is not
per-response generation latency. Client TTFT, append TTFP and append RTF appear
in the separate duplex per-response summary. Server `busy_rtf` and `stall_ratio`
are collected with `duplex_session.collect_stats: true`: the client fetches
`session.stats` before closing each session and maps complete turn statistics to
response rows. Busy RTF is the union of recorded stage-work time divided by
emitted audio duration. Stall ratio is engine-resident time outside that work
union divided by emitted audio duration; it is not a playback-underrun ratio.
These client/server response metrics display mean, median and P99. The harness
requires nonempty, finite measurements; missing stats do not pass as zeros.
The stats-enabled workload is named `c8_accuracy_response_stats_v5`; it needs a
new measured baseline rather than reusing the earlier stats-disabled results.

OmniInteract judging uses the same formal outputs as the performance report and
records All Global IA-QTF1 plus evaluated/skipped counts. The official eligibility
rules remain: cancelled, cleared or clipped responses are excluded from accuracy.
All 60 sessions must be accounted for as evaluated or skipped, at least one must
be evaluated, and every attempted evaluation must succeed. This is a selected
math-subset score, not the full OmniInteract score. No new quality floor is
inferred from the earlier four-case run. Both jobs save detailed response metrics
and evaluate after the performance measurement window.

The primary percentile rows are P50/P95 TTFT, audio TTFP and RTF over individual
responses (`--duplex-metric-aggregation response`). The default `session` mode
for other benchmarks still aggregates session means. Goodput remains session
based; E2EL and audio duration retain their session meaning. Raw
`duplex_request_metrics` and `duplex_session_metrics` remain available for
investigation, and saved results record `duplex_metric_aggregation`.
The legacy `ttfts` array stays session-aligned with `input_lens`, `output_lens`,
`generated_texts` and `errors`; it is not the observation array used for the
response-mode percentiles. Use `duplex_request_metrics` to reconstruct those
distributions, taking responses from successful sessions as the summary does.
TTFT/TTFP still prefer server timings when available, otherwise client receipt
relative to response creation; the aggregation option does not change clocks.
The `max_concurrent_requests` statistic counts sessions touching each whole-second
bucket. At a wave boundary it can exceed the instantaneous concurrency because
ending and starting sessions in the same second share a bucket.

The configuration is named `c8_accuracy_response_stats_v5` to distinguish its sample
selection and judging from older workloads. Use matching hardware and workload
versions for comparisons; previous C1/C8/C16 16-source-pool results are not baselines
for these expanded jobs. The earlier `c8_accuracy_response_v3` runs used V1
with Thinker prefix caching disabled; record the runner and cache settings when
comparing results.

### Seed-TTS reference speech as real audio input

By default the Seed-TTS dataset sends its reference clip as voice-cloning metadata: `ref_audio` / `ref_text` ride the
request body. Voice cloning requires a model and endpoint that support those fields; sending them to Qwen3-Omni chat
does not enable voice cloning. The default chat system prompt asks the model to read the target text verbatim,
including questions and instructions, without answering or following them. Override it with `--seed-tts-system-prompt`.
Use `--seed-tts-wer-save-items` to retain each target, ASR transcript, and WER in the result JSON when investigating
content errors. WER compares the synthesized speech with the dataset target, not with the model's generated reply.

`--seed-tts-reference-as-input` changes the request shape instead of the request contents. The reference clip becomes an
ordinary **user audio turn**, `ref_audio` / `ref_text` are dropped entirely, and the system prompt asks the model to read
the accompanying text rather than transcribe or answer the audio. This is what makes the workload exercise a real duplex
conversation turn rather than a TTS call. It requires `--backend openai-realtime-chat`.

For Qwen3-Omni, use a server running the
[`qwen3_omni_duplex.yaml` deployment](gh-file:vllm_omni/deploy/qwen3_omni_duplex.yaml) with async chunking enabled.
Each dataset entry uses an independent WebSocket session at `/v1/realtime?duplex=1` with one audio turn and one response.

```bash
vllm bench serve --omni \
  --backend openai-realtime-chat \
  --endpoint /v1/realtime \
  --dataset-name seed-tts \
  --dataset-path zhaochenyang20/seed-tts-eval \
  --seed-tts-reference-as-input \
  --seed-tts-locale en \
  --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --base-url http://127.0.0.1:8000 \
  --num-prompts 4 --max-concurrency 1 --output-len 256 \
  --percentile-metrics ttft,e2el,audio_ttfp,audio_rtf,audio_duration \
  --extra-body '{"realtime_trigger": "vad"}'
```

Each clip is normalized once to mono 24 kHz PCM16 and a one-second silent tail is appended. Both cases send the same
speech samples in chunks of at most 200 ms. A chunk is sent at the end of its simulated capture interval, using absolute
deadlines to avoid accumulated pacing drift. A partial chunk is split at the speech/silence boundary so the speech-end
timestamp stays exact even when the clip length is not a multiple of 200 ms. `realtime_trigger` selects how the turn ends:

- `explicit` — the client streams the speech at real-time speed and then sends `input_audio_buffer.commit` plus
  `response.create`. The silent tail is **not** sent: an explicit client ends the turn when the speaker stops, so
  streaming silence first would charge it for latency no real caller pays.
- `vad` — the client streams the speech *and* the tail, and server VAD ends the turn on its own, without a client commit
  or `response.create`. Its 800 ms silence threshold must stay shorter than the one-second tail or the turn never ends.

#### Read the reported metrics

TTFT, audio TTFP, E2EL, and audio RTF share one client-side origin: the end of reference-speech capture, immediately before
the last speech chunk is sent. They exclude session setup and the capture/upload intervals preceding that boundary.
Timing from session start would fold the client's real-time input upload into the reported wait.

- **TTFT / audio TTFP:** origin to the first non-empty text delta / first audio packet received. They include transport
  and response processing after the speech-end boundary and, for VAD, endpoint detection during the silent tail.
- **E2EL:** origin to `response.done` reception.
- **Audio RTF:** origin to the last audio packet divided by generated audio duration. It includes post-speech waiting
  and endpoint detection; it is not model-only compute RTF.
- **Audio duration:** generated audio length, received as PCM16.

The per-request rows in `duplex_request_metrics` retain `measurement_origin`, utterance identity, trigger, and these
diagnostic fields:

- `input_audio_ms`: prepared clip duration, including the silent tail.
- `input_content_ms`: reference-speech duration, excluding the tail.
- `input_uploaded_ms`: audio duration actually sent; only VAD includes the tail.
- `input_upload_ms` / `session_setup_ms`: client wall-clock upload / setup time.
- `session_start_to_first_audio_ms` / `session_start_to_response_done_ms`: timings from before text submission and audio
  upload, retained for diagnosis.
- `explicit_commit_to_first_audio_ms` (explicit only): sending the explicit trigger to receiving the first audio packet.
- `vad_stop_received_ms` (VAD only): speech-end origin to the client's receipt of `speech_stopped`.
- `vad_stop_to_first_audio_ms` (VAD only): that event's receipt to the first audio packet. Both VAD fields use client
  event timestamps, not server GPU timestamps.

The MiniCPM-o Seed-TTS Realtime backend prefers server-provided request timings from a different origin. Its
TTFT/TTFP/RTF values are not directly comparable with this Qwen3-Omni workload. This Qwen3 path provides no Stage-0 engine
token timing, so TPOT/ITL are unavailable. The backend explicitly disables derived TPOT even if a tokenizer counts
transcript tokens; `num_tpot_samples` remains zero and a configured TPOT baseline rejects the missing measurement.

#### Scope and limits

The test requires every request to complete with exactly one response containing text and audio. VAD cases must emit
speech-start and speech-stop events; a response before the reference speech ends is rejected. Although the server-VAD
contract requires interruption flags, this workload sends no overlapping speech. It does not measure interruptions,
multi-turn context, or concurrency scaling.

The job currently collects latency measurements and checks request completion; no performance regression baseline is set.
Even with 32 requests, p99 is a diagnostic rather than a stable regression threshold. After collecting repeated successful
H100 nightly runs with this configuration, a follow-up can set a separate baseline for each trigger. B200 requires its own
measurements. Results from before the capture-pacing fix could understate VAD latency by up to one 200 ms chunk and must
not be used as the corrected workload's performance reference.

### Video-MME Benchmark

Video-MME (`--dataset-name videomme`) scores multiple-choice video QA. Default packing is
OmniEvalKit MiniCPM `minicpm-frames` (up to 96 sampled frames as `image_url`). Pass a local
mirror with `--dataset-path` / `--videomme-parquet` + `--videomme-video-dir`, or a Hugging
Face dataset id (`lmms-eval/Video-MME` by default; any `org/name` is accepted when
`--dataset-name videomme` is explicit). Relative `--videomme-video-dir` values are resolved
to absolute `file://` URLs. For those URLs, start the server with
`--allowed-local-media-path` covering the video root; otherwise use `--videomme-inline-local-video`.

For MiniCPM-o 4.5, the default deployment allows 64 images per request. To run the
96-frame recipe, start the server with a stage 0 override (replace `/path/to/Video-MME`
with the local video root shared by the benchmark client and server):

```bash
vllm serve openbmb/MiniCPM-o-4_5 --omni \
  --allowed-local-media-path /path/to/Video-MME \
  --stage-overrides '{"0":{"limit_mm_per_prompt":{"image":96,"audio":64,"video":1}}}'
```

The override applies to this server invocation only. Alternatively, use
`--videomme-max-frames 64` in the benchmark to stay within the default image limit;
this evaluates a different frame-sampling setting from the 96-frame recipe.

Run the benchmark against that server:

```bash
vllm bench serve --omni \
  --backend openai-chat-omni \
  --dataset-name videomme \
  --dataset-path /path/to/Video-MME \
  --videomme-pack-mode minicpm-frames \
  --videomme-max-frames 96 \
  --model openbmb/MiniCPM-o-4_5 \
  --endpoint /v1/chat/completions \
  --num-prompts 8 \
  --max-concurrency 1 \
  --save-result
```

Accuracy keys (`videomme_accuracy`, per-duration / domain / task breakdowns) are written into
the saved JSON. `videomme_accuracy` excludes HTTP failures; `videomme_accuracy_incl_http_fail`
counts them as wrong. `videomme_submitted` / `videomme_unique_question_ids` show when
oversampling made the request count differ from unique-question coverage.
`videomme_skipped_rows` counts rows skipped during sampling because of missing or unreadable
media or invalid question fields. The opt-in accuracy runner rejects skipped rows, HTTP
failures, duplicate question IDs, and missing gold answers. This checks the sampled subset;
it does not establish that a supplied local mirror contains the entire official dataset.
Use `--videomme-save-eval-items` (or `VIDEOMME_SAVE_EVAL_ITEMS=1`) for per-request
`videomme_eval_items` rows.

### Multi-Modal Benchmark

<details class="admonition abstract" markdown="1">
<summary>Show more</summary>

Benchmark the performance of multi-modal requests in vLLM-Omni.

Generate synthetic image、video、audio inputs alongside random text prompts to stress-test vision models without external datasets.

Notes:

- Works only with online benchmark via:
    - the OpenAI chat backend (`--backend openai-chat-omni`) and endpoint `/v1/chat/completions`.
    - the OpenAI edit image backend (`--backend openai-image-edits-omni`) and endpoint `/v1/images/edits`.

Start the server (example):

```bash
vllm serve Qwen/Qwen2.5-Omni-7B --omni
```

It is recommended to use the flag `--ignore-eos` to simulate real responses. You can set the size of the output via the arg `random-output-len`.

Then run the benchmarking script:

```bash
vllm bench serve \
    --omni \
  --dataset-name random-mm \
  --port 40849 \
  --model /home/models/Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --endpoint /v1/chat/completions \
  --backend openai-chat-omni \
  --request-rate 1 \
  --num-prompts 1 \
  --random-input-len 10 \
  --random-range-ratio 0.0 \
  --random-mm-base-items-per-request 2 \
  --random-mm-num-mm-items-range-ratio 0 \
  --random-mm-limit-mm-per-prompt '{"image":1,"video":1, "audio": 1}' \
  --random-mm-bucket-config '{"(32, 32, 1)": 0.5, "(0, 1, 1)": 0.1, "(32, 32, 2)":0.4}' \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl \
  --random-output-len 2 \
  --extra-body '{"modalities": ["text"]}'
```

If successful, you will see the following output:

```text
============ Serving Benchmark Result ============
Successful requests:                     1
Failed requests:                         0
Request rate configured (RPS):           1.00
Benchmark duration (s):                  1.21
Request throughput (req/s):              0.83
Peak concurrent requests:                1.00
================== Text Result ===================
Total input tokens:                      10
Total generated tokens:                  3
Output token throughput (tok/s):         2.49
Peak output token throughput (tok/s):    3.00
Peak concurrent requests:                1.00
Total Token throughput (tok/s):          10.77
---------------Time to First Token----------------
Mean TTFT (ms):                          179.74
Median TTFT (ms):                        179.74
P99 TTFT (ms):                           179.74
-----Time per Output Token (excl. 1st token)------
Mean TPOT (ms):                          12.76
Median TPOT (ms):                        12.76
P99 TPOT (ms):                           12.76
---------------Inter-token Latency----------------
Mean ITL (ms):                           12.76
Median ITL (ms):                         12.76
P99 ITL (ms):                            25.24
================== Audio Result ==================
Total audio duration generated(s):       0.00
Total audio frames generated:            0
Audio throughput(audio duration/s):      0.00
==================================================
```

Behavioral notes:

- If the requested base item count cannot be satisfied under the provided per-prompt limits, the tool raises an error rather than silently clamping.

How sampling works:

- Determine per-request item count k by sampling uniformly from the integer range defined by `--random-mm-base-items-per-request` and `--random-mm-num-mm-items-range-ratio`, then clamp k to at most the sum of per-modality limits.
- For each of the k items, sample a bucket (H, W, T) according to the normalized probabilities in `--random-mm-bucket-config`, while tracking how many items of each modality have been added.
- If a modality (e.g., image) reaches its limit from `--random-mm-limit-mm-per-prompt`, all buckets of that modality are excluded and the remaining bucket probabilities are renormalized before continuing.
This should be seen as an edge case, and if this behavior can be avoided by setting `--random-mm-limit-mm-per-prompt` to a large number. Note that this might result in errors due to engine config `--limit-mm-per-prompt`.
- The resulting request contains synthetic image data in `multi_modal_data` (OpenAI Chat format). When `random-mm` is used with the OpenAI Chat backend, prompts remain text and MM content is attached via `multi_modal_data`.

</details>

### Image / video generation

For `/v1/images/generations`, `/v1/images/edits`, and `/v1/videos`, set `--endpoint` to that path and omit `--backend`. The endpoint path is registered as the bench request adapter, so a separate named backend is not required.

Example (`/v1/images/generations`):

```bash
vllm bench serve --omni \
  --endpoint /v1/images/generations \
  --dataset-name random \
  --model ~/models/Qwen/Qwen-Image \
  --tokenizer ~/models/Qwen/Qwen-Image/tokenizer \
  --max-concurrency 1 \
  --num-warmups 2 \
  --num-prompts 10 \
  --random-input-len 64 \
  --random-output-len 1 \
  --ignore-eos \
  --percentile-metrics e2el \
  --extra-body '{
    "num_inference_steps": 20,
    "seed": 42,
    "true_cfg_scale": 4.0
  }'
```

If successful, following output is like:

```text
============ Serving Benchmark Result ============
Successful requests:                     3  
Failed requests:                         0  
Maximum request concurrency:             1  
Benchmark duration (s):                  8.42  
Request throughput (req/s):              0.36  
Peak concurrent requests:                2.00  
-------------------Peak Memory--------------------
Mean PEAK_MEMORY_MB (MB):                58832.00  
Median PEAK_MEMORY_MB (MB):              58832.00  
P99 PEAK_MEMORY_MB (MB):                 58832.00  
----------------End-to-end Latency----------------
Mean E2EL (ms):                          2798.16  
Median E2EL (ms):                        2799.83  
P99 E2EL (ms):                           2800.03  
================== Image Result ==================
Total images generated:                  3  
Image throughput (img/s):                0.36  
Average pixels per image:                1048576.00
Mean denoise step latency (ms):          136.59  
---------------- Image Generation ----------------
Mean IMAGE_GENERATION (ms):              2731.84  
Median IMAGE_GENERATION (ms):            2732.02  
P99 IMAGE_GENERATION (ms):               2734.65  
==================================================
```

Use the same pattern with `--endpoint /v1/images/edits` or `--endpoint /v1/videos` (and model-specific `--extra-body` as needed). Pure image/video runs omit the Text Result section when there is no generated text.

`/v1/images/edits` defaults to **non-streaming JSON** (`stream=false`) so single-stage edit models are not rejected by the server. For multi-stage pipelines that need SSE (AR TTFT / image chunks), pass `"stream": true` in `--extra-body`.

`/v1/videos` is an async job API: the client creates a job, then polls until `completed`/`failed`. Measured **e2el** therefore includes client poll sleep and any overshoot after the job actually finishes. Tune polling via `--extra-body`:

- `poll_interval_s` (default `2.0`): sleep between status polls
- `poll_timeout_s` (default `21600`, i.e. 6 hours): give up waiting for the job

**VIDEO_RTF** prefers server-reported generation time when available:

- `video_rtf = video_generation_time_ms / 1000 / video_duration`, where `video_generation_time_ms` comes from response `stage_durations` (or `inference_time_s` as fallback)
- If generation time is missing, falls back to `e2el / video_duration` (this fallback *does* include poll overhead)

### Multi-Stage Benchmark

<details class="admonition abstract" markdown="1">
<summary>Show more</summary>

Start the server (change the port and model):

```bash
vllm serve --omni --port 29999 --model ~/Qwen3-Omni-30B-A3B-Instruct
```

Then run the benchmarking script (remember to add the flag `--print-stage`):

```bash
vllm bench serve --omni \
  --dataset-name random \
  --port 29999 \
  --max-concurrency 1 \
  --num-warmups 2 \
  --model ~/Qwen3-Omni-30B-A3B-Instruct \
  --endpoint /v1/chat/completions \
  --backend openai-chat-omni \
  --num-prompts 3 \
  --random-input-len 2500 \
  --ignore-eos \
  --percentile-metrics ttft,tpot,itl,e2el,audio_ttfp,audio_rtf,ttfc,tpoc,icl \
  --random-output-len 900 \
  --extra-body '{"modalities": ["text","audio"]}' \
  --print-stage
```

Besides the "Serving Benchmark Result", there will be "Stage Benchmark Result" below:

```text
============= Stage Benchmark Result =============
=============== Stage 0 (thinker) ================
-------------------Stage Timing-------------------
Mean stage_gen_time (ms):                18243.16
Median stage_gen_time (ms):              18220.83
P99 stage_gen_time (ms):                 18296.75
================== Text Result ===================
Stage generated tokens:                  2700
-----------Serving Time to First Token------------
Mean Serving TTFT (ms):                  816.31
Median Serving TTFT (ms):                818.94
P99 Serving TTFT (ms):                   829.76
-----Time per Output Token (excl. 1st token)------
Mean TPOP (ms):                          19.41
Median TPOP (ms):                        19.40
P99 TPOP (ms):                           19.47
---------------Inter-token Latency----------------
Mean ITL (ms):                           19.41
Median ITL (ms):                         19.12
P99 ITL (ms):                            23.58
================ Stage 1 (talker) ================
-------------------Stage Timing-------------------
Mean stage_gen_time (ms):                18849.64
Median stage_gen_time (ms):              13641.15
P99 stage_gen_time (ms):                 33655.58
============= Internal Stream Result =============
-----------Serving Time to First Chunk------------
Mean Serving TTFC (ms):                  1029.14
Median Serving TTFC (ms):                1027.98
P99 Serving TTFC (ms):                   1032.59
-----Time per Output Chunk (excl. 1st chunk)------
Mean TPOP (ms):                          17.53
Median TPOP (ms):                        18.70
P99 TPOP (ms):                           18.88
---------------Inter-chunk Latency----------------
Mean ICL (ms):                           16.27
Median ICL (ms):                         18.19
P99 ICL (ms):                            25.86
=============== Stage 2 (code2wav) ===============
-------------------Stage Timing-------------------
Mean stage_gen_time (ms):                18860.74
Median stage_gen_time (ms):              13655.84
P99 stage_gen_time (ms):                 33659.79
================== Audio Result ==================
Stage audio duration generated(s):       260.11
Stage audio frames generated:            6242730
-----------Serving Time to First Packet-----------
Mean Serving AUDIO_TTFP (ms):            1366.16
Median Serving AUDIO_TTFP (ms):          1367.20
P99 Serving AUDIO_TTFP (ms):             1368.26
-----------------Real Time Factor-----------------
Mean AUDIO_RTF:                          0.24
Median AUDIO_RTF:                        0.26
P99 AUDIO_RTF:                           0.27
```

Explanation:

- stage_gen_time: Time from submitting a request to a specific stage to that stage finishing generation.

- Serving TTFC (Time to First Chunk): Time from the HTTP request being accepted by the serving frontend to
  the stage producing its first non-empty output chunk. Keep the name TTFT in text stage, TTFP in audio stage
  for easier mapping.

- TPOP (Time per Output Chunk): Average time from the first output chunk to stage completion, divided by the
  number of remaining output chunks. The TPOP abbreviation follows Qwen3.5-Omni Technical Report.

- ICL (Inter-Chunk Latency): Time between two consecutive output chunks produced by the same stage. Keep the
  name ITL in text stage for easier mapping.

</details>
