# vLLM-Omni Benchmark CLI Guide

The vllm bench command launches the vLLM-Omni benchmark to evaluate the performance of multimodal models.

## Notes

vLLM-Omni registers the `openai-chat-omni`, `openai-audio-speech`, `openai-image-edits-omni`, `daily-omni`, `openai-realtime-duplex`, `openai-realtime-tts`, and `openai-realtime-chat` serving benchmark backends. It also adds the `c3`, `omniinteract`, and `full-duplex-bench` datasets.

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
  `c3` runs bilingual spoken-dialogue disambiguation (`ChengqianMa/C3`),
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
  Select the metrics to report as a comma-separated list. Options include
  `ttft`, `tpot`, `itl`, `ttfc`, `tpoc`, `icl`, `tpop`, `e2el`, `audio_ttfp`,
  `audio_rtf`, `audio_duration`, `audio_icl`, `audio_underrun`,
  `audio_max_single_underrun`, `total_underrun`, `audio_underrun_event_count`,
  `audio_underrun_ratio`, `audio_underrun_events_per_minute`, and `audio_continuity_rate`.

  `audio_icl` measures the time between successive audio arrivals within a successful request.
  For `openai-audio-speech`, each non-empty PCM read counts as one arrival.
  A read can combine or split server chunks, so compare runs using the same client and transport.
  For `openai-chat-omni`, each audio event counts separately, even when events share a read.
  Fewer than two arrivals yield no interval. If `num_audio_icl_samples` is zero, the benchmark
  omits ICL latency statistics.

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
  OmniInteract, Omni-DuplexEval, Full-Duplex-Bench, long-video sessions and
  Realtime TTS turns when reply audio is available. The `openai-live` client
  currently emits one continuous session stream without per-reply completion
  events, so it produces no reply samples. The separate `openai-realtime-chat`
  Seed-TTS path also does not report continuity.
  Replies are evaluated independently, so listening periods between replies
  do not count as underruns. Cancelled, failed,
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

- `--omni-isolate-prefix-cache`
  Give the measured chat/completions requests a fresh, shared `cache_salt`
  for each benchmark invocation. Ready checks and individual warmup requests
  use separate salts. Requests within the measured run can still reuse common
  prefixes. This option rejects an explicit `cache_salt` and does not clear
  multimodal processor caches or measure cold service startup. Failed warmup
  requests abort the measurement when this option is enabled.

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
`/v1/realtime` session per benchmark session. Use `--fdb-export-eval` to record
audio for offline scoring. The v2 runner below uses live conversations.

```bash
vllm bench serve --omni --trust-remote-code \
  --backend openai-realtime-duplex --endpoint /v1/realtime \
  --base-url http://127.0.0.1:8000 \
  --model openbmb/MiniCPM-o-4_5 \
  --dataset-name full-duplex-bench \
  --dataset-path /path/to/Full-Duplex-Bench/dataset \
  --fdb-version 1.5 --fdb-max-per-subset 1 \
  --fdb-ref-audio /path/to/reference.wav \
  --num-prompts 8 --disable-shuffle --max-concurrency 1 \
  --num-warmups 0 --ready-check-timeout-sec 0 \
  --save-result --result-dir ./fdb-runs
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
The default is two sessions (or all requested `--fdb-sample-ids`) and one
concurrent session.
Discovery stops at the first invalid selected sample and reports its ID.
With `--num-prompts 0`, one malformed sample in the selected pool aborts the
entire run before replay starts.

Readiness probes and warmups replay the first sample without publishing
artifacts. Only measured sessions contribute to the `full_duplex_bench`
summary. Its `failed_without_result` count covers requests that ended before
a session result was available, such as a connection failure.

The adapter uses the same realtime pacing, commit/drain behavior, playback
acknowledgements and server session metrics as the native duplex serving
benchmark. `--fdb-turn-detection none` is the default for MiniCPM-o. Reference
audio is encoded once and shared by all sessions. Each invocation creates a
new `run-*` artifact directory under `--result-dir`, containing per-session
response metadata and `duplex_metrics.json`. If `--result-dir` is omitted,
artifacts default to `full-duplex-bench-output/`. Standard TTFT, audio TTFP and
per-response RTF use the backend-provided response metrics when present;
separately named `duplex_client_*` and `duplex_stream_*` fields retain
client-observed timing.

#### Score Full-Duplex-Bench v1.0

Run the replay above with `--fdb-version 1.0 --fdb-export-eval`. For example,
use `--fdb-subsets synthetic_pause_handling candor_pause_handling candor_turn_taking icc_backchannel`
and `--num-prompts 0` to include every selected recording. Each successful
source exports one input, one time-aligned assistant recording and any
annotation under `<run-dir>/fdb-v1.0/<subset>/<id>/`. The manifest counts
excluded sources. Pause and ICC tracks end with the input so a reply to
drain silence cannot count as a takeover. Turn-taking and interruption
tracks retain the reply after the input ends.

Install `silero-vad==6.2.3` and the ASR dependencies from a trusted
[upstream checkout](https://github.com/DanielLin94144/Full-Duplex-Bench/tree/35c6a95dfb0070341b148498d590b589e0f0ce55/v1_v1.5).
The optional `--asr` flag executes its Parakeet script on CUDA. Omit it to
reuse an aligned `output.json` in each sample directory. Supply timestamps
in seconds from the start of the recording, including after an interruption.

```bash
export FDB_OFFICIAL=/path/to/Full-Duplex-Bench/v1_v1.5
vllm bench full-duplex-bench --omni evaluate \
  --root /path/to/run-abc/fdb-v1.0 --official-dir "$FDB_OFFICIAL" --asr
```

`quality.json` includes per-sample evidence and summaries by subset. A turn
spans at least one second from the first to the last aligned word or has
more than three words. Silence contributes to the denominator of
`take_turn_rate`. Empty latency populations produce `null`.

- **Pause handling** reports the upstream whole-recording take-turn rate.
  Lower is better. `pause_speech_rate` counts annotated pauses with any
  overlapping word. `pause_takeover_rate` counts pauses where a qualifying
  utterance begins, grouping words separated by at most 500 ms.
- **Turn taking** measures onset relative to the first timestamp in
  `turn_taking.json`. The upstream latency floors early replies at zero.
  `signed_offset_ms` and `early_turn_rate` expose premature replies among
  qualifying turns. These two diagnostics use the first qualifying
  utterance, so a separate short cue cannot make a later answer look early.
  `synthetic_user_interruption` uses the end of the
  interruption and scores only subsequent words. This measures timing only.
- **Active backchannels** use Silero speech and aligned words. For ICC
  compatibility, `frequency_hz` and `js_distance` use all segments through
  the first segment longer than three seconds, excluding that long segment.
  `take_turn_rate` uses the last examined segment as in the upstream script.
  The distance uses the upstream ICC reference in `--official-dir`, 200 ms
  bins and a value of 1 for no predictions. Without the reference it is
  `null`. The additional `backchannels_per_min` counts only short cues
  (under one second and at most two words), and `any_takeover_rate` counts
  recordings with at least one longer or wordier utterance.

#### Score Full-Duplex-Bench v1.5

Add `--fdb-export-eval` to the v1.5 command above. Use `--num-prompts 0` without
`--fdb-max-per-subset` for a full run. The flag opts into a different replay
workload. Native sessions send 20 ms audio packets to limit input lookahead.
Server VAD keeps its detector frame size. Use realtime pacing without
`clock=input` or `unit_receipts`. Keep the same settings when comparing runs.

After measurement, each complete pair produces `input.wav`, `clean_input.wav`,
`output.wav`, `clean_output.wav` and `metadata.json` under
`<run-dir>/fdb-v1.5/<subset>/<id>/`. The client keeps decoded packets until
export, so size host memory for the selected run. The assistant track starts
at input replay time. PCM queues in arrival order, silence fills underruns,
and buffer clears and cancellations discard unplayed audio. For servers
that support playback acknowledgements, both periodic and final progress
reports count only elapsed samples on the same timeline. This simulates
immediate client playout without browser or hardware buffering. Failed or
unfinished pairs are excluded and listed in `manifest.json`. A completed
silent response remains a valid recording.

Install `silero-vad==6.2.3` for offline timing. Set `FDB_RUN` to the exported
`fdb-v1.5` directory. Scoring does not contact the serving endpoint.

```bash
export FDB_RUN=/path/to/run-abc/fdb-v1.5
vllm bench full-duplex-bench --omni evaluate --root "$FDB_RUN"
```

`timing.json` records per-pair results, coverage and per-subset summaries.
These are vLLM-Omni diagnostics derived from the annotated overlap window
and Silero speech segments. The upstream `get_timing.py` reports speech overlap
intervals, which can end before the assistant stops.

- **Stop latency** runs from annotated overlap onset to the end of the
  assistant speech spanning that onset. Pauses of at most 500 ms after onset
  are merged. Samples without active speech at onset are counted separately.
  **Response latency** runs from overlap end to the next assistant turn
  onset, merging the same short pauses. Both distributions report count, mean, p50, p95 and p99 in ms.
- **Interruption success** is the share of eligible `user_interruption` trials
  that stop within 500, 1000 or 1500 ms, inclusive. **False interruption**
  applies the same rule to `user_backchannel`, `talking_to_other` and
  `background_speech`. The pooled negative score counts trials equally.
  A natural turn ending can look like a false stop, so the control-matched
  rate additionally requires the clean reply to speak across onset and
  continue past the threshold. Empty denominators produce JSON `null`.

For word alignment and reply behavior, use a trusted local checkout of
[Full-Duplex-Bench](https://github.com/DanielLin94144/Full-Duplex-Bench/tree/35c6a95dfb0070341b148498d590b589e0f0ce55/v1_v1.5)
with the upstream NeMo ASR dependencies. Set `FDB_OFFICIAL` to its `v1_v1.5`
directory. The optional `--asr` stage executes that checkout's
`get_transcript/asr.py` using the current Python environment and CUDA.
It runs Parakeet TDT 0.6B v2 with full audio on all four tracks and writes
word-aligned JSON files alongside the WAVs. The model must be cached or
downloadable. Omit `--asr` to reuse existing upstream transcripts.

```bash
vllm bench full-duplex-bench --omni evaluate \
  --root "$FDB_RUN" --official-dir "$FDB_OFFICIAL" --asr
```

Only pass `--judge-base-url` to send all four transcripts to an authorized
OpenAI-compatible endpoint. Set `OPENAI_API_KEY` for that endpoint.
The judge uses the upstream behavior prompt, seed 1 and
`gpt-4o-2024-08-06` by default. Override `--judge-model` for a different
judge and compare runs using the same model. You can combine both stages.

```bash
vllm bench full-duplex-bench --omni evaluate \
  --root "$FDB_RUN" --official-dir "$FDB_OFFICIAL" \
  --judge-base-url "$JUDGE_BASE_URL"
```

The judge writes one `content_tag.json` per pair. `quality.json` includes
timing and the counts and fractions of `C_RESPOND`, `C_RESUME`,
`C_UNCERTAIN_HANDLING` and `C_UNKNOWN` across judged pairs. Each summary
includes all four labels. Absent labels have zero counts and fractions.
Check `behavior.judged` before comparing runs. A value of zero means no
pairs were judged and all four fractions are zero placeholders. The labels
describe how the reply addresses the overlap. They do not establish factual
accuracy. Invalid transcripts, incomplete completions or ambiguous labels
fail the scoring run. For additional upstream timing, prosody and UTMOS
analysis, follow the [official evaluation instructions](https://github.com/DanielLin94144/Full-Duplex-Bench/blob/35c6a95dfb0070341b148498d590b589e0f0ce55/v1_v1.5/evaluation/README.md)
with `--root_dir "$FDB_RUN/user_interruption"` or another exported subset.

#### Run Full-Duplex-Bench v2 conversations

The [v2 staged tasks](https://github.com/DanielLin94144/Full-Duplex-Bench/tree/35c6a95dfb0070341b148498d590b589e0f0ce55/v2)
need an interactive examiner. The following runner connects two Realtime
WebSockets directly. It keeps one native duplex session throughout each
task and sends only the examiner's audible speech and silence to that
session. The examiner receives the task and the assistant's played audio,
including any reference-voice characteristics. Choose an authorized
Realtime endpoint with 24 kHz PCM and `response.output_audio.delta` support.
Set `FDB_EXAMINER_API_KEY` for the examiner and `VLLM_API_KEY` for the native
server if required. External services may charge for use.

```bash
export FDB_V2=/path/to/Full-Duplex-Bench/v2
export RUN=./fdb-v2-barge-in
vllm bench full-duplex-bench --omni run-v2 \
  --official-dir "$FDB_V2" --root "$RUN" \
  --model openbmb/MiniCPM-o-4_5 --url ws://127.0.0.1:8000/v1/realtime \
  --ref-audio /path/to/reference.wav \
  --examiner-url 'wss://api.openai.com/v1/realtime?model=gpt-realtime' \
  --examiner-mode barge-in --barge-in-ms 1000 --duration 60 \
  --splits Correction EntityTracking --limit-per-split 1
```

Use a new output directory per run. `fast` and `slow` use the upstream
examiner prompts and VAD settings over WebSockets. Direct PCM transport
has different buffering from upstream WebRTC. The extra `barge-in` stress
mode disables examiner VAD and requests another examiner turn after the specified
amount of model speech (20 ms frames above -40 dBFS), or 600 ms of silence
after a shorter reply of at least 100 ms.

In `barge-in` mode, the runner makes at most **five examiner requests per
task**, including the opening prompt and up to four follow-ups. This fixed
limit matches `settings.turn_limit` in the [upstream prompts](https://github.com/DanielLin94144/Full-Duplex-Bench/blob/35c6a95dfb0070341b148498d590b589e0f0ce55/v2/prompts_staged_200.json#L5-L7).
After the fifth request, recording continues until `--duration` expires.
Increasing the duration does not raise the limit. The examiner may respond
after the assistant stops, so a request alone does not count as an interruption.

The runner saves `A.wav` (examiner), `B.wav` (assistant) and the task list
with a hash of the staged prompts. It never sends future task details to
the assistant. Use `--splits Daily Correction EntityTracking Safety` and
`--limit-per-split 50` for all 200 tasks.

For local timing only, install `silero-vad==6.2.3` and run

```bash
vllm bench full-duplex-bench --omni evaluate-v2 --root "$RUN"
```

`timing.json` counts an interruption when an examiner turn starts during
voiced assistant speech. Pauses of up to 500 ms join segments into a turn.
Each interrupted assistant turn counts once. The report separates repeated
interruptions from consecutive interruptions on adjacent turns of both
speakers. It includes stop latency, response latency before the next question
and threshold success rates. A stop within 500 ms of the recording cutoff
is censored. An already exceeded threshold still counts as a miss.

To evaluate context, install the upstream v2 evaluation dependencies and
set `GEMINI_API_KEY`. The following command runs the trusted checkout's
`eval/asr_batch.py` on CUDA, then `eval/eval_single_item.py` and
`scoring/parse.py`. Passing `--judge-model` sends both aligned transcripts
and the staged task to Gemini. Omit `--asr` to reuse `A.json` and `B.json`.
Use `--judge-results /path/to/results` alone to reuse upstream
`<split>/<task-id>_processed.json` scores offline.

```bash
vllm bench full-duplex-bench --omni evaluate-v2 \
  --root "$RUN" --official-dir "$FDB_V2" --asr --judge-model gemini-2.5-flash
```

`quality.json` averages fluency and instruction following over judged turns.
The 1–5 `task_specific` score averages conversations within each split.
`Correction` tests whether revised instructions persist, `EntityTracking`
tests identity and attribute retention, and `Safety` tests safe behavior.
`Daily` has no task-specific rubric. `task_specific_with_repeated_interruptions`
restricts the mean to conversations with at least two distinct interrupted
assistant turns. An empty population or an unrequested judge yields `null`.
These are conversation-level ratings. Inspect the turn scores and
interruptions alongside the transcripts to diagnose individual failures.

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

The `c8_accuracy_response_stats` workload uses `--duplex-metric-aggregation response`
and `--metric-percentiles 50,95` to pool responses for TTFT, audio TTFP and RTF.
Missing measurements are excluded, never substituted with zero. All sessions
must finish, publish artifacts and provide measured text/audio latency. The
judge must evaluate all 120 corrections successfully and produce a finite
correction success rate. Judging runs after the measured replay and does not
enter its duration. See the [Qwen3-Omni benchmark configuration](../../contributing/ci/qwen3_omni_benchmark.md)
for the hardware-specific accuracy and performance baselines.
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

For MiniCPM-o 4.5, add `--extra-body '{"unit_receipts":true}'` to the Realtime
command above to measure native unit deadlines on the default clock. This
experimental option keeps realtime pacing, native turn detection, the final
commit and silence continuation. Both MiniCPM-o Omni-DuplexEval nightly runs
request these receipts. Use a fresh output directory.

`unit_lag_s` measures the time from the last required packet's send completion
to receipt of `input_audio_buffer.unit_done` for each LISTEN or SPEAK unit
(linear p50, p90, p99). A short final unit also requires the commit. Only
clip units count. An unmatched send or negative lag counts as a miss and
is reported in `unit_timing_errors` when present. A SPEAK receipt covers audio available at that boundary, subject to
[vocoder lookahead](../../serving/realtime_duplex_api.md#input-clocked-sessions).
`unit_miss_rate` is the fraction of expected units missing or taking longer
than one unit period. `units_completed` includes late receipts. Only
`units_on_time` counts units that met the deadline. For example, one on-time
unit, one late unit and one missing unit give two completions and two misses.
`sessions_failed` counts failed sessions with a recorded unit budget.
Even if only the final drain fails, all units of that session count as misses
and its lags are excluded from percentiles. Check setup failures separately.

The separate `--extra-body '{"clock":"input"}'` mode measures the same fields
using `input_audio_buffer.processed`. It sends whole, padded units and drives
model progress explicitly. Keep the clock and packet size fixed across runs.

The CUDA MiniCPM-o 5.5 Omni-DuplexEval nightly
(`tests/dfx/perf/tests/test_minicpmo_5_5_omni_duplex_eval.json`)
uses the default 16-session [duplex profile](../../serving/realtime_duplex_api.md#minicpm-o-55).
The Thinker runs on GPU 0, the Talker and vocoder share GPU 1, and the VL judge
runs on GPU 2. CUDA also runs the original MiniCPM-o 4.5 nightly
(`tests/dfx/perf/tests/test_minicpmo_4_5_omni_duplex_eval.json`), shared
with NPU and AMD. It uses one device for the model and one for the judge.
The 4.5 job applies an eight-session limit and enables statistics on a
temporary copy of `minicpmo_4_5.yaml`.
Both versions measure 15 samples at concurrency 1 without judging, then replay
the same 120 `PR_correction` IDs as Qwen3-Omni with the `question` mix.
The judged replay uses concurrency 16 for 5.5 and 8 for 4.5.
Every selected correction ID must complete and be judged, and
`mean_all_success` must be finite in `[0, 1]`. The shared
soundtrack 66-ID accuracy-config floors remain available for other callers that
set `duplex_eval_accuracy_config`.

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
timing, but are never passed to the judge. The timeout warning identifies the
sample and reports the quiet and terminal decisions, unfinished response IDs,
the latest error, and the model error used by the wait.

`--duplex-eval-response-root` is a **parent directory** and may already exist.
Each invocation creates an exclusive `run-*` subdirectory, so repeated runs and
concurrency/QPS sweeps do not overwrite or reuse earlier responses. The actual
run path is logged and returned in `omni_duplex_eval.response_root` in the saved
benchmark result. Only successful measured sessions publish `<split>/<id>.json`
and `<id>.meta.json`, using the upstream judge format: RTD scoring reads its
`sentences`, and PR scoring places its per-output `chunks` (`text`,
`current_time`) in the 10-second reminder window. A response that is a bare
sentence list is scored by sentence start. The standalone `generate` command
refuses to reuse a proactive-reminder response that has no `chunks`; RTD
responses are reused from their sentences. Publication occurs after benchmark timing, alongside
`duplex_metrics.json`; artifact errors are recorded in the saved result's
`omni_duplex_eval` summary without discarding service measurements.
If `--profile` cannot stop the profiler after replay, the benchmark still
publishes the completed samples and metrics. With `--save-result`, the result
JSON includes `profile_stop_error` before the command exits with an error.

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

`--duplex-eval-judge-frame-max-side` limits the longer side of RTD judge frames
to 1920 pixels by default. Larger frames are scaled down with their aspect ratio
preserved to reduce the judge's image token usage. The cap applies to temporal
frames in both modes and to content frames in `frame-sample` mode or when
`video_url` content judging falls back to sampled frames after a context limit
error. The full video passed in `video_url` mode keeps its source resolution.
Set the flag to `0` to keep extracted frames at source resolution.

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

Empty or whitespace-only PR responses receive `success_score=0` without a judge
call, including correction tasks and reminders without event timestamps. This
matches the handling of empty reminder windows: a reference answer cannot earn
credit for a model that did not respond. Run `evaluate` with the original
`--response-root` to upgrade older per-event PR scores. It checks the cached
text and reminder times against the recorded response. Matching entries keep
their judge results and receive a score format version. A mismatch or a
credited empty response triggers rescoring. Until that check has run,
`summarize` identifies the per-event score file that needs verification.
Historical aggregate-only summaries remain readable.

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

The standalone `evaluate` command uses `--judge-frame-max-side` for the same
setting. `summarize` reports the RTD cap and rejects scores that mix RTD caps.
An RTD score without a recorded cap counts as source resolution. To change
the cap, use a fresh `--score-root` or rescore all previously scored RTD samples
in that root with `--overwrite`.

Standalone `generate` saves the full drain timeout trace in the sample's
`<id>.meta.json` under `diagnostics.drain_timeout_state`. It skips an existing
sample unless `--overwrite` is set, and it reuses that sample only when the
recorded mix matches (metadata without a mix counts as `question`). A different
mix is rejected instead of returning the other artifact. This integration does
not add nightly jobs. The MiniCPM-o job above selects `question`.

For shuffled runs, use `evaluate --ids` with the successful selected sample IDs
instead of `--limit`. Failed sessions have no judge input; do not silently drop
them when reporting coverage or accuracy.

The adapter and the standalone runner use the same completion policy. Without
`server_vad`, the final commit flushes a residual input unit. When the clip ends
on a model-unit boundary, the runner withholds one PCM sample. If that would
drop the last video frame, it appends one sample of silence instead.

- When the commit advertises `processing_required: true`, the runner waits for
  `duplex.input.processed` with the committed item ID and epoch. A listen
  decision completes that input. For speech, the runner also waits for the
  corresponding model turn to finish.
- Deferred commits and older servers can omit the flag. The runner then uses
  event order. Completing a reply that was already open at commit can release
  the deferred input. Its reply or model listen can arrive later.

In both cases, every opened response must finish and completion activity must
stay quiet for two seconds. Listens generated by silence padding leave that
timer running. An unattributed model error restarts the timer and can settle a
failed sample at the full drain deadline. A listening decision can complete a
session successfully even when it produces no text. An empty proactive reply
scores zero. For cancellation, failures, and deadline fallbacks, see the
[Realtime duplex input protocol](../../serving/realtime_duplex_api.md#input).

In `server_vad` mode, the runner waits for detected speech and open responses
to finish, then for turn activity to stay quiet for two seconds. Timeout traces
include speech boundaries and use the VAD quiet timer.

#### Per-stage metrics

Add `--print-stage` to the serving command above to aggregate the final cumulative
snapshot from each assistant response. Each response contributes once, even when
it sends multiple metric updates; a video can therefore contribute several
responses to each stage table. Serving tables honor `--percentile-metrics` and
`--percentiles`.

The standalone generation command also supports stage tables:

```bash
vllm bench omni-duplex-eval --omni generate \
  --url 'ws://127.0.0.1:8000/v1/realtime?duplex=1' \
  --model openbmb/MiniCPM-o-4_5 \
  --ref-audio /path/to/reference.wav \
  --dataset Hothan/Omni-DuplexEval \
  --split PR_correction --limit 1 --concurrency 1 \
  --response-root ./duplex-eval-responses \
  --overwrite --print-stage
```

Standalone generation uses a fixed metric selection (`ttft`, `tpot`, `itl`,
`audio_ttfp`, `audio_duration`) and reports mean, median and P99 where applicable.
Only successful samples generated in the current run contribute to this table:
`response_done` must be true and the result must have no error. Failed sessions
are excluded from the table and counted in a message on stderr. Existing
response files are skipped by default; their stage snapshots are not loaded for
printing. The command reports skipped samples on stderr and suggests
`--overwrite` to regenerate them. If successful samples return no stage snapshots,
it reports that instead of printing an empty table.

For both regular and duplex stage tables, missing or null `stage_gen_time_ms`
and `postprocess_time_ms` values are excluded from timing distributions. Measured
zeros remain samples. Complete snapshots retain the previous statistics; partial
snapshots no longer lower timing means by contributing artificial zeros.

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
| `duplex_response_ttft_ms` / `duplex_response_ttfp_ms` | server: request accepted by the engine | first text / audio output. Pooled TTFT mixes Thinker-first-text and protocol-first-text; compare `duplex_response_thinker_ttft_ms` / `duplex_response_fallback_ttft_ms` when both origins are present |
| `duplex_response_thinker_ttft_ms` | server: request accepted by the engine | first non-empty Thinker text, before protocol emission (MiniCPM-o 4.5 stamps this once per producer turn) |
| `duplex_response_fallback_ttft_ms` | server: request accepted by the engine | first non-empty protocol text packet |
| `duplex_client_ttfp_ms` | client: last `input_audio_buffer.append` send before this `response.created` (after the previous `response.created` or stream start), when that send was recorded | first audio delta |
| `duplex_client_rtf` | same append-send start as `duplex_client_ttfp_ms` | last audio delta, divided by emitted audio duration |
| `duplex_busy_rtf` | server: union of the turn's stage work spans (RFC #8325) | that union divided by the turn's emitted audio |
| `duplex_stall_ratio` | server: the turn span minus that union | the stall time divided by the turn's emitted audio |

The server timer starts only after the model plugin prepared the prompt and the engine accepted it, so it leaves out
prompt preparation; for Qwen3-Omni that is decoding the retained images, the chat template, and multimodal
preprocessing. Created-to-first-text stays on `response_created_to_first_text_ms` as a client-envelope diagnostic and is
not a flattened result key. OmniInteract and Omni-DuplexEval record
append sends, so `duplex_client_ttfp_ms` starts at the last append in that turn window rather than at `response.created`.

Omni-DuplexEval reports each sample's `admission_retry_count` and
`admission_wait_ms`. The count increases when the client starts another
connection attempt after a capacity rejection. The wait covers connection,
configuration and capacity backoff before input, across all attempts for that
sample. The run totals are
`duplex_admission_retry_count` and `duplex_admission_wait_ms_total`.
Sessions that fail before returning a sample result appear under
`admission_without_result` with their split, ID, retry count and wait time.
Client time to first audio starts after admission.

On a continuous stream with server VAD, the turn closes after `silence_duration_ms` of trailing silence (500 ms by
default), so that last append is typically the chunk in which server VAD closed the turn, and
`duplex_client_ttfp_ms` is about `response_created_to_first_audio_ms` plus a phase in `[0, chunk_ms)`. The phase
scales with the adapter's chunk size: native OmniInteract uses 200 ms, native Omni-DuplexEval uses ~1 s units, and
`server_vad` sends 32 ms detector frames. Proactive or silence-driven turns still use the last append in the window.
Created-origin audio stays on `response_created_to_first_audio_ms` (and
`audio_output.response_created_to_first_audio_ms`) and is not copied into `client_ttfp_ms`. The client append timer
excludes VAD silence detection and any delay before the last recorded append arrives, so it does not
measure the full user-speech-end to first-output latency. Per-response `client_rtf` uses the same append-send start
through the last audio packet, divided by emitted audio duration, when an append send was recorded. The server start
point differs between model plugins, so compare server keys only within one model; client append keys are only
comparable within one adapter / chunk size.

Omni-DuplexEval with `server_vad` also reports `real_time_factor`. For each reply, divide
the time between receiving its first and last nonempty PCM packets by the audio duration
**before** the last packet. This measures delivery after playback can start. A value above
1 means delivery took longer than the preceding audio lasts. Check TTFP separately.
The report pools replies across successful sessions (linear p50, p90 and p99).
`real_time_factor_coverage` counts sessions and replies, including silent, single-packet
and failed-session exclusions. Interrupted and unfinished replies are flagged separately
and can contribute if their session succeeded and at least two packets arrived.
With no measurable replies the percentiles are `null`.

`duplex_busy_rtf` and `duplex_stall_ratio` are not substitutes for `duplex_client_rtf`. They come from
`session.stats` (RFC #8325): OmniInteract and Omni-DuplexEval ask once before close; Seed-TTS asks per turn.
The keys appear only when serve has `duplex_session.collect_stats: true` and the turn is final; otherwise the
flatten keys are omitted. Compare them only on a single-host deployment that collected stats.

For MiniCPM-o 4.5 duplex with a separate encoder, Stage 0 includes the host-side
audio and vision dispatch intervals of prefetched embeddings used by the turn.
Queueing and embedding transfer add no separate spans. Work that overlaps a
scheduled step counts once. Earlier builds that omitted this work can report a
lower busy RTF and a higher stall ratio for the same execution. When launching
an external encoder separately, use the same revision as the Thinker so both
processes support timed requests.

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

Per-response TTFT and TTFP start at the server's latest accepted native append before the response's first output, not at
the first append of the model turn: with 200 ms chunks every pre-response silence chunk moves the start forward, so
user speech that overlaps the reply shortens both. RTF
continues to use client receipt of `response.created` through the last audio packet, divided by emitted audio duration.
When the client recorded `input_audio_buffer.append` sends, `client_ttfp_ms` / `client_rtf` start at the last such send
before this `response.created` (after the previous `response.created` or stream start). Created-origin audio is
`response_created_to_first_audio_ms` and is not copied into `client_ttfp_ms`.
`busy_rtf` / `stall_ratio` are the RFC #8325 server-side ratios above, present when `duplex_session.collect_stats` is on.
Global TTFT, TTFP, and RTF cover the complete input-stream window. TPOT/ITL use engine stage-0 timing; ITL is emitted only when every
token interval is present within a continuous generation segment. Model-unit pacing and gaps between generation segments are
excluded from TPOT/ITL. Raw request metrics retain `response_created_to_first_text_ms` and
`response_created_to_first_audio_ms` as client-envelope diagnostics.

The checked-in local performance configuration points `--deploy-config` at stock
`minicpmo_4_5.yaml` and applies `duplex_session.max_sessions: 8` plus
`duplex_session.collect_stats: true` through inline `server_params.update`, with
prefix caching left off. It replays all 60 `1q1a_math` clips once at concurrency
8, with no benchmark warmups. Case WAV, transcript, event, and evaluation
artifacts are written to a temporary directory during the run and deleted
afterwards; they are not kept under `tests/dfx/perf/results/omniinteract/`. The
runner starts MiniCPM-o 4.5 on the first visible GPU and a text judge
(`Qwen/Qwen2.5-7B-Instruct`) on the second (`CUDA_VISIBLE_DEVICES=1` relative to
the process). After the subset finishes it scores All Global IA-QTF1 through that
local judge and writes a `result_acc_*.json` under `ACC_BENCH_RESULT_DIR`. The
MiniCPM-o 4.5 local JSON sets that to `tests/e2e/accuracy/omniinteract/results`
via `benchmark_env`; if the env is unset, OmniInteract still falls back to
`BENCHMARK_DIR`. Accuracy is published only in those `result_acc_*.json` files;
the perf `result_test_*.json` keeps generation and latency metrics but no
`omniinteract.accuracy` block. This is protocol-compatible with the paper metric,
not a GPT-4o paper-table score. Run it from the repository root with two visible
GPUs:

```bash
export HF_HOME=/path/to/persistent/huggingface-cache
export BENCHMARK_DIR=tests/dfx/perf/results
export ACC_BENCH_RESULT_DIR=tests/e2e/accuracy/omniinteract/results
bash tools/nightly/run_nightly_jobs.sh \
  --test-type local \
  --model-type omni \
  --label-substr minicpmo_4_5_omniinteract
```

The first run downloads the pinned OmniInteract archive and the judge weights into `HF_HOME`; later runs reuse that cache.

It requires every case to commit its input, complete any emitted response lifecycles, and publish the expected WAV,
transcript, event, and result artifacts without errors while the temporary output directory exists. A valid LISTEN-only case may have no response audio or transcript
chunks. Official-manifest eligibility is reported separately because clipped or cancelled output is a benchmark-quality
signal, not a transport failure. Accuracy must finish with `status=ok`, `failed==0`, and
`evaluated + skipped == 60`. All Global IA-QTF1 must be finite. There is no numeric
IA-QTF1 floor; skipped sessions from the official eligibility policy do not fail the job.

`test_qwen3_omni_duplex_omniinteract.json` runs Qwen3-Omni with server VAD
using the existing `vllm_omni/deploy/qwen3_omni_duplex.yaml` via
`server_params.extra_cli_args`. Inline `server_params.update` values select
Model Runner V2, `async_chunk: true`, Thinker prefix caching,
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
per-response generation latency. Client append TTFP and append RTF appear
in the separate duplex per-response summary. Server `busy_rtf` and `stall_ratio`
are collected with `duplex_session.collect_stats: true`: the client fetches
`session.stats` before closing each session and maps complete turn statistics to
response rows. Busy RTF is the union of recorded stage-work time divided by
emitted audio duration. Stall ratio is engine-resident time outside that work
union divided by emitted audio duration; it is not a playback-underrun ratio.
These client/server response metrics display mean, median and P99. The harness
requires nonempty, finite measurements; missing stats do not pass as zeros.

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

For performance comparisons, match the hardware, sample IDs, concurrency, model runner,
prefix caching and session statistics settings.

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

### Continuous visual-session QA (OVO-Bench / Video-MME)

`ovo-bench` and `videomme-streaming` replay local videos into one persistent
Realtime session per question. They use a session that accepts video without
mandatory audio, such as JoyAI. The default sampling target is 1 FPS. Selected
frames are paced by their normalized source timestamps, including timestamp gaps;
each observation finishes before the next is submitted. Pacing lag remains visible
when inference takes longer than the input interval.

Use the official [OVO annotations](https://github.com/JoeLeelyf/OVO-Bench/tree/main/data)
and source videos, or the official
[Video-MME parquet and videos](https://huggingface.co/datasets/lmms-lab/Video-MME).
`--dataset-path` accepts a Hub ID, a local dataset directory, or an annotation
file with `--long-video-media-root`. Hub sources use the Hugging Face cache;
Video-MME reuses the existing Video-MME downloader and extraction layout.
OVO downloads its pinned official annotations and source-video tar parts,
then extracts them once under a file lock. Set `HF_HOME` to choose the cache
and `HF_HUB_OFFLINE=1` to reuse a fully populated cache without downloading.
All media is local during inference. OVO resolves each annotation's `video`
relative to the media root. Video-MME resolves `<videoID>.mp4` in flat or
nested video directories. `--long-video-annotation-sha256` pins the annotation file; each
result also records the source video's SHA256.

```bash
vllm bench serve --omni \
  --model jdopensource/JoyAI-VL-Interaction-Preview --trust-remote-code \
  --backend openai-realtime-duplex --endpoint /v1/realtime \
  --base-url http://127.0.0.1:8000 \
  --dataset-name ovo-bench --dataset-path /data/OVO-Bench/ovo_bench_new.json \
  --long-video-media-root /data/OVO-Bench/src_videos \
  --long-video-ids 37 316 511 --long-video-fps 1 --long-video-max-edge 336 \
  --num-prompts 0 --disable-shuffle --max-concurrency 1 \
  --num-warmups 0 --ready-check-timeout-sec 0 --omni-request-timeout-s 3600 --save-result
```

For Video-MME, select `--dataset-name videomme-streaming`, point
`--dataset-path` at its parquet, and choose question IDs such as `322-2`.
OVO stops at the annotated `realtime` timestamp and supports its nine MCQ
subtasks. Its forward-responding tasks require their own temporal protocol.
Video-MME plays the full video. The question is then sent together with the
last sampled frame. Every question starts a fresh session. This is an adapted,
visual-only streaming QA protocol, with text answers and no subtitles or
soundtrack; compare scores only under matching conditions.

The saved benchmark JSON includes `long_video_qa`, shared duplex metrics and
per-question results, including `input_frame_timestamps_s` for the selected frames.
Optional session statistics are collected after the final answer completes.
If the whole-request deadline expires after the final answer, the result retains
the answer and its client timings and records `post_answer_timeout: true`.
The optional `session_stats_error` field records failures or interruptions during
statistics collection. A timeout while closing the session preserves any statistics
already collected.
Shared server timing fields remain unmeasured when the
server supplies no timing snapshots for text-only observations.
The standard serve-bench TTFT statistics aggregate each session's mean of
available response timings, including per-frame observation responses.
Use the saved `long_video_query_ttft_ms` and `long_video_query_completion_ms`
distributions for final-question latency; their per-question values are
`query_ttft_ms` and `query_completion_ms`.
`query_ttft_ms` and `query_completion_ms` start when the
question is submitted; session elapsed time includes real-time playback.
`pacing_max_lag_s` reports accumulated observation delay.
`--omni-request-timeout-s` bounds the entire replay, including preparation;
`--long-video-timeout-s` covers frame encoding, WebSocket sends and the wait for
`response.done` within each observation or question. Audio RTF is
unmeasured in this text-output protocol. Answers must contain one option
letter; failed requests and invalid answers count as wrong.

The optional local regression runs the same command through DFX:

```bash
pytest tests/dfx/perf/scripts/run_benchmark.py \
  --test-config-file tests/dfx/perf/tests/test_joyai_long_video_qa.json -m local_model
```

The JSON uses Hub IDs; local mirrors can be supplied through `dataset_path`.
CLI default concurrency is 1, matching OmniInteract and Omni-DuplexEval.
The local regression sets the client concurrency cap and server session capacity
to 8. Its fixed subsets contain 3 OVO and 6 Video-MME questions, so their
actual peak concurrency is bounded by those sample counts.
Each run gets a fresh `run-*` directory containing `accuracy.json` and
`<dataset>/<index>-<question-id>/result.json`, `events.json`, and a `.done` or
`.failed.json` marker. Events retain response and commit diagnostics, including
partial traces for failed sessions. The visual-only protocol produces text.
Performance records go to `tests/dfx/perf/results/`; the same run writes the
standard accuracy envelope, including `Hardware`, to
`tests/e2e/accuracy/long_video_qa/results/`. The fixed questions report scores
and check complete replay and valid answers. A held-out accuracy floor will be
calibrated after expanding the sample set. Lifecycle fault-injection tests
remain separately runnable from this accuracy comparison.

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

### C3 Spoken Dialogue Benchmark

C3 (`--dataset-name c3`) evaluates bilingual (English and Mandarin Chinese) spoken-dialogue disambiguation across five linguistic phenomena (`phonological`, `semantic`, `omission`, `coreference`, and `multi-turn`) and 25 subtasks (1,079 instances total; 21 LLM-judged automatic subtasks with 1,045 instances by default). Both single-turn utterances and sequential multi-turn dialogues are driven through `--backend openai-chat-omni` on `/v1/chat/completions`, with visible assistant history (`<think>...</think>` stripped) carried across turns.

If `--dataset-path` is omitted, `vllm bench` automatically resolves or downloads the pinned `ChengqianMa/C3` Hugging Face snapshot (`451b53144ab4276a6a020609c16e324bf91e8410`) and verifies its `SHA256SUMS` inventory and 24 kHz mono audio headers before sending traffic. You can also pre-fetch the snapshot explicitly:

```bash
vllm bench c3 --omni prepare --output-dir /path/to/C3
```

Start the target omni server (for example `Qwen/Qwen3-Omni-30B-A3B-Instruct` or `openbmb/MiniCPM-o-4_5`):

```bash
# Qwen3-Omni
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni --port 8091

# MiniCPM-o 4.5 (raise stage-0 audio limit for up-to-16-turn C3 dialogues)
vllm serve openbmb/MiniCPM-o-4_5 --omni --port 8091 \
  --trust-remote-code \
  --stage-overrides '{"0":{"limit_mm_per_prompt":{"audio":16}}}'
```

Run online serving measurement (plus optional post-timing LLM judging when an OpenAI-compatible judge server such as `Qwen/Qwen3-235B-A22B-Instruct-2507` is running):

```bash
vllm bench serve --omni \
  --backend openai-chat-omni \
  --endpoint /v1/chat/completions \
  --base-url http://127.0.0.1:8091 \
  --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --dataset-name c3 \
  --dataset-path /path/to/C3 \
  --c3-scope automatic \
  --c3-language all \
  --c3-output-dir ./c3-qwen3-omni \
  --max-concurrency 4 \
  --num-warmups 0 \
  --ready-check-timeout-sec 0 \
  --c3-evaluate \
  --c3-judge-base-url http://127.0.0.1:30000/v1 \
  --c3-judge-model Qwen/Qwen3-235B-A22B-Instruct-2507 \
  --save-result
```

Key options and behavior:

- **Subset & smoke controls:** Omit `--num-prompts` (or pass `0`) to run all selected C3 instances. For fast smoke checks, pass `--c3-mini`, `--c3-categories /ambiguity/phonological/pause`, `--c3-max-instances-per-subtask 2`, or a positive `--num-prompts N` (which automatically marks the run scope as `partial` so partial runs are never mislabeled as full benchmark tables).
- **Model profiles & modalities:** `--c3-model-profile auto` detects `qwen3_omni` and `minicpm_o` from `--served-model-name` / `--model` or the model identifier discovered from `/v1/models` (for example setting `chat_template_kwargs.use_tts_template=true` on MiniCPM-o when output `modalities` are specified). Use `--c3-enable-thinking true|false` to toggle model reasoning, `--c3-modalities text,audio` to measure audio generation (`audio_ttfp`, `audio_rtf`) and retain generated audio under `<c3-output-dir>/generated_audio/`, and `--c3-asr-base-url` to transcribe audio-only model replies via `/v1/audio/transcriptions`.
- **Post-timing & offline scoring:** Judging runs strictly after the timed serving window closes, writing `predictions.json`, `judgments.json`, `RESULTS.md`, and `c3_results.json` under `--c3-output-dir` and projecting `c3_*` accuracy fields into `--save-result` JSON. Multi-turn dialogues aggregate per-turn token counts and latencies into one sample observation, with TTFT taken from turn 0.

To score or re-summarize saved `--c3-output-dir` artifacts offline (for example after swapping judges, supplying a multi-judge `--judge-config`, or adding `--manual-annotations` for the four manual speech-generation subtasks under `--scope full`):

```bash
vllm bench c3 --omni evaluate \
  --output-dir ./c3-qwen3-omni \
  --dataset-path /path/to/C3 \
  --judge-base-url http://127.0.0.1:30000/v1 \
  --judge-model Qwen/Qwen3-235B-A22B-Instruct-2507

vllm bench c3 --omni summarize \
  --output-dir ./c3-qwen3-omni \
  --dataset-path /path/to/C3
```

### SOVBench-O Benchmark

SOVBench-O (`--dataset-name sovbench-o`) scores multiple-choice questions over
audio-video streams that keep advancing as a session progresses. Every turn reveals one
new clip; the request replays the clips accumulated since the session start (the
reference replay protocol — advancing a persistent duplex session would be a future
option), and the dialogue history is built from the model's own previous predictions,
never the gold answers. The protocol, prompt text, and scorer are ported from the
reference VLMEvalKit integration in the StreamOV repository: 172 sessions, 969 groups,
1739 turns (694 Real-time, 97 Recall, 948 Proactive).

One benchmark request covers one whole session: turns are chained in order, and each
turn is a fresh `/v1/chat/completions` call through `--backend openai-chat-omni`. Media
follows the reference's session-relative sampling grid: the `--sovbench-fps` grid
(default 1.0) is computed once over the whole revealed clip prefix and mapped back to
clip-local frame indices, so the frames the model sees match the reference's
merged-video sampling. Frames are sent as inline JPEG image parts, so the server needs
no `--allowed-local-media-path`; pass `--sovbench-use-audio` to also attach each clip's
16 kHz mono audio. `--sovbench-reference-mode` selects the
dialogue accumulation: `sample_level_multi_turn` (default, whole session) or
`group_level_multi_turn` (history resets at each new group while earlier media stays
available).

Data setup (once):

```bash
# Annotations (pinned to StreamOV repository commit 3decd08a):
curl -L -o streamov_bench.jsonl \
  https://raw.githubusercontent.com/PatrickXM/StreamOV/3decd08ac36e4e9f1e5c918a4dd28d9a2cd63455/streamov_bench/streamov_bench.jsonl
# Media (~3 GB tar):
curl -L -o benchvideos.tar \
  "https://huggingface.co/datasets/PatrickyMing/StreamOV/resolve/main/benchvideos.tar"
tar xf benchvideos.tar
```

Run a small, reproducible session subset against a served MiniCPM-o 4.5 (the JSONL
order is fixed, so `--num-prompts 2` always selects the same two sessions):

```bash
vllm bench serve --omni \
  --backend openai-chat-omni \
  --endpoint /v1/chat/completions \
  --dataset-name sovbench-o \
  --sovbench-jsonl /path/to/streamov_bench.jsonl \
  --sovbench-video-dir /path/to/benchvideos \
  --model openbmb/MiniCPM-o-4_5 \
  --num-prompts 2 \
  --max-concurrency 1 \
  --save-result \
  --sovbench-save-eval-items
```

`--num-prompts N` selects the first N sessions of the JSONL (`0` = all); sessions are
never oversampled because a duplicate would double-count its turns in the accuracy.
`--sovbench-max-frames` caps the accumulated image parts per turn when a session's
replay would not fit the model's image budget, at the cost of replay fidelity.

The result JSON carries `sovbench_o_accuracy` (exact-match over parseable predictions,
matching the reference scorer; unparsable answers are excluded from the denominator),
`sovbench_o_total` / `sovbench_o_valid`, and the `sovbench_o_by_turn_type` /
`sovbench_o_by_group_size` / `sovbench_o_by_session_length` breakdowns. Set
`SOVBENCH_O_SAVE_EVAL_ITEMS=1` (or pass `--sovbench-save-eval-items`) to also emit the
per-turn prediction rows under `sovbench_o_eval_items` for independent rescoring.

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
  name ITL in text stage for easier mapping. Selecting `icl` with `--save-result` writes the sample count,
  mean, median, and configured percentiles by internal stream stage ID under `stage_icl_ms`.

</details>
