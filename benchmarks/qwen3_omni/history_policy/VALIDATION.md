# Qwen3-Omni history validation status

The integrated implementation is a draft. Ten-minute service quality and the
requested final single-session/eight-session comparisons remain unaccepted.
The measurements below establish the observed failures and the decoding
intervention; they are not measurements of the final PR revision.

## Repeated visual summaries

With 100 frames from StreamingBench Real-Time 234, the visual summary consumed
13,317 input tokens and repeated one bullet 2,084 times. With no explicit
output cap, generation used the remaining 52,219 tokens of the 65,536-token
context and ended with `length`. Such output must remain rejected as memory.

The same request's first 512 generated tokens reproduced the loop three times.
Neither configured end token (151645 or 151643) occurred. A normal Real-Time
236 request generated token 151645 and stopped, so these observations do not
indicate a broken EOS recognizer. Explicitly setting both stop-token IDs did
not resolve the loop. The observations identify repetitive greedy generation;
they do not establish a deeper cause inside the model's logits.

| Controlled request | Natural endings | Generated tokens per request |
| --- | ---: | --- |
| Original parameters, 512-token observation window | 0/3 | 512, 512, 512 |
| Explicit EOS IDs only, same observation window | 0/3 | 512, 512, 512 |
| Only `repetition_penalty=1.05`, `max_tokens=null` | 3/3 | 268, 268, 268 |
| Normal Real-Time 236 control, original parameters | 1/1 | 128 |

Applying 1.05 also produced natural endings on seven other 100-frame inputs:
Real-Time 236, 237, 37 and SQA 12, 14, 15, 9. Together these cover eight inputs;
only the failing input was repeated three times. This is neither a concurrency
benchmark nor a question-answer accuracy result. `max_tokens=null` removes the
explicit generation cap but still respects the model-context capacity.

[visual-summary-repetition.json](evidence/visual-summary-repetition.json)
contains the complete generated text and token IDs for those requests, their
sampling parameters, the exact prompt and frame JPEG hashes. The outputs are
model generated. Media bytes are obtained from the pinned dataset rather than
included in Git. The artifact also includes the source-file hash map and
software versions of the measured checkout.

The implementation applies configurable `visual_summary_repetition_penalty`
(default 1.05) to frame summaries and visual-note merges. Dialogue/audio
summaries and foreground answers keep their existing sampling behavior. A
value of 1.0 enables the original comparison. Finite positive values are
required. Incomplete, oversized or stale summaries remain rejected without
advancing source coverage. This intervention reduces the demonstrated failure;
it does not guarantee that every possible input will finish normally.

## Earlier real-clock calibration, before repetition penalty

Eight sessions (four Real-Time and four SQA) received 1 fps, maximum-side
448-pixel images and timestamped text questions. Paired policies used identical
frames, model/deployment settings and hardware. A capacity probe determined
the complete common prefix; separate fresh baseline and candidate runs then
answered the same 34 questions. Each row below is one calibration comparison,
without repeated-run confidence intervals.

| Common-prefix metric | `full_history` | Incremental candidate |
| --- | ---: | ---: |
| Overall correct | 20/34 | 23/34 |
| Current-frame questions | 3/3 | 3/3 |
| Historical-frame questions | 9/14 | 8/14 |
| Cross-turn dialogue questions | 8/17 | 12/17 |

The historical-frame accuracy ratio is 8/9 = 88.9%, below
the required 90%. Seven summary attempts were truncated, with up to four
rejections of the same source. Thus the candidate did not pass acceptance.

A separate 600-second candidate run accepted all 600 frames in each of eight
sessions and completed all 37 answers, with 22 correct. Four summaries were
truncated. Uncompressed input peaked at 213 frames with approximately 213
seconds of waiting. Running for ten minutes did not establish memory quality
or sufficient compression progress. The configured 100-frame ceiling produced
actual frame batches of 1–24 because `chunk_tokens=3328` still bounded inputs.
This describes the measured implementation before visual-input decoupling;
the current implementation no longer applies that dialogue batch limit to
visual frame or visual-note inputs. Fresh measurements are required.

Candidate settings were `recent_tokens=7680`, `chunk_tokens=3328`,
`summary_tokens=4096`, `summary_target_tokens=768`,
`visual_chunk_images=100`, `visual_summary_tokens=4096`,
`visual_mid_group=3`, `visual_max_long=15`, and
`history_summary_during_audio=true`. The repetition penalty was still 1.0.
Foreground sampling used temperature 0 and a 128-token output cap; prefix
caching was disabled. Model context was 65,536 tokens.

Both experiments used Qwen3-Omni-30B-A3B-Instruct revision
`26291f793822fb6be9555850f06dfe95f2d7e695`, vLLM 0.34.0,
PyTorch 2.14.0+cu130 and Transformers 5.22.0 on two GPUs. The host reports
L20X (143,771 MiB per GPU); the host owner identifies these devices as H200.
Scheduling used `gpu run`. The earlier calibration did not retain generated
audio files, so it cannot substantiate audio-output or continuity claims.
No PR-head end-to-end performance improvement is claimed here.

The measured checkout was based on
`0b6b40d0f9b282a2007cf12eb88c62e09a9c68fa`, with source-content digest
`a2f148cb740446272a00c53d49cdf13bd8b0754c0ee59ec3d14692f867350a06`.
These are historical calibration results, not an upstream-main versus PR-head
performance claim. The PR integrates the intervention onto newer upstream
code; its real-clock performance and quality require fresh measurement.

## Remaining acceptance

The automated reliability gate checks necessary conditions such as accepted
summaries and later memory use. It does not yet enforce a sustained compression
rate or bound the backlog trend in every session. A `reliability=true` field
alone is therefore insufficient to establish continuous progress or acceptance.

Freeze a reliable configuration using only eight-concurrent real-clock
calibration. Then run two paired repetitions per policy: eight held-out videos
at concurrency one and 64 at concurrency eight. Evaluate the complete common
prefix, and separately score service beyond baseline capacity and the latter
half of each session. Current-frame understanding and historical memory must
each retain at least 90% of baseline accuracy. Confidence intervals that remain
inconclusive within the fixed data limit must be reported as insufficient
evidence. Do not claim acceptance from the isolated decoding checks above.

Input audio history and prerecorded spoken-question acceptance have not been
validated by these video-plus-text calibration results. The checked-in harness
provides the real-clock entry points; see [README.md](README.md).
