# Qwen3-Omni causal video history experiments

This benchmark compares `full_history` with asynchronous `incremental` memory
using frozen StreamingBench Real-Time and SQA conversations. All tuning uses
eight concurrent sessions. Final testing uses eight held-out videos at
concurrency 1 and 64 at concurrency 8. The streaming workload is 1 fps,
at most 448 pixels on the longest side, and up to 600 seconds per video.

See [VALIDATION.md](VALIDATION.md) for recorded failures, the visual-summary
repetition intervention, calibration results and the remaining acceptance gaps.

All tuning, warmup and acceptance runs now use **real wall-clock delivery**:
one frame per source second, with questions at their annotated times. Frames
continue while an answer or summary is running. A 503-second timestamp is
reached after approximately 503 wall-clock seconds. Fast replay is retained
only for reproducing older archived attempts and is rejected by the experiment
controller. Its measurements cannot be reused as real-clock results.

The benchmark sends images and questions through the public `DuplexClient`.
The Qwen plugin owns selection and summaries; the Session runner owns private
requests and their cancellation. The benchmark observes those operations but
does not wait for summaries before submitting another question. Model weights,
deployment limits, generation settings and cache settings are identical between
the paired policies.

## Data and source boundaries

Read [DATASET_RESEARCH.md](DATASET_RESEARCH.md) for the candidate comparison,
pinned GitHub/Hugging Face revisions, media layout and annotation caveats.
No reference answers, task labels or dependency labels are sent to the model.

`data.py` downloads only selected ZIP members using HTTP ranges, verifies their
size and CRC, checks media duration with `ffprobe`, and decodes the observed
prefix with FFmpeg. Each second contributes its first decoded frame; its actual
source timestamp, JPEG SHA-256 and source-video SHA-256 are frozen. A question
cannot receive a frame whose timestamp is later than the question.

Eight fixed long videos form the calibration cohort. The formal cohort uses
64 disjoint source videos and must contain at least 32 verified long videos.
Nonmonotonic dialogues are excluded and recorded, rather than silently changing
cross-question references. Inconsistent option labels also exclude a source;
initials such as `A.Lebrun` remain part of the option text. A source with corrupt
decoding or missing seconds is recorded with media/log hashes and replaced by
the next candidate in the fixed order. Network failures stop preparation rather
than changing membership.

The single-session final subset is the fixed eight-video spoken cohort drawn
from those 64 held-out videos. Selection is frozen before tuning and does not
use candidate scores. Calibration videos are never used as the final subset.
The automatic experiment does not expand to 128 videos; uncertain accuracy
intervals remain insufficient evidence within the requested eight/64 limits.

Content identity is checked separately from file SHA-256: original encodings
can have different bytes. The complete observed prefix is fingerprinted at
1 fps to find reencoded or time-shifted overlaps of at least 60 seconds, using
both pixel distance and temporal changes. Confirmed groups cannot cross the
split. `candidate-order.json` freezes replacement order before model scoring.
Real-Time 16 is excluded for verified media/question mismatch and replaced by
37 in calibration. The release has no original-upload ID mapping, so reports
refer to checked content groups and state the remaining provenance limitation.

Prepare data on CPU, outside GPU reservations:

```bash
uv run --no-sync python -m benchmarks.qwen3_omni.history_policy.data \
  --output /tmp/qwen-history-data --stage calibration
uv run --no-sync python -m benchmarks.qwen3_omni.history_policy.data \
  --output /tmp/qwen-history-data --stage formal
```

Keep the resulting media and frame cache. Decoder versions can change JPEGs;
paired runs share the same frozen bytes rather than regenerating each policy's
input. Re-running preparation validates existing hashes. It refuses to replace
a different frozen cohort at the same manifest path.

## Execute

Use the checkout's uv environment. On the shared development host, inspect
`gpu status` and use `gpu run`; do not nest a second reservation inside an
existing one. A single-GPU exploratory topology is available with `--gpus 1`,
but results from different topologies must remain separate. Formal comparisons
use the same topology for both policies.

Generate a deployment without loading a model:

```bash
uv run --no-sync python -m benchmarks.qwen3_omni.history_policy.experiment \
  --data-root /tmp/qwen-history-data --output /tmp/qwen-history-preview
```

Validate all calibration videos' first text/audio responses:

```bash
gpu --booking-protection-window 45m run --gpus 2 --nonblock --timeout 45m --note 'history smoke' -- \
  uv run --no-sync python -m benchmarks.qwen3_omni.history_policy.experiment \
  --data-root /tmp/qwen-history-data --output /tmp/qwen-history-smoke \
  --phase smoke --execute
```

Run calibration, then formal acceptance and the speech sessions:

```bash
gpu --booking-protection-window 12h run --gpus 2 --nonblock --timeout 12h --note 'history tuning' -- \
  uv run --no-sync python -m benchmarks.qwen3_omni.history_policy.experiment \
  --data-root /tmp/qwen-history-data --output /tmp/qwen-history-results \
  --phase tune --execute
gpu --booking-protection-window 12h run --gpus 2 --nonblock --timeout 12h --note 'history formal' -- \
  uv run --no-sync python -m benchmarks.qwen3_omni.history_policy.experiment \
  --data-root /tmp/qwen-history-data --output /tmp/qwen-history-results \
  --phase formal --execute
gpu --booking-protection-window 4h run --gpus 2 --nonblock --timeout 4h --note 'history realtime' -- \
  uv run --no-sync python -m benchmarks.qwen3_omni.history_policy.experiment \
  --data-root /tmp/qwen-history-data --output /tmp/qwen-history-results \
  --phase realtime --execute
```

The default model is the pinned local Qwen3-Omni snapshot used by the previous
experiments. Override `--model` for another checkout of those weights and record
its revision. All subprocesses inherit the scheduler's logical device mapping.
The service is loopback-only. `observation/sitecustomize.py` is enabled only in
these serving processes by `QWEN_HISTORY_OBSERVATION_DIR`; it adds no production
endpoint and does not control the background work.

To test the fixed visual configuration without a parameter grid:

```bash
gpu --booking-protection-window 3h run --gpus 2 --wait 30m --timeout 3h \
  --note 'qwen history visual100 fixed C8' -- \
  uv run --no-sync python -m benchmarks.qwen3_omni.history_policy.experiment \
  --data-root /tmp/qwen-history-data --output /tmp/qwen-history-visual100 \
  --phase fixed --summary-token-limits 4096 --summary-target-tokens 768 \
  --summary-during-audio --execute
```

This configuration sets `visual_chunk_images=100` and an independent
`visual_summary_tokens=4096`. Original-frame summaries and visual-note merges
use `visual_summary_repetition_penalty=1.05`; 1.0 retains the unpenalized
comparison setting. This parameter does not affect dialogue or foreground sampling.
Both visual compression paths
have no token-length target in their prompts. Dialogue/audio summaries retain
their separate `summary_tokens` hard limit and `summary_target_tokens` goal.
The fixed phase measures a capacity probe, a fresh matched-prefix baseline,
the matched-prefix candidate, and a full 600-second candidate, all at C8.
It records `fixed-results.json` and `FIXED_COMPARISON.zh.md`, including failed
quality or reliability checks. Visual batches are independent of `chunk_tokens`,
which limits dialogue/audio compression inputs. Actual visual batches may be
smaller than 100 because fewer frames are eligible, the image-count limit is
lower, or the prompt plus reserved visual output exceeds model capacity.

An optional calibration variant sets `history_summary_during_audio: true` in
its options. The deployment renderer places this in server `model_custom_options`,
separately from history limits. It permits private stage-0 work after the bound
foreground Thinker request finishes, while the same response still emits audio.
The option defaults to false; new questions retain their existing priority.
Pass `--summary-during-audio` to `experiment --phase tune` to scan with this
scheduling variant. Its value is saved with the selected options and replayed
by the formal and real-time phases. The initial batch screen retains two
reliable combinations; the strict precision screen follows the recent-window
sweep, before retention and complete-horizon selection.
Source freezing includes the generic auxiliary policy, memory runtime and runner
as well as the Qwen implementation. A scheduling change therefore requires a
new output root and new paired measurements.

Completed attempts can be resumed only with unchanged implementation hashes.
Partial and failed attempts remain intact. A source change requires a new
experiment output root; do not reuse successful runs from an older compressor.
Calibration output is a candidate configuration, not proof of formal acceptance.
Prefix finalists must additionally complete the entire causal 600-second
calibration replay at concurrency 8 before their parameters are frozen.
The capacity probe, reference, batch screen, recent-window sweep and retention
selection all use concurrency 8. Single-session results cannot select or
retune a candidate; they are collected only after parameters are frozen.
Missing answers, repeated truncation of the same source (including different
generated texts), and unsummarized messages removed while fitting a foreground
prompt fail reliability. Full replay QPS has no ratio to the shorter baseline.
The previous shared-limit scan compared `--summary-token-limits 2048 4096`, fixing
`--summary-target-tokens 768`, `chunk_tokens=3328` and eight images per batch.
Real-clock 1024-token runs failed reliability across all four prior batch
configurations. The two larger hard limits are tested first, before scanning
recent windows and merge groups. Generation and storage both use the hard
limit in those archived experiments; outputs are never clipped to 1024 tokens. The optional dialogue target changes
only the prompt's requested length. Unset production targets retain the
original 75% behavior. Length-truncated output remains rejected and cannot
advance coverage.

The first real-clock higher-limit screen completed both configurations but
still rejected 20 and four truncated attempts at 2048 and 4096 respectively.
The remaining 4096-token failures repeatedly enumerated attributes and nested
fields. The built-in visual prompt now requests concise chronological event
notes for both image batches and note consolidation, preserving interactions
and source ranges. New measurements are required; this prompt change is not
treated as proof that reliability or accuracy improved.

Exact image-only token counts use the native image processor's patch geometry
and the same expanded text, avoiding a duplicate pixel-feature extraction in
history preparation. Audio and unsupported processor settings use the complete
native processor. This changes preparation cost; serving improvements still
require paired measurements with the frozen implementation.

While a Qwen summary task runs, camera admission retains the original Session
items without rebuilding the derived history view for each observation. Fresh
history is still bound before foreground preparation and private source checks;
edited or deleted evidence invalidates a pending result. Other plugins retain
their default per-event auxiliary policy refresh. This reduces reception work;
its end-to-end effect must be measured with fresh paired baselines.
Observer snapshots describe that derived view. `pending_frames` counts its
admitted visual pool, not every uncompressed Session frame; the observer's
first-seen age begins when the derived view discovers a source. Continuous
progress audits must join client `frame_accepted` timestamps with prepared and
covered sources to measure actual outstanding input and waiting time, especially
while policy refresh is deferred. A successful summary alone does not establish
that compression keeps pace with input or protects the hard context margin.

## Comparison and acceptance

`pipeline.py` runs preparation and orchestration on CPU, then acquires GPUs
through `gpu run` for each cohort of at most eight videos. Larger formal sets
are split into immutable cohorts and aggregated without including gaps between
allocations in answer-processing throughput. This keeps an eight-video serial
run near 80 minutes and an eight-concurrent run near ten minutes. Formal
concurrency 1 is limited to eight held-out videos, and concurrency 8 to 64.
Final acceptance uses two paired repeats by default (`--final-repeats 2`),
alternating baseline/candidate order without increasing the video inventory. The
immutable `evaluation-plan.json` records these limits. It stops on unavailable
GPUs or a failed phase; it does not
queue indefinitely or replace failed attempts. Each GPU wait is bounded to
30 minutes by default (`--gpu-wait`). Invoke it outside `gpu run`:

```bash
uv run --no-sync python -m benchmarks.qwen3_omni.history_policy.pipeline \
  --data-root /tmp/qwen-history-data --output /tmp/qwen-history-results --execute
```

Omit `--execute` to write the phase inventory without downloading or loading a
model. The per-phase commands above remain available for diagnosis.
Pass `--legacy-fixture /path/to/captured/manifest.json` to run the seven archived
failed summary materials before tuning. The fixture preserves the captured
quoted text and checksummed normalized images. The original 512-token prompt
is replayed once; the current compressor runs each hard limit three times.
This isolated generation regression does not contribute video accuracy or
streaming throughput. Final acceptance requires its result for the chosen
summary limit; missing legacy evidence cannot pass silently.
Hard limits that repeatedly truncate these fixed materials are eliminated
before live parameter trials. Every excluded parameter combination and its
evidence hash are recorded in `legacy-excluded-configurations.json`.

The baseline capacity runs freeze a common question prefix before formal
measurement. Both policies then receive the same prefix, including their own
earlier answers. A video whose first question already exceeds capacity is
explicitly marked noncomparable; its baseline is not assigned zero accuracy
to manufacture an improvement. Other baseline errors invalidate preparation.

Real-clock runs advance frames by source time and pace frozen spoken input at
its sampling rate. Their fixed question count divided by 600 seconds is not a
throughput speedup measurement. Reported processing QPS divides completed QA
by the union of question-ready-to-answer-complete intervals. Overlapping
concurrent intervals are merged; failed attempts in the compared prefix enter
the denominator. This describes processing efficiency at the fixed offered
load, not saturated capacity. Complete session wall time, admission and teardown
remain separately available in `cohort.json`. Engine-expanded input token
counts are recorded for both policies and joined per question, so actual input
reduction accompanies accuracy and latency instead of being inferred from a
configuration name. The initial pilot compares the full real-clock streams;
formal performance comparisons use the identical frozen common prefix.
At most four image admissions are outstanding at a time in both policies;
the client drains their public acknowledgements before using more credits.
Real-time acceptance requires all 600 frames acknowledged and maximum send and
admission lateness no greater than one frame period (one second). Prompt
snapshots are audited for future frames at each question.

The speech recordings contain the complete question and labelled alternatives.
They are generated locally and checked with unhinted Qwen3-ASR inference before
use. Acceptance requires overall word error rate at most 0.15, exact ordered
recognition of labelled alternatives, and matching numeric/temporal cues. The
benchmark does not assume annotation `audio_path` files were published.
This is a local spoken adaptation of a visual benchmark. Audio input uses
explicit commit, without adding VAD behavior to this history experiment.
Unclear recordings are retried with explicit option labels and literal spelling
of names, identifiers and action verbs. The rendering uses
[eSpeak SSML](https://github.com/espeak-ng/espeak-ng/blob/master/docs/markup.md)
and, if required, the
[phonetic alphabet](https://www.nato.int/en/about-us/nato-history/history-by-theme/symbols-of-nato/nato-phonetic-alphabet).
Only equivalent letter spelling, explicit label markers and British number
conjunctions are normalized for ASR comparison. Different names, letters,
digits, negation or time cues still fail; inflected verbs are not treated as
identical words. Every rendering script, WAV hash and rejected audit is retained.

Two paired formal measurements cover each concurrency level by default.
Baseline capacity probes use the same fixed eight/64-video cohorts and are
reported separately from the paired measurements. Report first-text,
first-audio and complete-response P50/P95, effective completed-response QPS,
output length, resources, cancellations and accepted/rejected summaries.
Reference and candidate questions remain in the quality denominator even when
the candidate fails to answer. Accuracy ratios are reported separately for
current visual, episodic visual and conversational memory, with paired
video-level bootstrap confidence intervals. Repeated trials of one video do
not become independent source videos.

If an interval is missing or crosses the 0.90 threshold, report insufficient
precision evidence. Do not automatically add videos or repetitions. A single
measurement has no repeat-to-repeat standard deviation; the report does not
invent one. The video-level paired interval remains available.

The spoken real-time check reuses those eight held-out long videos with
questions in the last minute. One fixed session and the complete eight-session
cohort repeat twice by default, yielding 18 ten-minute candidate sessions.
These checks introduce no additional source
videos beyond the final eight/64 inventory. Full-history reference
sessions cover their executable prefixes. Post-window quality is reported
against the dataset answers separately from the relative precision gate.

```bash
uv run --no-sync python -m benchmarks.qwen3_omni.history_policy.report \
  /tmp/qwen-history-results
```

`acceptance.json` and `REPORT.zh.md` distinguish passed, failed and unfinished
work. Preparation counts are not actual inference-token consumption. Completed
private requests' token usage is reported separately from cancellations, whose
unsettled token cost is unknown. RSS sums may include shared pages and the
Session's original records are retained, so this experiment does not establish
constant total session memory.

The spoken real-time adaptation selects whole videos whose annotated questions
are at least 60 seconds apart. After independent ASR checks, actual WAV
intervals ending at each question timestamp must not overlap in the single
input audio stream. A first recording may start before video time zero; that
pre-roll is recorded separately. Videos with dense question pairs remain in
the text-based formal cohort; they are replaced in the spoken cohort before
calibration, without deleting or reordering a dependent SQA turn.

The CPU pipeline entry performs speech qualification before loading tuning
candidates. It uses a one-GPU ASR phase only when the verified cache is absent,
freezes the active WAV manifest before tuning, and checks that checksum again
before real-time acceptance. Forward the experimental scheduler option with
the same flag:

    uv run --no-sync python -m benchmarks.qwen3_omni.history_policy.pipeline       --data-root /tmp/qwen-history-data --output /tmp/qwen-history-results       --summary-during-audio --execute

Run this entry outside a GPU reservation; it schedules each model phase itself.
