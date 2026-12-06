# Datasets for Qwen3-Omni history-policy evaluation

The evaluation needs timestamped questions during a continuing video, including
questions about earlier observations and earlier answers. Use **StreamingBench
Real-Time Visual Understanding** as the main source and **Sequential Question
Answering (SQA)** as the dialogue-memory supplement. Preserve the earlier
VideoMemBench experiment as a separate regression check.

The workload uses 1 fps, a maximum image dimension of 448 pixels, asynchronous
summarization, and independent sessions at concurrency 1 and 8. Start with text
questions, then replay frozen spoken versions during real 600-second sessions.
At this resolution, compare accuracy and performance with `full_history` only on
the complete common prefix that fits its actual context and media limits. After
that boundary, report incremental-policy availability and correctness against
the reference answers separately. An unavailable baseline has no comparable
accuracy or latency measurement; it must not be assigned zero accuracy to
manufacture an improvement.

## Candidate comparison

| Dataset | Relevant evidence | Decision |
| --- | --- | --- |
| [StreamingBench](https://github.com/THUNLP-MT/StreamingBench/tree/89299232c4cc1cc3721951173c5f107b48cf6877) | Published question timestamps and multiple-choice answers; Real-Time covers present perception and past events; SQA contains references to earlier questions. | Main source plus memory supplement. |
| [OVO-Bench](https://github.com/JoeLeelyf/OVO-Bench/tree/c34093f9a072d93f9e1c6b923446dfba71f4528e) | Backward tracing includes EPM, ASI and HLD; current perception has six task categories. The relevant questions have a video path, query time, options and an answer index. | Useful additional memory regression; more expensive original-media preparation. |
| [StreamBench v0.3](https://huggingface.co/datasets/Barry-12138/StreamBench_v0.3/tree/739fbcbff02b3aaebaef1795c4be8b717777c749) | Its [official project](https://github.com/hmxiong/StreamChat) describes memory search and conversational tasks. File listing is public, but the annotation request returned HTTP 401 and the dataset is gated. | Keep as a future candidate; access was not established. |
| [VideoMemBench](https://github.com/Oliiveralien/VideoMemBench/tree/abe5d1c8229f81c419cc4fe712caf607e0577157) | The pinned [protocol](https://github.com/Oliiveralien/VideoMemBench/blob/abe5d1c8229f81c419cc4fe712caf607e0577157/docs/PROTOCOL.md) supplies 128 full-video frames at the first turn, then retains the model's own answers. Its questions do not identify when to ask during playback. | Retain the existing quality regression. Arbitrary ten-minute crops cannot reuse its answers without checking their evidence. |

Real-Time and SQA both support deterministic multiple-choice scoring, avoiding
an additional judge model during parameter selection. Their distinction is
useful: understanding a current frame and remembering which entity a previous
question referred to are different failure modes. This is a dataset choice,
not evidence that a particular history policy meets either quality threshold.

## Frozen sources and annotation inventory

The following revisions were read during the investigation. Pin both annotation
code and media, because they live in different repositories.

| Source | Revision |
| --- | --- |
| StreamingBench GitHub | `89299232c4cc1cc3721951173c5f107b48cf6877` |
| [StreamingBench media](https://huggingface.co/datasets/mjuicem/StreamingBench/tree/48872fa707124474ce4c5172ddc58efb8bc88058) | `48872fa707124474ce4c5172ddc58efb8bc88058` |
| OVO-Bench GitHub | `c34093f9a072d93f9e1c6b923446dfba71f4528e` |
| [OVO-Bench media](https://huggingface.co/datasets/JoeLeelyf/OVO-Bench/tree/fec29e3385747b5642d995370143ba92d2819bd2) | `fec29e3385747b5642d995370143ba92d2819bd2` |
| StreamBench v0.3 Hugging Face | `739fbcbff02b3aaebaef1795c4be8b717777c749` |
| VideoMemBench protocol | `abe5d1c8229f81c419cc4fe712caf607e0577157` |

Counts below come from reading the actual pinned annotations, rather than the
project overview's rounded dataset totals.

- [Real-Time stream annotations](https://raw.githubusercontent.com/THUNLP-MT/StreamingBench/89299232c4cc1cc3721951173c5f107b48cf6877/src/data/questions_real_stream.json):
  498 video records and 2,495 questions. Ability labels identify 1,493 working
  memory questions and 997 episodic memory questions; five have no ability label.
  There are 2,334 questions with query timestamps at or before 600 seconds.
- [SQA stream annotations](https://raw.githubusercontent.com/THUNLP-MT/StreamingBench/89299232c4cc1cc3721951173c5f107b48cf6877/src/data/questions_sqa_stream.json):
  50 video records and 250 questions, including 230 labelled episodic memory.
  There are 246 questions at or before 600 seconds.
- [OVO annotations](https://raw.githubusercontent.com/JoeLeelyf/OVO-Bench/c34093f9a072d93f9e1c6b923446dfba71f4528e/data/ovo_bench_new.json):
  1,468 backward/realtime multiple-choice questions across 512 source videos.
  The memory categories contain 297 EPM, 148 ASI and 186 HLD questions.

These counts include videos shorter than ten minutes. None of these annotation
inventories supplies a verified source-video duration. A late question timestamp
is a candidate-selection hint, not a replacement for media inspection.

## Frozen evaluation material

The frozen calibration cohort contains eight checked content groups, all with
at least 600 seconds of decodable video and 37questions in total. The formal
cohort contains 64 content groups, including 54 long videos and 248 questions:
105 current-visual,64 episodic-visual and 79conversational-memory questions.
The recorded durations below come from the downloaded media, not query times.

| Calibration source | Recorded video duration, seconds | Questions before 600 seconds |
| --- | ---: | ---: |
| real-234 | 614.360 | 5 |
| real-236 | 607.880 | 5 |
| real-237 | 629.000 | 5 |
| real-37 | 820.403 | 4 |
| sqa-12 | 654.560 | 5 |
| sqa-14 | 842.620 | 4 |
| sqa-15 | 833.620 | 4 |
| sqa-9 | 614.200 | 5 |

The manifests freeze the media, per-second frames, questions and source-group
identities. No overlap of at least 60 seconds was found among the 72 selected
content groups. Original-upload IDs are unavailable, so this is an observed
content-overlap audit rather than proof of independent original uploads.
Real-Time 37 replaces 16; the content mismatch and replacement evidence are
reported below. Movie-header probes are retained in the appendix for audit.

## Time ordering and scoring constraints

Use the annotated `time_stamp` to schedule StreamingBench questions. SQA's
separate `time` strings are not reliable evidence intervals: sample 17's first
question is scheduled at 36 seconds while its `time` string spans 60–120
seconds. Treat neither that interval nor `required_ability` as model input.
This discrepancy is directly visible in the [pinned SQA
annotation](https://raw.githubusercontent.com/THUNLP-MT/StreamingBench/89299232c4cc1cc3721951173c5f107b48cf6877/src/data/questions_sqa_stream.json).

SQA sample 7 is excluded from the candidate table despite its verified
772.080-second duration. Its five query timestamps are 404, 485, 556, 644 and
344 seconds in dialogue order. Sorting changes the meaning of references to
earlier questions. Reject this dialogue from an unmodified chronological
evaluation rather than silently rewriting it. Real-Time also contains 49
records with nonmonotonic question arrays; stable chronological ordering is
appropriate only after confirming that the questions are independent. This
implementation conservatively excludes all 49 rather than reordering them.
It also excludes SQA-41: its last question labels the third alternative `B`
again. SQA-14/15 contain the player name `A.Lebrun`, which must not be stripped
as if it were an option label. These are data-only checks performed before
formal model evaluation.

Replay each long source from its beginning through `[0, 600)`. Sample the
same 600 frames for both policies and retain only questions with query time
strictly below 600 seconds. Freeze the eligible question prefix as well as
image bytes; later frames must not enter an earlier question's prompt. Keep
the model's own previous answers for SQA and do not inject reference answers.
Do not omit an earlier SQA question while retaining a later dependent question.

Freeze a strict single-option parser before scoring. Report missing, ambiguous
or multiple-option answers as invalid. OVO's current [reference
scorer](https://raw.githubusercontent.com/JoeLeelyf/OVO-Bench/c34093f9a072d93f9e1c6b923446dfba71f4528e/utils/OVOBenchScore.py)
uses substring membership for its backward/realtime answer check, so strict
single-option parsing is an explicit local evaluation setting rather than an
identical reproduction of that scoring implementation.

## Media and spoken-question preparation

Official StreamingBench ZIP entries use `sample_N/video.mp4`; the annotation
path is renamed to `sample_N_real.mp4` or `sample_N_sqa.mp4` by the dataset's
[preparation workflow](https://raw.githubusercontent.com/THUNLP-MT/StreamingBench/89299232c4cc1cc3721951173c5f107b48cf6877/scripts/preprocess.sh).
The subset must remain part of the source identity because sample numbers
repeat across Real-Time and SQA. Ignore `__MACOSX/` and `.DS_Store` entries.

| Candidates | Official archive | Entry |
| --- | --- | --- |
| Real-Time 37 (calibration) | `Real-Time Visual Understanding_1-50.zip` | `sample_37/video.mp4` |
| Real-Time 234, 236, 237 | `Real-Time Visual Understanding_201-250.zip` | `sample_N/video.mp4` |
| Calibration SQA 9, 12, 14, 15 | `Sequential Question Answering_1-25.zip` | `sample_N/video.mp4` |

The two complete SQA ZIPs total approximately 13.33 GB. Their central
directories were readable with about 26 KiB of HTTP Range traffic; individual
selected entries can be downloaded and decompressed without transferring the
whole archive. The video entries use DEFLATE, so random access inside an MP4
requires either its uncompressed file or decompression from the entry's start.
Verify ZIP CRC, downloaded byte counts and a content hash, and preserve the
selected media revision and entry path in the manifest. These are preparation
requirements. The frozen cohorts above use complete downloads and full-prefix
decoding; the preliminary header probes alone do not establish integrity.

Although the stream annotations contain `audio_path`, the pinned GitHub tree
contains no WAV/MP3/FLAC/OGG assets, and the pinned Hugging Face file inventory
contains no question-audio package. The inspected SQA and Real-Time archives
contain videos and filesystem metadata, without question WAV files. Therefore
the presence of that field does not establish that official spoken questions
are available, or that they contain all answer options. The relevant official
inventories are the [GitHub tree](https://api.github.com/repos/THUNLP-MT/StreamingBench/git/trees/89299232c4cc1cc3721951173c5f107b48cf6877?recursive=1)
and [Hugging Face tree](https://huggingface.co/api/datasets/mjuicem/StreamingBench/tree/48872fa707124474ce4c5172ddc58efb8bc88058?recursive=true).

For the spoken-input phase, generate and freeze a local recording of the same
complete question and labelled options used by the text phase, then verify the
recording against that transcript. The source video's soundtrack is not a
spoken version of a benchmark question. Record this as a local speech adaptation
of the visual benchmark, and do not describe the resulting numbers as the
official benchmark's original speech-input results.

## Cohort status and remaining preparation

### Content identity audit

File hashes do not establish independent video content. The official archive
contains Real-Time 16 and 37 as different encodings of the same visible video:
their sizes/CRC32 are respectively 41,053,470/`aaa39554` and
312,369,197/`9697e8df`. Both cached files match their ZIP metadata. Comparing
the complete first 600 seconds at 1 fps after RGB16 downsampling gives RMSE
1.261/255 and temporal-change correlation 0.9994. Their different bytes are
not evidence of different sources.

Real-Time 16's questions at 327 and 481 seconds describe a ridged grill pan
and a patty with bacon, while the observed frames show a frying pan and a
grater. This pinned item is excluded rather than changing its questions or
answers. Real-Time 37 supplies the calibration working-memory video instead;
its 311-second chili/minced-meat question matches the observed frame. Earlier
preflight manifests and model outputs remain archived as superseded evidence.

The implementation checks the complete observed prefix for reencoded or
time-shifted overlap. Coarse frame matches propose integer-second offsets;
verification requires at least 60 matching seconds, RGB RMSE at most 6/255,
and temporal-change correlation at least 0.97. A static background by itself
does not merge unrelated moving scenes. Confirmed content groups stay in one
split, and bootstrap resampling uses the group identity. Existing valid formal
candidates retain their pre-model selection priority; excluded candidates are
replaced before any formal model outcomes exist.

The published [CSV](https://huggingface.co/datasets/mjuicem/StreamingBench/resolve/48872fa707124474ce4c5172ddc58efb8bc88058/StreamingBench/Real_Time_Visual_Understanding.csv),
JSON and [renaming script](https://raw.githubusercontent.com/THUNLP-MT/StreamingBench/89299232c4cc1cc3721951173c5f107b48cf6877/src/data/move_video.py)
do not provide original YouTube IDs, source URLs, match IDs or clip boundaries.
An audit of 100 AppleDouble metadata entries (Real-Time 1–50 and all SQA)
found no usable watch ID; the 26 cached SQA container tags supplied none either.
The [paper](https://arxiv.org/html/2411.03628v1#S3.SS2) describes YouTube
selection without publishing a sample-to-upload mapping. Thus report verified
**content groups**, not 64 proven independent original uploads. Non-overlapping
clips from one original upload and transformed/cropped copies can remain
undetected; identical players or teams do not justify merging samples.

The author also [confirms](https://github.com/THUNLP-MT/StreamingBench/issues/10#issuecomment-2720290667)
that the auxiliary `time` interval field can be ignored. Scheduling still uses
the published `time_stamp`; this does not establish every question's visual
evidence has been manually verified.

The frozen formal inventory contains **64 checked content groups, including
54 videos with at least 600 seconds of decoded coverage**: 48 Real-Time and
16 SQA cases. Its 248 questions comprise 105 current-visual, 64 episodic-visual
and 79 conversational-memory questions. The eight calibration groups are
disjoint under the content-overlap audit above. Media bytes, extracted frames,
timestamps, question order, option parser and sampling seed are fixed before
formal outcomes. A predetermined extension to at most 128 groups is used only
if paired accuracy uncertainty crosses the relative-loss threshold; records
from the original 64 groups must remain identical.

Full-prefix decoding and split membership are verified. The audit does not
manually establish every answer's visible evidence at 1 fps and 448 pixels;
the known media/question mismatch above is excluded with its evidence retained.
All 33 active spoken questions have also passed independent, unhinted ASR and
actual WAV timing checks before calibration. The cohort and recording checks
are detailed below. These preparation results do not establish a speedup,
a ten-minute stability pass, or a quality pass for the history policy. Formal
quality still requires paired content-group uncertainty estimates.

## Appendix: movie-header probes

These preliminary probes include Real-Time 16, which was subsequently excluded for
a verified media/question mismatch. The selected calibration source is 37.

The investigation checked the actual MP4 movie-header duration in a subset of
the official media. These **11 candidates** have verified durations of at least
600 seconds and usable question ordering. They are an initial inventory, not a
frozen formal evaluation split.

| Subset | Sample | Actual duration, seconds | Questions before 600 seconds |
| --- | --- | ---: | ---: |
| Real-Time | 16 | 820.407 | 3 |
| Real-Time | 234 | 614.440 | 5 |
| Real-Time | 236 | 607.984 | 5 |
| Real-Time | 237 | 629.076 | 5 |
| SQA | 9 | 614.253 | 5 |
| SQA | 12 | 654.655 | 5 |
| SQA | 14 | 842.640 | 4 |
| SQA | 15 | 833.713 | 4 |
| SQA | 16 | 720.660 | 4 |
| SQA | 17 | 605.704 | 5 |
| SQA | 18 | 651.076 | 5 |

Real-Time sample 16 is labelled working memory; samples 234, 236 and 237 are
labelled episodic memory. The latter three source files are approximately
21.0 MB, 19.2 MB and 19.8 MB respectively, making them convenient initial
transport and summarization probes.

Duration evidence was obtained by reading the official ZIP64 central directory
using HTTP Range requests, locating each MP4's local file header, and inflating
only a small prefix of that entry. Where the movie header was present, duration
was calculated as `mvhd.duration / mvhd.timescale`. This inspects the media
itself; it does not infer length from the questions. The sources are the
[Real-Time 1–50 archive](https://huggingface.co/datasets/mjuicem/StreamingBench/blob/48872fa707124474ce4c5172ddc58efb8bc88058/Real-Time%20Visual%20Understanding_1-50.zip),
[Real-Time 201–250 archive](https://huggingface.co/datasets/mjuicem/StreamingBench/blob/48872fa707124474ce4c5172ddc58efb8bc88058/Real-Time%20Visual%20Understanding_201-250.zip),
and [SQA 1–25 archive](https://huggingface.co/datasets/mjuicem/StreamingBench/blob/48872fa707124474ce4c5172ddc58efb8bc88058/Sequential%20Question%20Answering_1-25.zip).

The header probe covered all 50 SQA videos and 100 Real-Time videos from those
two Real-Time archives, reading 16 KiB of compressed data per video. It recovered
18 SQA durations and nine Real-Time durations. A missing header in that prefix
means **duration unknown**, not a short or corrupt video. Full-file integrity,
decodability and frame coverage still require download verification and
`ffprobe` before a candidate enters the experiment manifest.

## Spoken timing qualification

The spoken adaptation retains complete conversations and requires at least
60 seconds between annotated questions when selecting its fixed real-time
cohort. The actual synthesized WAV intervals are then checked for overlap:
their end is the original query timestamp, and their start subtracts the
recording duration. First-question pre-roll before video zero is supported.
This qualification uses timestamps and recording lengths, before calibration,
rather than model outcomes.

Real-Time194 has questions at15 and18 seconds; its second full spoken question
lasts11.299375 seconds. Those input recordings cannot occupy one audio stream
at their original times. Real-Time198 also has a3-second pair. Both remain
eligible for the text-based formal replay and are excluded from spoken-cohort
selection. The next eligible episodic source in the frozen ordering is
Real-Time353, whose four questions are182seconds apart or more. It replaces194;
the eight-source spoken cohort still contains33questions, with every SQA turn
preserved. The formal64source manifest is unchanged. Recordings and rejected
attempts from the earlier spoken cohort remain available for audit.

The frozen spoken cohort contains SQA17 and18 plus Real-Time116,121,150,255,
324 and353. All33 active recordings passed the independent unhinted Qwen3-ASR
1.7B content check and actual mono16kHz PCM16 WAV interval check. The minimum
space from one question's annotated end to the next recording's start is
89.2735seconds. This space is an input-feasibility check; measured responses
must still finish on time during the real-clock acceptance runs. The four new
Real-Time353 recordings each have zero word error against their frozen spoken
transcripts. Question WAVs, transcripts, ASR outputs and manifest hashes are
retained; inactive recordings are not counted as accepted test questions.
