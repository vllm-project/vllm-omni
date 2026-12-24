---
title: Input, Output, and Modality Contracts
kind: module
status: draft
architecture_state: current
owners:
  - "@Sy0307"
  - "@amy-why-3459"
  - "@Gaohan123"
  - "@alex-jw-brooks"
document_stewards:
  - "@hsliuustc0106"
  - "@Gaohan123"
  - "@david6666666"
required_reviewers:
  - "@tzhouam"
  - "@linyueqian"
  - "@david6666666"
  - "@yenuo26"
  - "@NickCao"
primary_code_paths:
  - vllm_omni/inputs/**
  - vllm_omni/outputs/**
  - vllm_omni/request.py
  - vllm_omni/data_entry_keys.py
  - vllm_omni/engine/messages.py
  - vllm_omni/engine/serialization.py
related_code_paths:
  - vllm_omni/model_executor/stage_input_processors/**
  - vllm_omni/core/sched/**
  - vllm_omni/distributed/omni_connectors/**
  - vllm_omni/worker/scheduling_metadata_adapter.py
  - vllm_omni/diffusion/request.py
  - vllm_omni/diffusion/worker/request_batch.py
  - vllm_omni/errors.py
depends_on:
  - error_contracts.md
validation_paths:
  - tests/inputs/**
  - tests/entrypoints/openai_api/test_qwen3_tts_websocket.py
  - tests/entrypoints/openai_api/test_serving_speech_stream.py
  - tests/model_executor/stage_input_processors/test_streaming_text_commitment.py
  - tests/engine/test_data_entry_keys.py
  - tests/engine/test_omni_request.py
  - tests/engine/test_omni_request_output.py
  - tests/engine/test_ar_routed_experts_output.py
  - tests/engine/test_multimodal_accumulation.py
  - tests/engine/test_output_modality.py
  - tests/engine/test_output_processor.py
  - tests/engine/test_wire_multimodal_output.py
  - tests/utils/test_mm_outputs.py
  - tests/utils/test_mm_outputs_partition.py
  - tests/diffusion/test_diffusion_output_metadata.py
  - tests/core/sched/test_omni_scheduling_coordinator.py
  - tests/worker/test_omni_connector_mixin.py
  - tests/worker/test_scheduling_metadata_adapter.py
upstream_refs:
  - vllm.inputs/**
  - vllm.outputs/**
  - vllm.v1.request.Request
  - vllm.v1.engine.EngineCoreRequest
  - vllm.v1.engine.EngineCoreOutput
  - vllm.v1.engine.output_processor.OutputProcessor
invariant_namespace: IO-INV
last_reviewed: 2026-08-07
last_verified_commit: 3d7fc3b9ba3cac88d579d4dc35b78b0b641675fc
---

# Input, output, and modality contracts

These contracts define the data that may cross entrypoint, orchestration,
stage, connector, and model boundaries.

## Contract status

This document is a draft description of the current request, message,
serialization, modality, accumulation, and output types. It does not assign
semantic error ownership to the wire schema.

## Ownership boundary

This document owns request identity, prompt/input types, modality keys and
metadata, queue and wire message schemas, serialization, output types,
accumulation, completion semantics, and compatibility shims.

It does not own route-specific validation or rendering, model-specific
interpretation, connector transport mechanics, scheduling policy, or semantic
error classification. The `ErrorMessage` schema belongs here; the meaning and
public rendering of its error fields belong to `error_contracts.md`.

## Current audio decoding compatibility

Omni retains soundfile-first automatic audio decoding when using vLLM 0.34.
Decoder rounding can affect BF16 model inputs and generated responses.
Missing soundfile dependencies and unsupported formats fall back to upstream
decoders; explicit backend selections keep upstream behavior. Encoded-size,
duration and decoded-memory limits remain enforced by upstream media helpers,
and recognized-format corruption errors propagate. Tests in
`tests/inputs/test_audio_decode.py` cover these compatibility boundaries.

## Chat output waveform layout

Chat audio producers use one-dimensional mono waveforms or channels-first
`(channels, frames)` waveforms by default, with optional leading singleton
batch axes. The serving boundary also accepts an explicit
`multimodal_output["audio_layout"]` of `"channels_last"` for `(frames, channels)`
input. A shape such as `(2, 1)` is ambiguous without this metadata: by default
it means one stereo frame; with `"channels_last"` it means two mono frames.
The layout must stay consistent across a choice's chunks. Audio chunk lists
received by chat serving concatenate along their declared frame axis.
Upstream waveform accumulation continues to use channels-first, with time on
the last axis.

Chat serving passes the declared layout to `CreateAudio`, whose encoder
normalizes to channels-last before producing PCM and `audio_metadata`. The
first nonempty streamed WAV chunk for each choice writes its only header from
that metadata; later chunks contain PCM only. Other `CreateAudio` callers
without an explicit layout retain the existing compatibility behavior.

## Temporary video decoding compatibility

With vLLM 0.33.0, 0.34.0rc3 and 0.34.0, Omni reuses one OpenCV capture for
metadata and frame extraction within each synchronous video decode. The upstream decoder still
owns frame counting, sampling, recovery, and output metadata. The reuse context
is reset on completion or error and is isolated between concurrent calls.
Standalone metadata reads open their own capture.

`vllm_omni/inputs/video.py` only installs this workaround for these versions
(including local build suffixes), and skips builds exposing the upstream optional `cap`
argument from [vllm#66466](https://github.com/vllm-project/vllm/pull/66466).
`tests/inputs/test_video_decode.py` checks frame and metadata parity, and fails
when either CUDA/CI Docker version pin changes or the native decoder stops
opening two captures. The dependency update must review and remove this shim
once the upstream fix is included; extending the version guard requires
reproducing the regression on the new dependency. Runtime deactivation is
automatic, but deleting the shim and its retirement checks requires a PR.

## Runner scheduling metadata

`SchedulingMetadataUpdate`, carried by
`OmniConnectorOutput.request_metadata`, is the internal typed contract from a
Model Runner to its Scheduler. The full payload remains in the Model Runner's
local cache.

| Field | Meaning |
| --- | --- |
| `prompt_token_ids` | Replace the prompt token IDs and reset prompt-computation state. |
| `resize_prompt_to` | Resize a prompt that has not started decoding and reset prompt-computation state. |
| `input_terminal` | Mark terminal input for the coordinator to consume when the request is scheduled. |

A runner-side `SchedulingMetadataAdapter` owns model-specific lookup and
normalization and produces the prompt updates; runner transport adds the
terminal-input signal. Configured adapters apply to non-async full-payload
receive. Native MRV2 async receive uses the built-in adapter and the same
typed updates; other async-chunk paths remain owned by
`OmniChunkTransferAdapter`.

## Candidate invariants

These identifiers are proposals while the document is `draft`.

### IO-INV-001: Boundary data has an explicit modality

**Rule:** Data crossing a module or stage boundary MUST identify its modality
and use the corresponding validated contract.

### IO-INV-100: Request identity is stable

**Rule:** Request identity MUST be preserved across conversions, stages,
streaming updates, cancellation, and errors.

### IO-INV-101: Completion is explicit

**Rule:** Producers MUST distinguish partial updates from the terminal update
for every output modality.

For AR text generation with routed-expert capture enabled, the output processor
accumulates each request's accepted routing rows from `EngineCoreOutput`.
It exposes the complete array on the terminal `CompletionOutput.routed_experts`
for `FINAL_ONLY`, `CUMULATIVE` and `DELTA`. Stage wrapping preserves this
field on each completion in `OmniRequestOutput.outputs`. The
[routed experts guide](../../user_guide/routed_experts.md) defines the token
positions for replay.

### IO-INV-102: Streaming TTS text commitment is irreversible

**Rule:** A streaming TTS input processor MUST keep a suffix pending while a
continuation recognized by the selected readiness policy can change its
reading. Once source text is released to a TTS request, it MUST NOT be revised,
removed, or released a second time.

The model-independent deterministic policy lives in
`vllm_omni/model_executor/stage_input_processors/streaming_text_commitment.py`.
It returns raw source spans and boundary metadata only. It does not accept or
invoke a text-normalization callback, and it does not claim that a span has
already been normalized. Each independently submitted TTS request retains
ownership of model-specific tokenization and normalization.

The M1 policy is `zh_en_special_v1`. It is a finite, conservative recognizer
for Chinese and English special-text patterns such as ASCII/full-width numbers,
common units, symbols, and unfinished ASCII words or abbreviations. Its
invariants are:

- committed source plus the pending suffix is a lossless partition of all
  source received so far;
- only a suffix may remain pending, and the committed prefix grows
  monotonically;
- committed source is independent of transport packet seams;
- a consecutive strong-terminator run creates one boundary only after its end
  is confirmed by following non-terminator input or end-of-input; and
- a policy boundary ends the raw segment assembled since the preceding
  boundary so it can be submitted as an independent, immutable request. It is
  not a general sentence-boundary or prosody prediction.

`zh_en_special_v1` provides readiness for the patterns it recognizes, not
general semantic correctness. Text outside its finite tables can be committed
immediately even if a human reader would prefer more context, while a
recognized prefix can be delayed conservatively. It is not a tokenizer,
language detector, comprehensive TN system, pronunciation model, or acoustic
continuity mechanism. Expanding its languages or pattern tables requires a new
or explicitly versioned policy contract rather than silently changing the
meaning of `zh_en_special_v1`.

#### Scanner states and recognition rules

The scanner has an explicit transition table, `_SCAN_TRANSITIONS`. Each feed
starts in `SCAN` on the previous pending suffix plus the new packet. This
replay is transactional: a failed scan publishes no new spans. Recognizers
return an end offset and readiness; they do not normalize or submit text.

| State | Event / condition | Next state and action |
| --- | --- | --- |
| SCAN | Natural character | NATURAL: scan up to the next atom start |
| SCAN | ASCII/full-width letter | LEXICAL: recognize a word or dotted atom |
| SCAN | Digit, leading symbol, or leading decimal | SPECIAL: recognize numeric/symbol/unit text |
| SCAN | No remaining source | DONE |
| NATURAL | Confirmed source | SCAN: emit natural spans and maximal terminator boundaries |
| NATURAL | Trailing terminator run or ambiguous decimal point | HOLD: retain that suffix |
| LEXICAL / SPECIAL | Atom ends before the frontier, or explicit EOF | READY |
| LEXICAL / SPECIAL | Atom can continue beyond the packet frontier | HOLD: retain the entire raw atom |
| READY | Emit candidate once | SCAN: advance to the candidate end |

The finite `zh_en_special_v1` recognizer rules are:

| Class | Continuations recognized | Release / hold rule |
| --- | --- | --- |
| Lexical | Alphanumerics, superscripts, internal `.@'_+-`, dotted abbreviations such as `e.g.` | Hold a trailing word or ambiguous connector; a dotted abbreviation's last dot belongs to the atom |
| Numeric / symbol | Digits, ASCII letters, operators, currency and percentage symbols, keycaps | Hold the complete expression at a packet frontier; VS16 may precede a keycap in another packet |
| Decimal / separator | `.`, `．`, comma and colon followed by alphanumerics | Hold ambiguous trailing punctuation; a leading decimal remains atomic, except inside an ASCII repeated-dot run |
| Unit | Explicit `_CJK_UNITS` and `_ASCII_UNITS` token tables, case-insensitive longest-complete matching | Hold a unit prefix at the frontier; backtrack to the last complete match on mismatch |
| Unit spacing | Spaces or tabs between numeric source and a unit | Hold unresolved lookahead; never cross a newline, including CRLF |
| Natural boundary | `. ! ? 。 ！ ？ …` and newline | Coalesce adjacent terminators; hold the frontier run until more input or EOF |

The recognizers remain finite rule-based scanners. A future WFST recognizer
can provide atom-end/readiness decisions at the same boundary, but this FSM
does not claim weighted normalization or a general TN grammar.

### IO-INV-103: Streaming TTS input completion flushes pending text

**Rule:** End-of-input MUST explicitly close the commitment policy and release
the remaining raw suffix exactly once, even when no ordinary policy boundary
was observed. A transport update arriving after completion MUST be rejected.
If the pending suffix exceeds its configured safety limit, the utterance MUST
fail instead of releasing text whose reading is still unresolved.

M1 applies backpressure with a bounded queue in front of independent TTS
requests. An independent segment producer MUST wait when that queue is full,
while transport reception MUST remain available for control frames. Committed
segments may be staged ahead of that producer in source order; their memory is
bounded by the utterance character limit. The producer MUST NOT drop, merge,
reorder, or speculatively release spans to make space. A segment failure fails
the current utterance, prevents later queued segments from starting, and
reports the terminal request error. Client disconnect and `session.close`
cancel active work and discard unsubmitted text. `session.done` denotes an
explicit end-of-input boundary, not successful synthesis: it is emitted after
EOF also for a failed utterance, but not after disconnect or `session.close`
cancellation.

The transport idle budget MUST NOT cancel queued or in-flight committed
synthesis. Generation time pauses that budget, and a fresh idle window starts
when all pre-EOF committed work settles. The idle budget still applies while
only unresolved text remains, after `session.done`, and whenever no committed
work is ready or in flight.

The public WebSocket default remains whole-utterance `buffered` mode. M1
`commitment` mode is limited to Qwen3-TTS with an explicitly configured
`Chinese` or `English` language. Every ready segment is a new, independent
one-shot TTS request; model, scheduler, connector, Talker, and Code2Wav state is
not inherited across segment boundaries.

Adapters declare `TextCommitmentCapabilities`: profile, languages, independent
segment behavior, context preservation, audio streaming, word timestamps, and
failed-segment retries. The M1 handler validates the declared contract and
rejects unsupported combinations. In particular, a stateful adapter cannot be
silently run through the independent-request path. Word timestamps also require
the deployment's forced aligner. `split_granularity` must be `none` when using
commitment; the separate linguistic splitter remains available in buffered mode.

The transport consumes the `StreamingTextFrontend` protocol: synchronous
`feed(text)` and `finish()` return ordered, irreversible synthesis segments.
Each frontend owns commitment scanning and segment assembly; the handler only
stages those segments and manages transport, bounded queues, cancellation, and
generation. A `ValueError` fails the utterance without submitting any output
from that call. EOF flushes the frontend once; cancellation discards its state.

`TextCommitmentCapabilities.profile` selects a factory through
`get_streaming_text_frontend_factory`. The factory receives the session language
and pending-character limit and creates fresh state per utterance. Register a
new versioned profile with `register_streaming_text_frontend` at startup, then
advertise that profile and its supported behavior on the adapter. Unknown and
duplicate profiles are rejected. The built-in `zh_en_special_v1` factory wraps
the existing raw-source policy in `CommitmentTextFrontend`; a future TN/CAPS
composition can implement the same protocol without changing the WebSocket
handler. Frontends must not block, synthesize audio, or own external resources;
the existing independent-segment capability restrictions still apply.

Independent requests repeat prefill and incur per-segment scheduling and cleanup
costs. They can introduce audible prosody discontinuities; M1 does not promise
long-form acoustic continuity. Use the default buffered mode without splitting
when one-request synthesis is preferable. Smaller commitment segments trade
earlier audio for those costs, and this PR makes no throughput improvement claim.

Future cross-segment inheritance requires a logical stream identity distinct
from engine request IDs, a monotonic segment sequence shared across stages,
health validation before accepting inherited state, and terminal/error cleanup
for the whole stream. Talker history is a separate model-specific contract.
Those prerequisites must be implemented and measured before an adapter can
advertise preserved cross-segment context; adding a stream ID alone would not
provide acoustic continuity.

The following are outside M1: M2 rho/CAPS or capacity-driven hard cuts,
resumable scheduler requests or dummy end-of-input tokens, connector protocol
changes, codec ramping, and Talker/Code2Wav state inheritance or other M3
acoustic-continuity work. Other model families and `Auto` or other languages
continue to use `buffered` mode.

The CPU unit diagnostics under
`tests/model_executor/stage_input_processors/test_streaming_text_commitment.py`
use project-authored, synthetic minimal strings. They verify losslessness,
monotonic commitment, boundary behavior, packet-seam invariance, end-of-input,
and limit/failure handling; they are not copied benchmark examples and do not
establish TTS quality, linguistic coverage, or dataset-level accuracy.

### IO-INV-300: Internal objects do not leak into public protocols

**Rule:** Entrypoints MUST explicitly translate internal output objects into
public response types.

## Invariant namespace

`IO-INV` reserves `001-099` for schema ownership and dependency direction,
`100-199` for identity, modality, accumulation, ordering, commitment, and
completion, `200-299` for serialization failure and payload cleanup, and
`300-399` for upstream extension, deprecation, and compatibility. Numbers
become append-only after normative promotion.

## Safe-change guide

Test construction, validation, serialization, round trips, streaming,
accumulation, completion, optional fields, unknown fields, and compatibility
at every affected producer-consumer boundary.

## Promotion gate

- Add explicit CODEOWNERS for the primary I/O paths or confirm that fallback
  ownership is intentional.
- Document the compatibility window for deprecated `vllm_omni.engine`
  I/O-related imports.
- Verify wire round trips and rejection of unknown or incompatible schema
  fields.
- Define payload-versus-metadata rules and completion semantics for streaming
  and batched outputs.
- Obtain approval from a technical owner and independent AR, diffusion,
  connector, entrypoint, and validation reviewers as applicable.
