# Realtime Duplex API

vLLM-Omni serves full-duplex speech models over a WebSocket endpoint,
`/v1/realtime?duplex=1`, that speaks the OpenAI Realtime vocabulary plus a
set of duplex extensions: the model decides when to listen and when to speak,
the user can talk over the assistant, playback progress is reported back so
history stays honest, and a dropped connection can resume the same session.
This page covers how to run a duplex deployment, how to drive it from Python
with `vllm_omni.clients.duplex.DuplexClient`, and the complete wire contract.

The endpoint requires a duplex plugin and a deployment with `session_mode: duplex`.
See [supported models and deployments](full_duplex_api.md#enable-full-duplex),
the [runtime architecture](../design/fullduplex.md), and the
[Duplex-MPE multi-party selective participation benchmark](gh-file:benchmarks/duplex_mpe/README.md).

## Qwen3-Omni conversation history

Qwen3-Omni keeps incoming conversation items independently addressable by item
ID. Before applying the model's chat template, it merges consecutive user
items into one multimodal user message. An assistant message, including an
empty message reserved for an interrupted or unheard answer, separates turns.
The final user message places media before text instructions, following the
[official Qwen3-Omni demo's `format_history()`](https://github.com/QwenLM/Qwen3-Omni/blob/e4235853125589c789f06a2dd83e9f4126df5e9d/web_demo.py#L84-L179).

A camera image or text item may arrive after an audio commit and before
`response.create`. Those items belong to the same pending user turn: the
committed audio remains associated with its history item even when that item
is no longer last. Prompt preparation snapshots the selected inputs; later
items do not modify an already prepared request.

When `history_policy` is omitted, the duplex adapter uses `full_history`. Every
request includes the effective original Session history and retained input audio
and images. It does not discard old turns or substitute transcripts for their
media. Playback acknowledgement, interruption handling and explicit deletion
still determine which source records are effective.

!!! note "Qwen default history policy changed"
    The default changes from `recent` to `full_history`. Existing deployments
    that need the previous automatic clipping must explicitly configure `recent`.
    Full history can reach the deployment's token or media limits sooner.

The complete request must fit the deployed model's token and media limits,
including reserved output tokens. The engine validates its processed input and
reuses those media features for inference. Overflow returns the recoverable
`input_capacity_exceeded` error and preserves history; clients can delete source
items and retry. It does not silently switch to a smaller history window. Original
input audio remains retained while its source items exist, so session storage can
grow with the conversation. Session input-admission limits also remain in effect.

The MRv2 deployment does not impose the legacy four-audio/eight-image request
window. It inherits vLLM's media-count defaults (currently 999 per modality).
Set `stages[0].limit_mm_per_prompt` in a deployment overlay to impose smaller
counts. Session image admission remains capped at 200 images / 32 MiB of encoded
URLs by default, separately from per-request counts and context tokens.

To restore the previous clipping behavior, select `recent` in a deployment overlay:

```yaml
duplex_session:
  model_custom_options:
    history_policy: recent
```

`recent` retains the legacy 16-message window, rounded outwards to a complete
history group, at most four audio payloads including current input, and an 8 MiB
encoded-audio cache budget that keeps at least its newest payload. Its renderer
also limits prompts to eight images. Evicted audio can cause its whole group to
leave model input when no text view is available. These transformations affect
only the model-input view and do not delete client-addressable source items.

Select `incremental` to compress older turns and fit recent turns into the
remaining context. Configuration, policy hooks and resource
behavior are described in [Qwen history policies](../design/fullduplex.md#experimental-qwen-history-policy).

### Qwen3-Omni voice selection

The duplex session forwards the configured voice to the Talker as the
checkpoint speaker. Accepted values are the names in the checkpoint's
`talker_config.speaker_id` mapping (for example `chelsie`, `ethan`,
`aiden`), matched case-insensitively. When the checkpoint exposes that
mapping, an unknown name is rejected with error code `invalid_speaker`,
leaving the previous voice in effect; a checkpoint without a mapping leaves
voice names unvalidated and the Talker uses its default. The voice can be set
when the session is opened and changed through `session.update` until audio
output has started. Once audio output has started, a change to `voice` is
rejected with `voice_update_after_audio_unsupported`; resending the current
value — in any case or spacing, or as an echoing `null` — is a no-op, so
clients may round-trip the whole session object. Clearing the voice before
any audio output is allowed and makes the Talker fall back to the checkpoint's
default speaker; a blank value is treated the same as `null`. Reference-voice
audio (`ref_audio`) is not supported on this model.

### Optional history calibration for interrupted Qwen3-Omni replies

By default, Qwen3-Omni audio replies under `ack_only` retain their full text
only after playback is completely acknowledged; an interrupted reply leaves an
empty assistant turn. History calibration can retain a prefix of the original
reply before the next prompt is prepared. Choose one of two experimental
strategies in a server-side deployment overlay:

- **Token rate:** estimate the prefix from playback time and the reply's complete
  audio duration, with a configured rate for interrupted generation. Requires no
  ASR service or output-audio cache.
- **ASR prefix matching:** transcribe the played audio and match it against the
  original reply. Requires a separately deployed transcription service.

Both strategies are disabled by default and are mutually exclusive. They apply
to Qwen3-Omni in `session_mode: duplex`, with `playback_commit_policy: ack_only`
and playback speed 1. Other playback policies and speeds retain their existing
behavior. These deployment settings cannot be changed by `session.update`.

#### Configure token-rate estimation

Save this as `qwen3_history.yaml`, replacing `base_config` with the absolute path
to the repository's Qwen3-Omni duplex deployment:

```yaml
base_config: /path/to/vllm-omni/vllm_omni/deploy/qwen3_omni_duplex.yaml
duplex_session:
  history_ms_per_token: 383
  history_calibration_timeout_ms: 1000
```

The example 383 ms/token was selected through WebUI playback testing for one
deployment. It is the fallback audio duration per text token when generation was
interrupted, not model generation time per token or a model-wide default. Check
it for the language, voice and speaking style of your deployment.

The plugin uses the existing processor's fast tokenizer without special tokens
and estimates `floor(max(0, played_ms - 160) / ms_per_token)` tokens. Once the
final audio stage has completed the reply, `ms_per_token` is that reply's total
audio duration divided by its text token count. This adapts to each complete
reply without sharing learned state across sessions. If audio generation was
interrupted, `ms_per_token` falls back to `history_ms_per_token`: Thinker may have
already produced all the text while audio synthesis is still incomplete, so
dividing full text by partial audio would overestimate the speaking rate.
It rounds down to whole English words or Chinese characters using original text
offsets, accounts for overlapping byte tokens, and withholds the final unit of
the reply during partial playback. Text longer than 8192 characters or 2048
matching units is refused before tokenization.

Both a reply's average rate and the configured fallback can retain unheard text
when a phrase is spoken more slowly. Total duration does not provide word-level
alignment; the time margin and downward rounding do not eliminate this error. This
strategy is an explicit alternative to ASR, not an automatic fallback after an
ASR timeout.

#### Configure ASR prefix matching

Deploy a transcription service before starting the duplex server. It must
accept multipart `file`, `model`, and `response_format=json` fields and return
`{"text": "..."}`. The duplex plugin uses HTTP; it does not load an ASR model
inside each session.

For a vLLM installation with native Qwen3-ASR support, an example is:

```bash
uv run --no-sync vllm serve Qwen/Qwen3-ASR-1.7B \
    --served-model-name history-asr \
    --host 127.0.0.1 --port 18942 \
    --max-model-len 8192 --max-num-seqs 16 \
    --kv-cache-memory-bytes 1073741824 \
    --attention-backend FLASH_ATTN \
    --no-enable-prefix-caching --mm-processor-cache-gb 0 \
    --generation-config vllm \
    --override-generation-config '{"max_new_tokens":256}'
```

Allocate resources for this additional service and size its memory budget for
your workload. The 1 GiB KV cache example was exercised with four concurrent
calibration calls; `--max-num-seqs 16` does not guarantee that sixteen
maximum-length requests fit. Warm up the ASR service before using it with a
short calibration deadline.

Use this overlay as `qwen3_history.yaml` instead of the fixed-rate overlay:

```yaml
base_config: /path/to/vllm-omni/vllm_omni/deploy/qwen3_omni_duplex.yaml
duplex_session:
  history_asr_url: http://127.0.0.1:18942/v1/audio/transcriptions
  history_asr_model: history-asr
  history_asr_max_concurrency: 4
  history_calibration_timeout_ms: 1000
  history_audio_max_bytes_per_session: 8388608
```

`history_asr_model` must match a model name served by that endpoint. The URL
is server-owned and accepts HTTP(S) without embedded credentials. The current
client does not attach authentication headers.

The callback subtracts a 160 ms margin from the reported playback position and
sends only that audio prefix to ASR, without supplying the original text as a
recognition hint. Audio shorter than 500 ms after the margin is refused. The
transcript and original reply are split into Chinese characters and other
words, ignoring punctuation and whitespace between units and normalizing
Unicode width, case and apostrophe style. Matching starts at the beginning and
stops at the first differing unit; it never skips a difference to resume later.
The final matched unit is withheld, even when the transcript continues beyond
the mismatch. For example, original `Keep your original files safe.` and ASR
`keep your original file` retain `Keep your`.

The transcript must contain at least three units, and neither text may exceed
512 units. A valid comparison with no remaining units retains an empty prefix.
The retained text is sliced from the original reply, preserving its spelling
and internal punctuation; ASR text is never inserted into conversation history.
Chinese boundaries are characters rather than lexical words. Early ASR errors
can discard a long heard suffix, and a matching ASR hallucination can still
retain unheard text; the guards do not establish exact acoustic alignment.

The HTTP concurrency limit is shared across sessions and should match the
backend's measured capacity. Timeout or cancellation closes the HTTP request.
Stopping remote inference also requires the backend to propagate disconnects
to engine abort. This was verified with native vLLM transcription in vLLM 0.31.0;
verify it for other backends or proxies. Cancelling a request can stop queued
work and subsequent decode steps, but cannot preempt an already launched CUDA
kernel.

#### Start the duplex server

From the repository environment, start Qwen3-Omni with the chosen overlay:

```bash
uv run --no-sync vllm-omni serve Qwen/Qwen3-Omni-30B-A3B-Instruct \
    --omni --deploy-config qwen3_history.yaml \
    --trust-remote-code --host 127.0.0.1 --port 8099
```

Connect the client to `ws://127.0.0.1:8099/v1/realtime?duplex=1`. The overlay
inherits the default Qwen3-Omni stages; it only changes session settings.
Restart the server when changing the calibration strategy or its configuration.

#### Report playback and interruptions

Clients must report cumulative audio actually played, measured in milliseconds
from the start of the assistant reply. Audio received or queued for playback
is not a playback confirmation. Continue sending `playback.ack` during playback.

For an interruption, stop local playback and capture its final position.
Cancel the response if generation is still running, send
`conversation.item.truncate` using the assistant item's actual ID, and clear
queued server output with `output_audio_buffer.clear`. For example:

```json
{"type": "conversation.item.truncate", "item_id": "item_resp_01", "content_index": 0, "audio_end_ms": 1850}
```

The truncate event supplies a permanent playback limit; an additional ACK is
not required for that limit. Its acknowledgement confirms the truncation was
accepted, not that ASR has finished. Once generation has ended, calibration
can run while the user speaks. A final ACK after playback stops can also start
eligible work. Periodic ACKs while playback continues do not start ASR.

Before copying history into the next prompt, the framework waits within the
configured budget for any pending calibration, then updates the assistant item
in its original position. Already submitted prompts are not changed.

#### Limits, fallback and disabling

| Setting | Default | Effect |
| --- | --- | --- |
| `history_ms_per_token` | unset | Enables fixed-rate estimation when positive and finite. |
| `history_asr_url` | unset | Enables ASR calibration; requires `history_asr_model`. |
| `history_asr_max_concurrency` | 4 | Maximum simultaneous calibration HTTP requests per plugin instance. |
| `history_calibration_timeout_ms` | 1000 | Bounds each callback, including queueing, HTTP and matching; also bounds total prompt wait across replacement tasks. |
| `history_audio_max_bytes_per_session` | 8388608 | Retained output PCM budget for ASR; separate from input audio history. |

ASR retains at most four recordings per session within the byte budget.
Oversized or evicted recordings are unusable for calibration; subsequent chunks
cannot restart them with a suffix presented as a complete recording. Temporary
snapshot, WAV and HTTP buffers are additional to the retained-PCM budget.

For either strategy, eviction also releases the ended reply's original text
snapshot, playback cursor and pending reconciliation state. Live or draining
replies defer this cleanup until generation ends. The stored conversation turn
keeps its confirmed prefix and cutoff, without retaining the original full
reply. A later ACK cannot expand that prefix. If a later truncate is stricter
than its cutoff, the prefix is cleared conservatively because the evidence
needed to recalibrate it has expired. Recent retained replies can still be
recalibrated. Conversation items and their compact cutoff metadata remain until
item deletion or session disposal; the cache limits do not bound total history.

Missing playback evidence, missing audio, matching refusal, exceptions and
timeouts preserve the existing conservative history policy. Without an already
confirmed prefix, partial playback leaves an empty assistant item. A permanent
truncate can only tighten: late ACKs and calibration results cannot restore text
beyond it. Fully acknowledged recordings are released; deleting an item or
closing a session releases its cache and invalidates pending work. Deleting an
ended reply also releases its playback cursor, with or without calibration.
If its TTS is still draining after a newer reply starts, the cursor is retained
until that drain completes, is cancelled or fails, then released because the
deleted item cannot accept ACKs. Drains that produced no audio also release
their snapshot, cursor and unused history placeholder on every exit path.
Cancelled or failed drains with audio and an existing item retain playback
state for later ACKs and truncation. Failure events report the failed reply's
own playback cursor even when a newer reply is active.
Realtime projection buffers are released when each response ends; its
conversation item remains available until explicitly deleted. Late output or
playback metadata reads cannot recreate the released buffers.

Logs report calibration status and preprocessing, queueing, HTTP and matching
durations, without audio or transcript content. Prompt preparation reports its
actual extra wait separately. HTTP duration includes remote queueing and
transport and is not pure inference time.

To disable calibration, remove both strategy settings from an overlay whose
base does not enable them, or explicitly override inherited settings with null:

```yaml
duplex_session:
  history_asr_url: null
  history_ms_per_token: null
```

Restarting with calibration disabled restores the original history policy and
stops retaining output PCM for calibration. Broader language, boundary and
sustained-load validation is still needed before enabling either strategy by
default.

## Qwen3-Omni L1 history views

With explicit `history_policy: recent`, the deployment setting
`duplex_session.context_keep_media_turns` opts the Qwen3-Omni Thinker (stage 0)
into L1 history views. Its default, `null`, leaves that view disabled.
`full_history` always uses original sources and does not enable L1 media removal.
Set both fields to use the legacy policy with a media-dropped view:

```yaml
duplex_session:
  model_custom_options:
    history_policy: recent
  context_keep_media_turns: 2
```

This keeps the two most recent user runs verbatim. Eligible older user messages
use their text and available transcripts instead of resubmitting audio and image
parts. Consecutive user messages form one run. Setting `0` makes all older runs
eligible, while the Qwen consumer still protects the current input's media,
including during tool continuations. If dropping media would empty a whole user
run, that run is kept unchanged.

Lower values trade older media access for text-only context. This does not add
ASR, create captions or preserve an old image's meaning without an existing text
representation. The setting changes the Thinker's prompt view, not authoritative
history; it does not bound total session memory. The existing 16-message prompt
window, retained-audio slot count and byte limits remain in effect. Clients
cannot override this deployment-owned policy through session updates.

## JoyAI visual and conversation memory

JoyAI keeps three levels of visual memory: accepted observation frames, summaries
of consecutive frame chunks, and longer-term summaries of those chunks. It uses
the deployed JoyAI VLM stage for both summarization levels. Auxiliary requests
finish at that stage and keep their outputs private to the session.

The visual policy follows the experimental JoyAI serving profile: up to 100
frames per chunk, five chunk summaries per long-term block, and the latest 15
long-term blocks. Both summary levels allow up to 4,000 generated tokens. Frames
are normalized to RGB with an area of at most 262,144 pixels. Every frame in a
selected chunk participates in summarization. When the deployed context or image
limit requires it, the plugin closes a shorter consecutive chunk and leaves the
remaining frames for the next chunk. Chunk indices and session-relative time
ranges preserve their order. These times record server acceptance of observations.

The VLM stage's `limit_mm_per_prompt.image` is the per-request image ceiling for
both interaction and summarization. For example, setting it to 32 in the stage's
`engine_args` closes chunks at 32 frames or earlier when the context budget is
reached. With a ceiling of 100 or higher, the 100-frame working-chunk policy is
the count limit; context and retained-byte budgets can still close chunks earlier.

Opening a JoyAI session validates the VLM stage's memory budget. The image ceiling
must be at least one, and `max_model_len` must fit both a single-image summary and
the compression of two 4,000-token summaries with up to 4,000 output tokens, plus
prompt overhead. A smaller context that can serve ordinary interaction requests
may therefore be rejected. Retrying a failed or cancelled initialization does not
bypass these checks. An image ceiling of zero is rejected before processor loading.
Context-budget errors are cached for the deployed stage so repeated session opens
fail fast; transient loading failures and cancelled initialization remain retryable.

Only a successful, source-valid summary retires its input frames or summaries.
The pending-frame buffer retains at most 200 frames and 32 MiB of losslessly
encoded PNG data per session. Prompt-preparation workers decode selected frames for inference.
The session limit bounds this retained frame storage across sessions (for example,
256 MiB at eight sessions), separately from temporary model-input allocations.
Encoded storage reaching half its budget schedules an earlier frame summary.
Reaching a retention limit returns a recoverable capacity
error; the client can retry after summarization progresses. Visual failures retry
after 1, 5, and 30 seconds, then once every 60 seconds while retaining their source.
Failures are logged on the server; successful retries let camera-only sessions
resume memory processing. Public responses continue independently.
Observation-only camera commits can queue alongside summarization. An admissible
user turn preempts it after prompt preparation, so interactive work takes priority
even with one stage slot. A rejected observation leaves the in-flight summary
running to release capacity for a retry.

Recent raw frames and chunk summaries provide the observation context. Frames
retain their timestamps and silent actions in observation order. Accepted memory
is prepended to the first user message, following the experimental working-chunk
format; played answers come from the shared Session conversation history. Closing
a working chunk moves its committed question/answer references into the archived
Q&A prefix and starts a fresh interactive view. The old encoded frames remain
available privately for consolidation and retries until a valid summary succeeds.
While consolidation is pending, prompts use the new working chunk, previously
accepted summaries, and the archived Q&A. The latest user instruction stays active
for subsequent observations.
When context is tight, older Q&A and derived summaries yield space to that
instruction and the current observation. Omitting a summary rebudgets the recent
Q&A against the freed space; the accepted summary remains available in memory.
The model keeps bounded item identities and timestamps for this ordering; playback
corrections and deletions apply to the text resolved for every new prompt. A current
user query also includes long-term visual memory, subject to the deployed context
budget. Conversation image edits revoke derived visual memory. Summaries
are lossy; same-stage summarization quality should be validated for the application.

Speech turns use the same bounded recent-text selection and accepted text/visual
summaries. The ASR stage supplies the new query before the JoyAI stage performs
the final token-budget check. The initial standing instruction stays outside
evictable history; older turns and derived memory yield space to that instruction
and the transcribed query. As with text input, budgeting removes older history,
then the text summary, then visual summary blocks oldest-first, and rebudgets
recent history against the remaining space.

### Committed conversation text

The JoyAI duplex plugin preserves at least eight recent text messages and consolidates
older committed conversation into one summary of at most 512 generated tokens.
Camera-only commits with no text do not count toward that recent-message window.
Each consolidation handles at most eight more text messages, advancing past
textless camera observations and older text-bearing silent turns in the history, and uses JoyAI's own
deployed stage, with a separate request that ends before speech synthesis.
Chunk and context-budget boundaries keep each question with its recorded answer.
An exchange that exceeds the compression prompt budget is processed in bounded
text excerpts. A private summary of at most 512 tokens carries progress between
excerpts; the public summary and coverage advance together after the full
exchange has been processed. Source edits invalidate this intermediate progress.
There is at most one such request per session and no queue of older snapshots.
The previous summary remains available if consolidation fails or times out.
A failed attempt may retry after committed history or session context changes,
but unchanged heartbeats do not trigger immediate retries.
The normal prompt keeps at most sixteen unsummarized text messages (the recent
eight plus one summary chunk), subject to the model context budget. The complete
backlog remains in the session ledger for successive summary requests to process.

Standing instructions and the current user query remain explicit in the normal
interaction prompt. Summary input contains committed conversation text, not
unplayed generated speech or retained image/audio payloads. In the JoyAI duplex
profile with `async_chunk` enabled, the assistant text is projected as it is
generated, while the transcript still becomes eligible for summary only after the
complete audio has been acknowledged. With `async_chunk` disabled the profile
projects the text once, when the action completes. Playback corrections and
conversation edits invalidate summaries derived from
the changed text; newer appended turns can coexist with consolidation of an
unchanged older prefix.

The text summary and model-input context are bounded; the underlying Session
conversation ledger retains its source items. Visual facts can also enter the
separate three-level visual memory described above. Text consolidation runs during
idle time; frequent interactions can delay it.
If instructions and the current observation exhaust the context budget, derived
memory is omitted. Pending delegated tool calls require the shared tool lifecycle
adapter and are not synthesized by memory consolidation.

## Quick Start

### Start the Server

```bash
vllm-omni serve openbmb/MiniCPM-o-4_5 \
    --omni \
    --deploy-config vllm_omni/deploy/minicpmo_4_5.yaml \
    --trust-remote-code \
    --host 0.0.0.0 --port 8099
```

`vllm_omni/deploy/minicpmo_4_5.yaml` declares `session_mode: duplex` and
`duplex_session.max_sessions: 16`. Because the MiniCPM-o 4.5 pipeline declares a
`duplex_plugin`, `vllm-omni serve` runs it through `DuplexOmni`: the server
mounts `ws://<host>:8099/v1/realtime?duplex=1`, `POST /v1/chat/completions`,
`/v1/models` and `/health`. The remaining turn-based HTTP routes (speech,
batch, embeddings, video, ...) are not served in duplex mode.

`/v1/chat/completions` uses the ordinary chat service on the same engine
when the plugin declares `supports_chat_completions`. HTTP chat requests do
not create duplex sessions or consume session admission slots. Their options
follow the [Chat Completions API](chat_completions_api.md) and the model's
capabilities and endpoint restrictions.

For a turn-based online deployment, use `minicpmo_4_5_turn.yaml` or explicitly
set `session_mode: turn` in a deploy configuration derived from the model's
profile. This selects `AsyncOmni` and the ordinary API initialization instead
of the duplex handler. See [Full Duplex](full_duplex_api.md#enable-full-duplex)
for the command and configuration requirements.

#### Compare MiniCPM-o attention backends

The default `minicpmo_4_5.yaml` selects Triton attention for the CUDA Thinker
(stage 0) and FlashAttention for the CUDA Talker (stage 1). The vision tower defaults to reference attention for CUDA BF16 duplex sessions to
preserve long-video scene recognition. Turn-mode and non-CUDA vision use
SDPA by default; explicit engine or vision overrides still win. The turn-mode
profile also inherits the CUDA Thinker's Triton backend from the base
deployment. NPU backend selection is unchanged.

The reference vision path fuses scaling and softmax for unmasked CUDA BF16
inputs, preserving BF16 score/probability rounding and FP32 accumulation.
Encoder CUDA graphs remain enabled. This avoids the full FP32 probability
buffer used by eager attention, but still materializes attention scores and
can reduce vision throughput compared with SDPA at larger image batches.
An explicit `vision_config._attn_implementation="sdpa"` keeps the SDPA path.

With reference vision attention, `vision_fused_layers: true` does not enable
fused encoder layers: `supports_fused_layers()` excludes this attention backend.
This also applies to the `minicpmo_4_5_duplex_h200.yaml` profile. Packed encoding,
vision CUDA graphs and the fused scaled softmax remain enabled in that profile.
Selecting SDPA explicitly allows fused encoder layers, but can change BF16 vision
outputs and requires rechecking long-video recognition for the workload.

To compare vLLM's automatic Thinker backend selection, save the following as
`minicpmo_thinker_auto.yaml`, replacing the base path with your checkout:

```yaml
base_config: /path/to/vllm-omni/vllm_omni/deploy/minicpmo_4_5.yaml
platforms:
  cuda:
    stages:
      - stage_id: 0
        attention_backend: null
```

Pass `--deploy-config minicpmo_thinker_auto.yaml` to the server command above.
A server-wide `--attention-backend` override also affects the Talker, so it is
a different experiment. Check each stage's startup log for the actual backend
and graph mode.

For a quality comparison, keep the source and model revisions, reference audio,
input audio/video, frame rate, pacing, window settings and sampling parameters
the same. Compare several matched seeds and repeat sessions after a fresh server
start. Evaluate replies against the scene and question timestamps: a later
answer can describe a scene that changed while the model was responding.

A changed sampled transcript alone does not establish an attention-backend
defect or a general quality improvement. Validate graph-enabled serving
separately from eager serving, and record the topology actually tested.
Successful `response.done` events establish protocol completion, not correct
recognition or complete sentences. This overlay is a comparison tool, not a
confirmed fix for recognition errors or post-commit drain timeouts.

### MiniCPM-o 5.5

On vLLM 0.36.0, vLLM-Omni registers MiniCPM-o 5.5 support at import time.
If vLLM already provides `MiniCPMO5_5`, vLLM-Omni uses that implementation.
Set `MODEL_PATH` to a checkpoint with
`text_model_type="qwen3_5_moe_text"`. With no overrides, `minicpmo_5_5.yaml`
starts three-stage realtime speech with CUDA graphs and pipelined
synthesis. For this `duplex` profile, use two BF16-capable GPUs with
more than 80 GB on GPU 0. On two 80 GB H100s, use one of the
[TP2 launch commands](gh-file:recipes/OpenBMB/MiniCPM-o-5_5-H100.md#command)
to shard the Thinker across both GPUs.

```bash
vllm-omni serve "$MODEL_PATH" --omni --trust-remote-code --port 8099 \
    --stage-init-timeout 1800 --init-timeout 1800
```

This profile runs the full BF16 Thinker (TP1) on GPU 0 with a memory fraction
of 0.94, a 32,768-token context, a 2,048-token batch budget, and
`skip_mm_profiling: true` to leave more room for the KV cache.
The Talker and causal vocoder share GPU 1 with fractions of 0.25 and 0.58.
All three stages share a 16-session limit (`max_sessions: 16`,
`max_num_seqs: 16`), which does not guarantee 16 full contexts, and skipping
multimodal profiling omits the startup estimate for multimodal activations.
On larger GPUs, you can use the
[H200 deployment profile](gh-file:vllm_omni/deploy/minicpmo_5_5_h200.yaml).
From the repository root, pass
`--deploy-config vllm_omni/deploy/minicpmo_5_5_h200.yaml` (with
`VLLM_OMNI_MINICPMO_5_5_SESSION_MODE` unset or set to `duplex`) to retain the
32-session, 98,304-token context, 8,192-token batch budget, and 0.91 memory
fraction profile with multimodal profiling enabled.
The Thinker selects `attention_config.flash_attn_version: 3` for Hopper
(SM90). On other CUDA architectures, override this setting in a deployment
overlay if needed. Scaled JPEG decoding can change image pixels. Set
`duplex_scaled_jpeg: false` in the Thinker's `hf_overrides` to disable it.

The default profile also enables `duplex_cache_ref_audio`. Each Thinker
worker can reuse the last reference embedding across sessions with
identical decoded PCM, shape and dtype, even if their `cache_salt` values
differ. To prevent this reuse, set `duplex_cache_ref_audio: false` in
the Thinker's `hf_overrides`. This setting is independent of KV prefix caching.

The default duplex vocoder runs ten Flow steps with FP16 Flow and HiFT.
It enables causal CUDA graphs and warms up variable chunk lengths.
Reduced precision can change the waveform. Graph buffers share GPU 1
with the Talker and can exhaust its memory during startup.

To adjust these settings, edit the Code2Wav stage's `additional_config`
in a copy of `minicpmo_5_5.yaml` and pass it to `--deploy-config`.
For FP32, set `tts_flow_fp16` and `tts_hift_fp16` to `false`.
To reduce startup memory, set `tts_warmup_variable_chunks: false`.
To disable graph capture entirely for the vocoder, set
`tts_causal_cuda_graphs: false`. This also disables FP16 HiFT and graph warmup.

For the TP1 launch below, use a fresh Linux x86-64 environment with Python
3.12 and a driver that supports CUDA 13.2. On supported hardware with an
older driver, activate NVIDIA’s CUDA 13.2 forward-compatibility libraries
for this shell before starting the server. For example, when the matching
`cuda-compat-13-2` package is installed, prepend
`/usr/local/cuda-13.2/compat` to `LD_LIBRARY_PATH`.

The stock vLLM 0.36.0 wheel lacks the 5.5 model.
Backport the Python changes from [vLLM #76852](https://github.com/vllm-project/vllm/pull/76852)
to that wheel to keep the scheduler metrics imports and dummy-run arguments
compatible with this Omni checkout. Importing `MiniCPMO5_5` alone does not
check those interfaces.

Run from the repository root. The following commands patch only a disposable
environment. The filter drops three lines of unchanged diff context for a
function absent from 0.36.0. Check the resulting patch before applying it.

```bash
set -euo pipefail
work=$(mktemp -d)
uv venv --managed-python --python 3.12.14 "$work/env"
source "$work/env/bin/activate"
VLLM_OMNI_TARGET_DEVICE=cuda uv pip install --link-mode copy --torch-backend cu132 \
    vllm==0.36.0 transformers==5.22.0 .
rev=d3e0270018e5f77054b3de951855007238176cd9
curl -fsSL "https://github.com/vllm-project/vllm/commit/$rev.diff" \
    | sed '/^ def _select_joint_schema_head(/,/^ ) -> bool:$/d' > "$work/model.diff"
echo "6b2e8fa6fdb2b8c2ddf2bd15841eb380c5f3d151d22b2657ffa44657b5994fca  $work/model.diff" | sha256sum -c -
site=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
git -C "$site" apply --include='vllm/*' --recount --unidiff-zero "$work/model.diff"
python -c 'from vllm.model_executor.models.minicpmo5_5 import MiniCPMO5_5; from vllm_omni.core.sched.omni_ar_scheduler import OmniARScheduler'
```

Set `MODEL_PATH` to a local snapshot of `openbmb/MiniCPM-o-5_5` (revision
`b2edea784972888c43d42ce5c76d97ea5814d4b9`). For text and tool calls on a
single 96 GB NVIDIA RTX PRO 6000, launch the BF16 Thinker with a
32,768-token context.

```bash
VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=thinker_tp1 \
    vllm-omni serve "$MODEL_PATH" --omni --trust-remote-code --host 127.0.0.1 --port 8099 \
    --stage-init-timeout 1800 --init-timeout 1800
```

This profile captures a CUDA graph for single-request decode. Prefill and
audio encoding stay eager. It retains eight session slots, but only a single
active session was tested. For a custom YAML, set `cudagraph_mode` to
`FULL_DECODE_ONLY` explicitly. Setting `enforce_eager: false` alone can
select a graph mode that the duplex Thinker rejects.

For the previous eight-session, text-only TP2 deployment, set
`VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=thinker`. This runs the BF16 Thinker
across both GPUs in eager mode. For TP2 speech, use
`--deploy-config vllm_omni/deploy/minicpmo_5_5_audio.yaml`. The Talker
shares GPU 0 with the Thinker and the vocoder shares GPU 1.
On CUDA, the Talker uses decode graphs and a 4 GiB KV cache. It can
send the first 13 codec frames to the vocoder in one step. Subsequent
units contain up to 25 frames. The TP2 Thinker and FP32 vocoder stay
in eager mode.

The [H100 recipe](gh-file:recipes/OpenBMB/MiniCPM-o-5_5-H100.md) covers
both eight-session layouts. Custom YAMLs with `pipeline: minicpmo_5_5` keep
their single Thinker stage. Use `pipeline: minicpmo_5_5_thinker_only`
for new text-only configurations.

In the [client example](#open-a-session), pass the served model name to
`DuplexClient` and request `("text", "audio")` for speech or `("text",)`
for text. Send 16 kHz audio in
one-second units. Each unit can include a video frame. The session accepts
audio and video inputs. It rejects `input.text.append`.
With tools enabled, omit `initial_user_text` and its legacy alias
`extra_body.duplex_initial_user_text`. Both are rejected in this mode.
The deployment uses unsliced frames with 16x downsampling and Canvas M-RoPE.
The native runner refreshes Canvas positions before replaying a graph.
Keep a session within the configured context length. Sliding-window eviction
is disabled for the hybrid attention and recurrent state. Omit
`sliding_window_mode` or set it to `"off"`. The session uses the checkpoint's
`duplex_slot_protocol` setting by default. If you override `slot_protocol`
in `extra_body`, set it at session creation. It controls the boundary tokens
between consecutive units and must stay constant for the session.

By default, a session without tools keeps listening when the audio is
classified as silent and no reply is pending or in progress. Camera frames
sent with silent audio do not start a new reply. For proactive narration,
set `extra_body={"allow_proactive_speech": true}` to let the model decide
whether to speak during silence. Standalone video observations, explicit
response requests and tool sessions keep their native decisions.

By default, a free decision starts speech when the probability of Speak
among Listen and Speak exceeds 0.3. An unfinished turn continues speaking
until turn EOS. Set `ls_speak_threshold`, `force_listen_count` or
`max_new_speak_tokens_per_chunk` in the session's `extra_body` to customize
this behavior. Set the spoken budget to at least three tokens to leave room
for the decision, one text token or turn EOS, and the chunk terminator.
Forced listening restarts on a new epoch after cancellation.

Set `temperature`, `top_k` and `top_p` on the session. Non-null session values take
precedence over the same keys in `extra_body`. Clearing a field with
`null` restores the corresponding `extra_body` value or the model default
(`temperature=0.7` without tools or `0.0` with tools, `top_k=100`, `top_p=0.8`).

The session option `extra_body.sampling_dtype` defaults to `"model"`.
It preserves the LM head dtype for chunk termination and text sampling,
including top-p filtering, and retains ties at the top-k cutoff.
Set it to `"float32"` for compatibility with the previous sampler, which
upcasts both draws and uses greedy text selection at `top_k=1`.
Both modes compute Listen/Speak probabilities in FP32. The default uses
the Python threshold, while compatibility mode rounds it to FP32.

To enable function calling, declare `tools` when creating the session.
Use the checkpoint's trusted `fc_protocol.py` and keep the slot protocol
enabled. The tool list stays fixed for the session. For example, include
these fields in the session payload.

```json
{
  "instructions": "Use the lookup tool to answer questions about orders.",
  "tools": [{
    "type": "function",
    "name": "lookup",
    "description": "Look up an order by ID.",
    "parameters": {
      "type": "object",
      "properties": {"order_id": {"type": "string"}},
      "required": ["order_id"]
    }
  }]
}
```

In Python, pass the tools through the preset's `extra_body` and use the
resulting config when opening the client.

```python
from vllm_omni.clients.minicpmo_4_5 import create_duplex_session_config

config = create_duplex_session_config(
    modalities=("text",),
    instructions="Use lookup to check the current order.",
    extra_body={"realtime_tools": [{
        "type": "function",
        "name": "lookup",
        "parameters": {"type": "object", "properties": {}},
    }]},
)
```

On `response.output_item.done`, check for an item of type `function_call`.
Validate the name and JSON arguments before running the function. Send a
string result with `await client.send_function_call_output(call_id, result)`
and continue streaming audio. The next input unit carries the result.
A call may complete during a listening unit. Tool sessions default to
greedy decoding with a spoken budget of 24 tokens and non-spoken budgets
of 45 tokens while listening and 25 while speaking. Set `agent_prefix`
in `extra_body` to place a voice instruction before the reference audio.

With tools enabled, the server splits buffered audio longer than one second
into one-second units and pads the last unit with silence. Each unit gets
its own spoken and non-spoken decoding steps, so speech and unfinished
tool calls can continue across units. Committing a long recording at once
can delay the final response.

Speech output needs the checkpoint's
`assets/token2wav_causal_vocoder` directory
and the causal StepAudio2 implementation from `minicpmo-utils[tts]>=2.0.2`. Pass a WAV in
`ref_audio` to override the default voice. The server searches the checkpoint
for `assets/ref_audio_en.wav` and then `assets/ref_audio_zh.wav`.

When customizing stage 1, keep both RoPE overrides in `hf_overrides`.
They let the Talker use 1D positions while the Thinker uses Canvas M-RoPE.

The Talker resets its cache at each new turn. Its default 4,096 positions
cover both text conditions and generated audio codes. A long uninterrupted
answer can exhaust this budget even when the Thinker has room. If the
checkpoint supports longer turns, set both `max_model_len` and
`hf_overrides.tts_config.max_position_embeddings` on stage 1 to the
validated length. This allocates more rotary positions without rescaling
them. Check speech quality beyond the checkpoint's original context.

Each speaking unit produces up to 25 audio codes, including the last
unit in a turn. The Talker can stop early on the first or last unit.
It carries the attention cache across units and applies the codec
repetition penalty only within the current unit.

The vocoder keeps three codes of lookahead per turn. In the default `duplex` profile it can start
synthesis after the first 13 codes while the Talker generates the rest
of the opening unit. The connector then submits whole units at every
concurrency level. Set `codec_first_chunk_frames` on the connector to
choose the opening block size (13 to 25 codes). A short opening unit may
wait for more codes. If an opening block has already been sent and speech
continues, the vocoder fills any shortfall with silence codes before
decoding the rest of the unit. It flushes the final waveform without padding.
Stage 2 enables the three-code silence prefix and turn-start smoothing
by default. For checkpoints trained with the earlier empty-buffer policy,
set `additional_config.tts_silence_prefix` to `false` on that stage.

#### Ascend Flow replay

On Ascend, a deployment with an NPU-capable StepAudio2 decoder can enable
`additional_config.code2wav_enable_npu_graph` on stage 2 to replay the
causal Flow model for non-final chunks. This option defaults to `false`.
When enabled, the decoder also prepares frozen HiFT convolution weights
and moves the analysis window to the NPU once at setup. HiFT still runs
in eager mode with its original precision and block size.
`additional_config.code2wav_max_npu_graphs` limits the number of captured
shapes per worker (default 8). Set it to 0 to disable capture. Each graph
retains device buffers for the input and history. Unseen shapes beyond the
limit and final chunks use eager execution. If capture fails, restart the
worker with graph replay disabled.

The standard duplex profile enables FP16 Flow. Set stage 2
`additional_config.tts_flow_fp16` to `false` for an FP32 comparison.
The CUDA graph flag has no effect on Ascend. Changing precision can change
speech quality. Compare outputs on your own prompts before deployment.

#### Ascend duplex recipes

Use the [two-card 910B2 recipe](gh-file:recipes/OpenBMB/MiniCPM-o-5_5-910B2.md)
or the [single-card 950DT recipe](gh-file:recipes/OpenBMB/MiniCPM-o-5_5-950DT.md)
for audio-only duplex. Both opt into NPU Flow replay, use ten FP16 Flow
steps and retain FP32 HiFT. The default deployment stays unchanged.

The tests used Python 3.12, PyTorch 2.13.0, torch-npu 2.13.0.post1+dev20261216,
vLLM 0.36.0 with the [MiniCPM-o 5.5 implementation](https://github.com/vllm-project/vllm/pull/76852)
and a vLLM-Ascend build with V2 hybrid model states. The speech path
requires an external port of `minicpmo-utils[tts]` 2.0.2 that runs
StepAudio2 reference encoding, Flow and HiFT on NPU. The stock decoder
uses CUDA. This checkout does not supply the port. Check that the model
snapshot includes `assets/token2wav_causal_vocoder` and `assets/ref_audio_zh.wav`.

The recipes show the tested `vllm-omni serve` executable. If the vLLM CLI
is installed with Omni integration, `vllm serve "$MODEL_PATH" --omni`
also selects the Omni pipeline. Keep the same deployment arguments.

After starting the server, run the following from the repository root.
Use a mono 16 kHz PCM16 WAV and the tail duration in the hardware recipe.
For the smoke test, record “中国的首都是哪里？” in Mandarin.

```bash
export QUESTION=/path/to/question.wav
: "${MODEL_PATH:?Set the local checkpoint path}" "${TAIL:?Set the tail duration in seconds}"
curl -fsS http://127.0.0.1:8099/health
python examples/online_serving/minicpmo/realtime_duplex_demo.py \
  --url 'ws://127.0.0.1:8099/v1/realtime?duplex=1' --model "$MODEL_PATH" \
  --input-wav "$QUESTION" --ref-audio "$MODEL_PATH/assets/ref_audio_zh.wav" \
  --modalities audio,text --temperature 0 --require-audio --final-create-response \
  --tail-silence-s "$TAIL" --timeout-s 192 --output-dir /tmp/minicpmo-duplex
```

Check `result.json` for `ok: true`, a transcript and positive `audio_bytes`.
Listen to the 24 kHz mono `output.wav`. Repeat the request to check for
`causal Flow started NPUGraph replay` in the server log. First use includes
graph capture. A successful request does not guarantee gap-free playback.

#### Switching to turn-based speech

The same `minicpmo_5_5.yaml` also serves turn-based chat completions and TTS.
Select a profile at startup and restart the server to switch profiles.
For `turn`, install `s3tokenizer==0.3.0`. On CUDA, also make
`nvidia-cuda-mps-control` available on the executable path.
On Ascend A3, the NPU settings in the same YAML disable CUDA MPS and
use an eager TP2 Thinker across devices 0 and 1, with the Talker on
device 0 and one Code2Wav worker on device 1.

```bash
VLLM_OMNI_MINICPMO_5_5_SESSION_MODE=turn \
    vllm-omni serve "$MODEL_PATH" --omni --trust-remote-code --port 8099 \
    --api-server-count 4
```

For high concurrency this command starts four API processes sharing one
set of stage workers. Keep one API process for realtime duplex.
On CUDA, turn mode gives the BF16 Thinker GPU 0 with `gpu_memory_utilization: 0.93`
to leave room for its KV cache on an RTX 6000D. The Talker shares GPU 1
with two Code2Wav replicas running FP16 Flow/HiFT at `token2wav_cfg_rate: 0.25`.
On larger GPUs such as H200 or L20X, you can restore the previous placement
by adding `--stage-overrides '{"0":{"gpu_memory_utilization":0.65},"1":{"devices":"0"}}'`
to the command above. Keep vLLM's breakable
CUDA graph support enabled (do not set `VLLM_USE_BREAKABLE_CUDAGRAPH=0`) for
all `turn` profiles (`turn` and `thinker_turn` for Stage-0 Thinker-only
multimodal chat). On CUDA, set
`VLLM_OMNI_MINICPMO_5_5_TURN_SPEC_METHOD=dspark` on `turn` or `thinker_turn`
(or override Stage-0 `speculative_config` via `--stage-overrides`) to enable
`DSpark` speculative decoding on Stage 0 using
`openbmb/MiniCPM-o-5_5-VL-only-DSpark` (override the checkpoint path with
`VLLM_OMNI_MINICPMO_5_5_DSPARK_MODEL`, or set `none` to disable Stage-0
speculation). `DSpark` is supported on CUDA in `turn` mode only and fails
fast on non-CUDA platforms or in `duplex` mode. See
the [deployment details](../design/fullduplex.md#minicpm-o-55-duplex)
for the graph and synthesis settings.

### Multiple Frontends

For a local multi-replica deployment, `--api-server-count K` distributes duplex
processing across separate Python processes on one public port. This requires
`duplex_session.replica_policy: least_sessions`, a per-replica session cap, and
a model plugin that does **not** support session resume, such as PersonaPlex.
The default stays at one frontend; resume-capable plugins and `legacy` routing
are rejected when `K > 1`.

Create a PersonaPlex deploy configuration with eight replica groups as described
in [Multiple duplex frontends](../configuration/stage_configs.md#multiple-duplex-frontends),
then start four frontends:

```bash
vllm serve nvidia/personaplex-7b-v1 --omni \
    --deploy-config /path/to/personaplex-eight-replicas.yaml \
    --api-server-count 4 --host 0.0.0.0 --port 8099
```

With eight groups, `max_sessions: 64` and `max_sessions_per_replica: 8`, each
frontend owns two groups and admits at most 16 sessions. Ownership is
`group_index % K`; global capacity is split evenly, including any remainder.
`K` must not exceed the number of groups. A group cannot share a stage replica
with a group owned by a different frontend. Prefer `max_sessions >= K` so every
frontend receives a nonzero admission budget.

Add `--duplex-capacity-routing` on Unix to route new duplex sessions to a
frontend with available capacity. Both query-parameter autostart and an
initial `session.update` work on `/v1/realtime?duplex=1`. The accepting
frontend serves local sessions directly. It relays frames over a private Unix
socket only when another frontend owns the session. Both paths keep the
client trace and the owner's close code and reason. If the remote owner
disappears after admission, the client receives close code 1011. During
startup, the relay prefers frontends that have finished warmup and returns a
retryable error if none can admit. The option requires the in-process duplex
backend and at least two API workers.

By default, the operating system assigns new connections without consulting session
capacity. An admission error with `error.retryable: true` means the client may
close its current WebSocket, back off and reconnect to try another frontend;
repeated rejection is possible even
while another frontend has capacity. Reconnect opens a **new** session, not a
resume, and does not preserve model state. Clients should bound retries and
record rejection and retry counts when measuring service capacity.

PersonaPlex startup warmup is opt-in: set `duplex_session.warmup_frames` to a
positive frame count to enable it. Frontends with nonzero admission budgets
then warm their owned groups locally. Native duplex endpoints accept the
WebSocket transport immediately, then hold session configuration and engine
admission until warmup completes; clients wait at most
`DUPLEX_WARMUP_CLIENT_WAIT_S` (180 s) before session admission, as in
single-frontend mode. The warmup wait does not consume the WebSocket opening
handshake deadline.
`/health` retains the engine-health check; it is not an
all-frontend warmup barrier, and a 200 response does not mean that the accepting
frontend has free admission slots.
Prometheus multiprocess collection aggregates the owner-only
`vllm_omni:duplex_reserved_sessions` gauge and admission
rejection counters. The supervisor still shuts down the service on an engine
failure or abnormal frontend exit; this mode does not isolate failures or
migrate sessions. See the [architecture](../design/fullduplex.md#multiple-frontends)
for the shared-engine attachment model and its limits.

### Run the Example Client

`examples/online_serving/barge_in_client.py` asks a question, interrupts the
answer mid-stream, and writes one WAV per response:

```bash
python examples/online_serving/barge_in_client.py \
    --url ws://127.0.0.1:8099/v1/realtime \
    --model openbmb/MiniCPM-o-4_5 \
    --ref-audio /path/to/reference_voice.wav \
    --question-wav question_16k.wav \
    --interrupt-wav follow_up_16k.wav \
    --output-dir ./duplex_out
```

Input WAVs must be mono 16 kHz PCM16. MiniCPM-o uses the model-bundled
`assets/HT_ref_audio.wav` when `--ref-audio` is omitted; an explicit reference
clip overrides that default. `--preset personaplex` switches the session shape
to the PersonaPlex preset. The flow is diagrammed in
`examples/online_serving/barge_in_client_flow.md`.

## Using DuplexClient

`vllm_omni.clients.duplex` is a client-side package: it depends only on the
standard library, `pybase64`, and the `websockets` package, and it is never
imported by server code. Full signatures are on the
[API reference page](../api/README.md#clients).

### Open a session

`DuplexClient` is an async context manager. Entering it connects, sends
`session.update`, and waits for `session.created`; exiting sends
`session.close` and waits for `session.closed`.

```python
from vllm_omni.clients.duplex import DuplexClient, audio_data_url
from vllm_omni.clients.minicpmo_4_5 import create_duplex_session_config

config = create_duplex_session_config(ref_audio=audio_data_url(Path("reference_voice.wav")))
async with DuplexClient("ws://127.0.0.1:8099/v1/realtime", model="openbmb/MiniCPM-o-4_5", config=config) as client:
    print(client.session_id, client.session_info["capabilities"])
```

The session shape comes from `SessionConfig`; model-specific knobs ride in
its `extra_body`, so the client itself stays model-neutral and each model
ships a preset:

| Preset | Input / output audio | What it sets |
| --- | --- | --- |
| `vllm_omni.clients.minicpmo_4_5.create_duplex_session_config(ref_audio=...)` | 16 kHz `pcm16` / 24 kHz `pcm16` | `force_listen_count=0`, `overlap_policy="listen_only"`, `playback_commit_policy="ack_only"`; optional `ref_audio` overrides the assistant voice, otherwise the server uses `assets/HT_ref_audio.wav` from the model |
| `vllm_omni.clients.personaplex.create_duplex_session_config(voice="NATF2.pt", persona="")` | 24 kHz `pcm_f32le` / 24 kHz `pcm16` | bundled `.pt` voice prompt and the persona as `instructions` |
| `SessionConfig(...)` | 16 kHz `pcm16` / 24 kHz `pcm16` | model-neutral defaults; pass `extra_body`, `turn_detection`, `overlap_policy`, `playback_commit_policy`, `instructions`, `voice`, `temperature`, `top_p`, `top_k` yourself |

Keyword overrides on a preset replace the corresponding `SessionConfig`
field, e.g. `create_duplex_session_config(ref_audio=..., temperature=0.6)`.

MiniCPM-o 4.5 uses `sliding_window_mode: "basic"` by default for the Thinker
(Stage 0). When the projected context exceeds `basic_window_high_tokens`
(8000), the window drops the oldest units, including the model's own output
in them, targeting `basic_window_low_tokens` (6000). The system/reference-audio
prefix is kept. Dropped input and earlier replies are no longer directly
available to the Thinker. The retained time span depends on the input and
generated speech; these limits are token counts, not a fixed number of seconds.

To keep earlier observations, set
`extra_body={"sliding_window_mode": "basic", "basic_dual_span": True}`
when opening a session. At each trim the server can retain up to two runs
of complete audio/video units (800 tokens total) alongside the recent tail.
It scores frame changes and audio energy relative to recent observations.
On the first trim, if a selected run starts at the second input unit and
the opening unit fits with that run, the planner includes it and uses the
original span plan's recent boundary. This can displace the other run.
Subsequent trims align the recent tail to the unit boundary nearest the
basic cut. A scene change may outrank quiet dialogue. Retained keys are repositioned
without recomputing the original context, so answers can differ from replay.
There is no question-time search or recovery of discarded units.

This option targets MiniCPM-o CUDA deployments with unquantized packed KV rows,
standard RoPE and an explicit FlashAttention or Triton attention backend.
The session keeps its allocated pages for reuse until release. When the
scheduler lacks the prefix length, cannot select spans or cannot establish
exclusive ownership, ordinary basic trimming applies. The option is off by
default.

Aligning the tail to the basic cut can retain more recent context than the
original span plan. An earlier tail start can also increase the number of KV
rows moved per trim. If alignment would exceed the high watermark, the
planner uses the original span plan.

The planner compares each observation with up to 64 earlier observations.
It considers runs of up to 400 or 800 tokens, splitting runs at gaps in
the original stream. Each run scores the sum of its three strongest observations
divided by three. Missing observations count as zero, so a one- or two-unit
fragment has less weight. A second run contributes 55% of its score
and must improve the best single-run score by more than 0.10. The worker
moves retained runs in chronological order, using temporary storage for
one layer so that overlapping writes cannot overwrite unread rows.

Pass `extra_body={"sliding_window_mode": "off"}` to retain the full history.
The `"context"` mode instead retains `context_max_units` (24) recent units
plus up to `context_previous_max_tokens` (500) tokens of earlier model text.
The window configuration is fixed when the session is created.

Pass `extra_body={"allow_speech_interruption": true}` (default `false`) to let a
sampled listen on a unit that carries the user's speech end the model's turn
instead of being rewritten to `tts_bos` and, with `auto_response`, close the
active response after any speech the unit still carries has drained, whether or
not the unit also holds an earlier `<|turn_eos|>`; it is fixed
when the session is created.

In automatic MiniCPM duplex sessions (`extra_body.auto_response=true`),
`response.cancel`, `output_audio_buffer.clear`, and explicit or speech-overlap
barge-in end the current response while keeping the original Thinker request,
epoch and retained context. The server queues a text-only turn-end control followed by
forced listening. Already submitted inputs finish in order; subsequent inputs
continue on the same stream. Late text/audio from the cancelled answer is
discarded. A later answer receives a new response ID, so clients should discard
cancelled output by response ID rather than treating the whole epoch as dead.
An unforced text append or an explicit audio commit with `create_response: true`
creates the next response even while the model is confirming the interruption.
Clients can cancel it immediately, and its ID stays the same when its answer
arrives. Once input and playback have drained, each clear receives one
`output_audio_buffer.cleared` acknowledgement. This also applies after a
text-only reply fails, a cancellation finishes, or the model only listens
without opening a reply. If input or speech handed to TTS is still pending,
the server acknowledges the clear and queues the interruption.

When the Thinker tracks a replayable window, interruption can remove a
contiguous tail of unplayed assistant speech from its KV cache. The server
keeps the entire last unit whose playback has started according to
`playback.ack`. Until the first acknowledgement, it keeps units that have
already emitted audio. If the client hard-truncates the latest response after
`response.done`, a subsequent interruption uses that cutoff even if a larger
playback ACK arrives later. It drops unplayed synthetic silence units and replays
real input from the removed tail as listen-only units. The scheduler can
truncate the cache in place or rebuild the retained prompt from cached
embeddings. Normal sliding-window eviction still applies.

These interruption commands also retain partial PCM buffered before the
interruption, including explicit `barge_in`. For example, 250 ms buffered
before `barge_in` can combine with 750 ms sent afterward into the next
1000 ms input unit. Send `input_audio_buffer.clear` separately to discard
that unsubmitted audio while retaining the resident Thinker request.

If the ordered interruption control cannot be submitted (including when a
preceding append is rejected), the server falls back to destructive
cancellation. It advances the epoch and sends `input_audio_buffer.cleared`,
rather than suppressing all subsequent replies
while waiting for a control that never reached the model. Input queued behind
the failed control is cancelled too; clients may submit it again afterward.

`input.cancel`, manual response sessions, context invalidation and session
teardown retain the destructive cancellation path. On a locally managed
Stage-0 replica, its replacement re-prefills the accepted Thinker context before
processing its first input, including the processed rows of an unfinished
unit. If the first new input is unforced text or carries a delegated tool
result, it can open a reply on that same unit. In `"off"` mode, if the
full prefix and new input leave insufficient
room to sample within the model context limit, the session ends with
`context_length_exceeded`. The session keeps the snapshot
on its Stage-0 replica until replacement or session cleanup. Model text can
include speech the client has not played yet, and a new response can return to
the interrupted topic. A replica failure still ends the session.

An independently hosted Stage-0 replica uses the bounded handoff in `"basic"`
and `"context"`: the same replica can offer completed units for 10 seconds
from the abort, subject to a limit of 32 waiting windows. In `"off"` mode this
deployment starts the replacement from the system turn and reference audio.

Constructor options: `reconnect` (a `ReconnectPolicy`, default five
attempts with 0.25–4 s jittered backoff; `None` disables auto-resume),
`heartbeat_interval_s` (default 30 s; `None` disables the lease heartbeat),
`handshake_timeout_s`, and `connect` (a custom transport factory, used by
tests and benchmarks). The session id is allocated by the server and becomes
`client.session_id` once `session.created` arrives; a client cannot choose
it. Resume is supported only as automatic reconnect within the same
`DuplexClient` instance (see [Reconnect and resume](#reconnect-and-resume));
re-attaching from a new client or process requires the wire-level
`session.resume` handshake (`resume_token`,
`last_received_server_event_seq`), which this client does not expose.

### Stream audio and commit a turn

```python
from vllm_omni.clients.duplex import read_pcm16_wav

question = read_pcm16_wav(Path("question_16k.wav"))
await client.stream_pcm(question, chunk_ms=100)      # paced 100 ms appends
await client.commit(create_response=False)           # the model decides listen/speak
```

`stream_pcm` slices PCM into `chunk_ms` appends and paces them in real time
(`realtime=False` sends as fast as possible). `append_audio` sends one chunk
and accepts `is_speech` and `video_frames` (base64 JPEG/PNG strings riding
the append that closes a one-second model unit — data URLs are accepted and
their prefix stripped; `stream_pcm(video_frames=...,
stacked_video_frames=...)` interleaves a frame track automatically and
returns the number of frames sent). A turn is ended with `commit`, never by
a flag on the append.

`commit` seals the buffered utterance into a user item. With the default
`auto_response=True` a commit lets the model respond; pass
`create_response=False` to leave the listen/speak decision entirely to a
model-native session, or set `auto_response=False` in the config and call
`client.send({"type": "response.create"})` when you want an answer. In the
model-native lane the audio is already streaming into the model before the
commit, so the model may start answering — or emit a listen decision —
without any commit at all.

### Consume responses

`responses()` demultiplexes the event stream into one `ResponseHandle` per
assistant response. A model listen decision surfaces as an already-finished
handle with `decision == "listen"`.

```python
async for response in client.responses():
    if response.decision == "listen":
        continue                                   # the model kept listening
    async for chunk in response.audio():           # decoded PCM16 at 24 kHz
        play(chunk)
        await client.ack_playback(response.played_ms, response_id=response.response_id)
    await response.wait()
    print(response.transcript, response.done_event.raw["response"]["status"])
    break
```

`ResponseHandle` exposes `response_id`, `decision` (`"speak"` / `"listen"`),
the accumulated `transcript` and `text`, `played_ms`, `created_event`,
`done_event`, `finished`, `audio()` and `wait()`.

`ack_playback(played_ms, response_id=..., committed_ms=...)` reports the
cumulative playback position. Call it while audio plays: with the MiniCPM-o
preset's `playback_commit_policy="ack_only"` the assistant turn enters the
conversation history only as far as you acknowledge it, which is what keeps
history truthful after an interruption. `acknowledge_collected_playback(client,
collector)` acknowledges everything an `EventCollector` has received, which is
what the example and the benchmarks do at the end of a turn.

Audio without a transcript can still be acknowledged after the response ends
or is cancelled. If its ACK arrives before a later input, an empty assistant
message preserves the turn boundary. A late ACK can update playback without
appending the old turn after the newer input. Neither case commits answer text
(`history_committed` remains false); a full ACK releases the response's pending
playback and history state. While an older response is still draining audio,
an ACK that catches up with the audio sent so far keeps its playback and history
snapshot alive, including when its transcript is temporarily empty. Later text
and audio still belong to that response. Cleanup requires both output completion
and either a full playback ACK or an explicit hard truncate, in either order: if the ACK arrives first, the terminal
output applies that saved progress to the final transcript and releases the
response without requiring another ACK. Ordinary partial playback retains the
response for a later ACK. An explicit truncate stops playback at its cutoff and
does not require acknowledging the discarded audio. Without calibration, text
timing marks remain available for later, stricter item truncation. When usable
alignment is unavailable, only the stored history prefix and cutoff survive.
Subsequent progress ACKs cannot change finalized history or restore unheard text.
When history calibration is enabled, its bounded cache retains the evidence
needed for prefix correction until retirement, including hard-capped replies.
Cancellation does not mark unfinished audio as fully generated;
it never credits an entire unaligned transcript merely because playback caught
up with the chunks sent before cancellation.

### Interrupt

```python
await client.cancel_response()        # cancel the active response; native MiniCPM retains its epoch
await client.clear_input()            # drop un-committed input audio
```

In the model-native lane you usually do not need either: keep streaming
microphone audio while the assistant speaks and the server's overlap policy
decides — a short remark is acknowledged, meaningful overlap is deferred to
the turn end, and on models that advertise `supports_barge_in` (MiniCPM-o
4.5) the in-flight response is cancelled. Each decision is reported as an
`overlap.decision` event. `cancel_response` and `clear_input` compose a
client-forced barge-in for clients that run their own VAD.

### Work with raw events

`events()` (or `async for event in client`) yields every server event from
now on as a typed `DuplexEvent` (`SessionCreated`, `ResponseCreated`,
`AudioDelta`, `TranscriptDelta`, `TextDelta`, `ListenDecision`,
`SpeakDecision`, `ResponseDone`, `SessionClosed`, `SessionExpired`,
`ErrorEvent`, and `ConnectionResumed` after an automatic resume; unknown
types arrive as plain `DuplexEvent`). Common accessors are `type`,
`event_id`, `session_id`, `response_id`, `item_id`, `server_event_seq`,
`audio` (decoded bytes), `text`, and `raw` (the wire dict).
`wait_for("response.done", timeout_s=30)` blocks for the next event of the
given type(s), and `send({...})` is the escape hatch for any client event
the wrapper does not have a method for (`response.create`,
`conversation.item.create`, `conversation.item.truncate`, ...); it returns
the stamped `event_id`.

### Reconnect and resume

On a transport drop the client reconnects with the `ReconnectPolicy` backoff
and sends `session.resume` from the last acknowledged `server_event_seq`.
Replayed events are deduplicated, consumers see one `ConnectionResumed`
event, and `client.resume_token` is refreshed. The
server keeps a detached session alive for `disconnect_grace_s` (30 s by
default); after that a resume fails with `session_resume_expired`. Resume is
gated by `capabilities.supports_session_resume` (MiniCPM-o 4.5 and Nemotron
VoiceChat: yes; PersonaPlex: no). With `reconnect=None` the same drop surfaces
as `DuplexSessionClosedError`.

### Errors

Server `error` events are delivered as `ErrorEvent` (with `code`, `message`,
`related_event_id`) and raised as `DuplexProtocolError` from the awaiting
call; transport failures raise `DuplexConnectionError`; a session that ends
while you are awaiting it raises `DuplexSessionClosedError`. All three derive
from `DuplexClientError`.

### Output limits and slow consumers

Deployment settings under `duplex_session` bound each session's pending
output: `max_pending_output_bytes_per_session` defaults to 2 MiB and
`max_pending_output_events_per_session` to 512 events. Bytes count compact
Realtime JSON, including base64 audio, not decoded audio. The limits apply
to both WebSocket delivery and direct Python handles, not to replay journals
or client playback queues.

Exceeding a limit fails the active response without committing its partial
text to history, then closes only that session. If overflow occurs while a
completion is being queued, its not-yet-queued `response.done` becomes failed
with the same identity and output, and its response history entry is removed.
An ending already accepted by the buffer is not replaced or followed by a
second ending. Open a new session to continue; the closed session cannot be
resumed. The notifications use these fields:

| Event | Field values |
| --- | --- |
| `error` | `error.type: "rate_limit_error"`, `error.code: "output_backpressure"` |
| `response.done` (active response or not-yet-queued ending) | `response.status: "failed"`, `response.status_details: {"type": "failed", "reason": "output_backpressure"}` |
| `session.closed` | `reason: "output_backpressure"` |

Queued audio for the affected response is removed. Previously queued non-audio
events retain their order, but newly emitted ordinary events, including
audio/text, content-part and output-item completion markers, are suppressed.
Clients must therefore handle closure without waiting for every completion
marker. Errors and response endings have an extra 64 KiB / eight-event reserve;
if that also fills, either notification may be omitted. Closure has its own
independent slot. A closure notification exceeding 4 KiB is compacted to
`reason: "close_details_exceed_output_limit"` with empty details, preserving
the event type and identity. One event held by the consumer is outside the
queued budget; audio already sent still requires the client to stop playback.

### Tool calls: results, deadlines and cancellation

A native-duplex model may emit a function call at any point in its token
stream. The runtime never executes it: it projects the call to the client as
`response.function_call_arguments.done` with a `call_id` (plus the projected
`item_id` / `response_id`) and waits for the client to send the result back as
a `conversation.item.create` item of type `function_call_output`. Between those
two events the call is *pending*, and it settles exactly once:

| Terminal state | When |
| --- | --- |
| `accepted` | the result was admitted and the item was created |
| `timed_out` | the deadline passed (only when `tool_result_timeout_s` is set) |
| `cancelled` | the session's epoch advanced (an effective barge-in or `input.cancel`), or the client sent `function_call.cancel` |

`output_index` on a call's events is its position in that response's final
`output`: `0` when the call has its own response, otherwise `1` and up in
publication order, after the assistant message at `0`.

Admission is authoritative per session, and it is about the *call*, not about
conversation history: only a call this session exposed can be answered, and only
while it is still pending. A result for an unknown `call_id`, for a call the
client imported into history itself, for a call that already settled, or for a
call left behind by a cancelled epoch is refused with
`invalid_function_call_output`, carrying the client `event_id` as
`error.event_id` and `param` `item.call_id` (unusable identity) or
`item.output` (duplicate or cancelled). Refusals never mutate the call: a plugin
that rejects a result (for example an over-full tool-result queue) leaves the
call pending so a corrected or repeated result for the same `call_id` is still
admissible. A `call_id` is never rebound to a newer call, so a late result
cannot answer a later one.

Cancelling an epoch (a supported barge-in, or `input.cancel`) refuses any
pending result and also retires a result the model had already accepted but not
yet consumed on a frame; the next epoch cannot speak it. Retiring keeps the
model's monotonic consumption cursor, so a result taken into model state once is
never applied twice. If a plugin cannot retire its queue, the session closes
(`tool_result_retirement_failed`) rather than risk speaking a cancelled result.

`tool_result_timeout_s` is optional, per session, and disabled by default. Set it
in `extra_body` at session open (a top-level session key is accepted too, like
`idle_timeout_s`); it must be a positive, finite number. It cannot be changed by
a later `session.update`, because calls may already be pending under the old
deadline (`tool_result_timeout_update_unsupported`):

```json
{
  "type": "session.update",
  "session": {"extra_body": {"auto_response": true, "tool_result_timeout_s": 30}}
}
```

The deadline is measured on the session's monotonic clock from the moment the
call is exposed. A result that arrives strictly before it is accepted; one that
arrives at or after it is refused (`invalid_function_call_output`,
`param: "item.call_id"`). The expiry timer and result admission each settle
the call as timed out at most once, and that settlement emits one `error`
with `code: "tool_result_timeout"` naming the expired `call_id`. When
admission settles it, the correlated `invalid_function_call_output` is also
present. The notices have no promised order. No business result is fabricated,
and input keeps flowing. If the model emits a different call in the same
session, including the same turn, that call can be answered normally; an
identical call is refused as described under "Repeated calls". Closing the
session disarms every pending deadline.

This deadline settles the session ledger and rejects late results. It does not
by itself make the model abandon a call or guarantee that it emits another one;
the notice and repeat guard below address that, and how a model responds to a
notice depends on the model.

**Ending a call from the client.** Send `function_call.cancel` to end one pending
call. `reason` is `cancelled` (the default) or `failed`. Report a failed tool
this way rather than sending its error as `function_call_output`: the session
cannot tell an error string from a result, and would pass it to the model. A
`call_id` that is unknown or already settled gets `invalid_function_call_cancel`.

**Knowing a call ended.** Every call that ends without a result produces
`duplex.function_call.settled`, whose `event` body carries `call_id`, `state`
(`timed_out` or `cancelled`), `reason` (`timeout`, `epoch_cancelled`,
`client_cancelled` or `client_failed`) and `epoch`. Stop the tool and discard its
result when this arrives.

**Repeated calls.** A pending, timed-out or cancelled call blocks later calls with
the same name and arguments, compared as JSON so key order does not matter. A
blocked call is not published or recorded; the client gets
`duplex.function_call.suppressed`, whose `event` body carries `name`, `arguments`,
`blocked_by_call_id`, `blocked_by_state` and `epoch`. A retry with different
arguments is not blocked.

A pending call blocks only until it settles, and the model gets no notice, because
its result may still arrive. For a timed-out or cancelled call,
`extra_body.function_call_retry_policy` sets when the block lifts. It is fixed at session
open.

| Value | Meaning |
| --- | --- |
| `user_turn` (default) | The next user turn lifts the block, on models with `capabilities.clears_function_call_block_on_user_commit`. On other models it lasts for the session, because they have no reliable user-turn boundary. |
| `never` | The block lasts for the session. |

The session object reports the effective value as `function_call_retry_policy`, so a client can see when `user_turn` behaves as `never`.

**Notices.** The session also shows the model a fixed status saying the call did
not complete, through the plugin hook `runtime_config_for_abandoned_tool_call`.
It never contains client text.

| Model | How the model sees it |
| --- | --- |
| AURA | A timeout, client failure or client cancellation fills the call's place in the batch with a notice. The notice does not start a response. |
| Qwen3-Omni | As a tool message on the next prompt, for every reason except a suppressed repeat. A notice does not start a response by itself. |
| Nemotron VoiceChat | On the function channel of the open request. After an epoch cancellation the model is told only if it repeats the call. |
| JoyAI-VL-Interaction | As a delegated result on the next observation. After an epoch cancellation the question does not resurface, and the model is told only if it asks again. |
| Realtime-Venus Omni | As a `<backend>` result on the next native input unit. After epoch cancellation, the notice is sent only if the model repeats the call. |

**Interruptions.** `extra_body.function_call_interrupt_policy` sets what an epoch advance
does to pending calls. It is fixed at session open. With `cancel` (the default),
they settle as `cancelled`. With `keep`, they stay pending and can still be
answered, so only the deadline, `function_call.cancel` or close ends them. A result
already accepted follows the model's existing retirement rules either way.

**Discovering what a model supports.** `capabilities` reports these fields. The
model sets them; a client only reads them.

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `tool_mode` | string | `none` | Which tools a session may declare |
| `function_call_output_continuation` | string | `none` | What the client does after `function_call_output` for the model to use the result |
| `max_tools` | integer or `null` | `0` | Most tools one session may declare, or `null` for no model limit. More is refused with `too_many_tools`. |
| `clears_function_call_block_on_user_commit` | boolean | `false` | Whether a committed input is a user turn, so `function_call_retry_policy: user_turn` can lift a block. When it is `false`, the session applies `never` and reports that as `function_call_retry_policy`. |

`tool_mode` values:

| Value | Meaning | Models |
| --- | --- | --- |
| `none` | The model has no tool support. Non-empty `tools` is refused with `tools_unsupported`. | MiniCPM-o, PersonaPlex |
| `declared` | The client defines the tools. The model reads their name, description and parameters in its prompt and calls them by name. | AURA, Qwen3-Omni, Nemotron VoiceChat |
| `delegate_only` | The model has one built-in function, `delegate`, which hands a plain-language question to the application. Other tools are refused. | JoyAI-VL-Interaction, Realtime-Venus Omni |

`function_call_output_continuation` values:

| Value | What the client does after `function_call_output` | Models |
| --- | --- | --- |
| `client_response_create` | Return all successful results and wait for `duplex.function_call.settled` for each timeout, client failure or client cancellation. Once the current response has ended, send one bare `response.create` before the next user turn. | AURA |
| `client_response_create` | Send `response.create`. The model is turn-based, and the result is used in the response that event opens. Without it, the result waits for the next user turn. | Qwen3-Omni |
| `automatic` | No `response.create`. The result is fed into a later frame of the running request. Keep streaming input or silence for native model time. | Nemotron VoiceChat, Realtime-Venus Omni |
| `next_observation` | Nothing more. The next camera commit carries the result. To have it spoken, send a short user turn such as "Answer now with the result you received." | JoyAI-VL-Interaction |
| `none` | Not applicable: the model has no tool support. | MiniCPM-o, PersonaPlex |

Non-empty `tools` on a `none` model is refused with `tools_unsupported`.
`tool_choice` other than `auto` is refused with `unsupported_tool_choice`, because
no duplex model honours it.

Qwen3-Omni and Nemotron VoiceChat can emit a function name outside the
declared `tools`. The server publishes the call so the client can settle
it. Only register handlers you intend to run. If the client cannot handle
a call, send `function_call.cancel` with its `call_id` and `reason: "failed"`.
`DuplexToolRunner` does this automatically when no handler matches the name.

**Client library.** `DuplexClientBase.send_function_call_output` and `cancel_function_call`
send these events. `vllm_omni.clients.tool_calls.DuplexToolRunner` runs each tool
in its own task, so audio keeps streaming. A handler must return a `str`: anything
else is reported as a failed tool, so serialize structured output yourself. The runner reports failures with `function_call.cancel`, stops a tool when its call settles, and
sends `response.create` only when the model needs it. Pass `function_call_session_defaults()` as `extra_body` when
opening the session to keep pending tools across an interruption.

```python
from vllm_omni.clients.duplex import DuplexClient, SessionConfig
from vllm_omni.clients.tool_calls import DuplexToolRunner, function_call_session_defaults

async def get_weather(arguments: dict[str, object]) -> str:
    return "25C"

config = SessionConfig(extra_body=function_call_session_defaults())
async with DuplexClient("ws://127.0.0.1:8099/v1/realtime", model="Qwen/Qwen3-Omni-30B-A3B-Instruct", config=config) as client:
    await DuplexToolRunner(client, {"get_weather": get_weather}).run()
```

Failed result writes stay available in `runner.undelivered_results`, with the
exception in `runner.delivery_errors`. After reconnecting to the same session,
await `runner.retry_result(call_id)` in an application task while `run()` keeps
consuming events. The handler is not executed again. Transport success does not
acknowledge server acceptance. Follow-ups wait for generation and, with
`ack_only`, playback acknowledgements. Playback ACKs remain the application's job.
An acknowledged hard truncate (`truncate=true`) releases that response's playback
gate once generation ends, without requiring another full ACK. Later stale ACKs
cannot restore its playback debt.

If the result write succeeds but its required `response.create` write fails,
`runner.pending_continuations` retains the call ID and
`runner.continuation_errors` exposes the error. After transport recovery, await
`runner.retry_continuation(call_id)` while `run()` consumes events. This retries
only the follow-up, without rerunning the handler or resending the result.
Settling the call removes its recovery state. A failed write can still have
reached the server, so the application must decide when a retry is safe.

#### Command-line example

With the serving environment active, start Qwen's duplex server:

```bash
vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --omni \
  --deploy-config vllm_omni/deploy/qwen3_omni_duplex.yaml --port 8099
```

In your working directory, define an async tool and its declaration:

```bash
cat > tool_handlers.py <<'PY'
import json

async def add(arguments):
    return json.dumps({"sum": arguments["a"] + arguments["b"]})
PY
cat > tools.json <<'JSON'
[{"type":"function","name":"add","description":"Add two numbers",
  "parameters":{"type":"object","properties":{"a":{"type":"number"},
  "b":{"type":"number"}},"required":["a","b"]}}]
JSON
```

Run the client in another terminal, from the directory containing those files:

```bash
PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" \
python -m vllm_omni.clients.tool_calls \
  --url 'ws://127.0.0.1:8099/v1/realtime?duplex=1' \
  --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
  --tools-json tools.json --handler add=tool_handlers:add \
  --prompt 'Use the add tool to add 12 and 30.' --timeout 30
```

The client prints JSON events until the timeout or session closure. Repeat
`--handler NAME=MODULE:ASYNC_FUNCTION` for more tools, and add their declarations
to the JSON list. Handlers must return strings. The example requests text output,
so audio playback and ACKs are not needed. List all flags with:

```bash
python -m vllm_omni.clients.tool_calls --help
```

For native input, replace `--prompt` with `--input-wav` (mono PCM16, 16 kHz),
or `--initial-user-text` on a model that supports initial text seeding. These
modes stream silence after the supplied input until the timeout, so tools run
alongside incoming audio and native models can continue their answer. Native
input requests text and audio; use `--output-wav answer.wav` to save the speech.
For offline probes, `--ack-collected-audio` explicitly simulates immediate
playback of received audio. Interactive applications must acknowledge audio
actually played. See the
[Venus tool examples](gh-file:recipes/inclusionAI/Realtime-Venus.md#tool-execution)
for local arithmetic, inventory lookup and voice requests.

Deployment setting `duplex_session.max_tool_calls_per_session` (default 4096)
bounds the records one session may track, pending calls and settled tombstones
together, until it closes; it must be a positive integer. At the limit, a new
call is refused with `resource_exhausted` without being exposed to the client.
The session stays open: already pending calls can still receive results, and
audio processing continues. Records are not evicted and the budget is not
replenished until the session closes, preserving protection against call-id reuse.

### Measure latency

`EventCollector` accumulates events for assertions and metrics:

```python
from vllm_omni.clients.duplex import EventCollector

collector = EventCollector()
consume_task = asyncio.create_task(collector.consume(client))
commit_sent_at = time.monotonic()
await client.commit(create_response=False)
...
summary = collector.timing_summary(after_s=commit_sent_at, input_committed_at_s=commit_sent_at)
```

`timing_summary` prefers the server's per-response TTFT / TTFP from
`response_request_metrics` when `response.created` or an audio delta carries
them (`source: server_request_start_and_client_receive`); otherwise it falls
back to client-observed first-text / first-audio latency. It also reports
audio cadence, and, when the deployment attaches engine stage metrics to the
response events (the benchmark requests them with
`extra_body.return_stage_metrics=True`), per-stage engine metrics under `stages`
(keyed by stage id), with Stage 0 also available as `stage0_tokens`
(`ttft_ms`, `tpot_ms`, `itls_ms`). The `stage_metrics` mapping retains each stage's
final cumulative raw snapshot for benchmark aggregation, including fields such
as `num_tokens_out`, `vllm_ttft_ms`, and `stage_gen_time_ms`. Pass `response_id`
to scope these snapshots to one assistant response in a multi-turn session.
It reports raw measurements only —
derived metrics such as the audio RTF are computed by the caller from
`audio_generation_ms` / `audio_duration_ms` (the benchmarks use
`vllm_omni.metrics.definitions.compute_audio_rtf`), keeping metric
definitions out of the dependency-free client. `audio_bytes(response_id)`, `count(type)`,
`errors()`, and `first_received_at(type)` cover the common assertions; the
`openai-realtime-duplex` benchmark backend (`vllm-omni bench serve`) is built
on the same helpers.

## Using the Python API

`vllm_omni.entrypoints.duplex_omni.DuplexOmni` is the in-process Python API
of a duplex model: sessions run inside the engine, and the class only opens,
resumes and closes them and pipes typed commands in and typed events out
through a `DuplexSessionHandle`.

```python
from vllm_omni.engine.duplex.commands import AppendAudio, Commit
from vllm_omni.engine.duplex.events import AudioDelta, ResponseDone, SessionClosed
from vllm_omni.entrypoints.duplex_omni import DuplexOmni

omni = DuplexOmni(model="openbmb/MiniCPM-o-4_5", trust_remote_code=True)
async with await omni.open_session({"modalities": ["audio", "text"], "ref_audio": ref_audio_data_url}) as session:
    async def consume():
        async for event in session.events():          # typed DuplexEvent objects
            if isinstance(event, AudioDelta):
                play(event.audio)
            elif isinstance(event, ResponseDone):
                break                                  # one turn is enough here
    task = asyncio.create_task(consume())
    await session.submit(AppendAudio(audio=pcm16_bytes, format="pcm16", sample_rate_hz=16000))
    await session.submit(Commit())
    await task
# leaving the block closes the session (the last event is SessionClosed)
```

`open_session` takes a `DuplexSessionConfig` or the same Realtime `session`
object the WebSocket handshake takes; the session id is always allocated by
`DuplexOmni`. `DuplexSessionHandle` offers `submit(command)` plus one
convenience wrapper per command (`append_audio`, `commit`, `create_response`,
`cancel_response`, `barge_in`, `ack_playback`, `update`, `create_item`,
`delete_item`, `truncate_item`, `heartbeat`, ...). `events()` is a
single-consumer async iterator that ends after `session.closed` /
`session.expired`; rejected commands come back as `ErrorEvent`s on it.
Every event renders the wire JSON with `to_realtime()`, so anything written
against the WebSocket protocol works unchanged on the typed stream.
If opening fails, the abandoned handle is closed. Late engine events do not
reopen a locally closed handle.

### Record a session's actions

A session opened with `action_capture: true` (and optionally `seed`, an
integer) records every action the model samples: token ids, the log-probability
under the policy's pre-truncation distribution, the forcing provenance, the
input unit each action answered, and the sampling parameters and derived seed in
effect. Both fields are fixed when the session opens; a `session.update` that
changes either is rejected with `action_capture_update_unsupported`, and the
model must advertise `capabilities.supports_action_capture` (the deployment
gate `duplex_session.allow_action_capture` can veto it) or the open is rejected
with `action_capture_unsupported`. With capture off the session behaves exactly
as before.

Records are retrieved in process after the session has closed: once
`session.events()` has yielded `session.closed`, call
`omni.collect_action_records(session_id)` repeatedly until it raises
`DuplexSessionError` with code `action_capture_not_retained`; each call returns
one sealed `DuplexActionRecordSet` (one per response or listening period,
most recent first); a collect on a session that is still open is rejected with
`action_capture_session_open`. A session that ended mid-response returns its partial set
with status `truncated_close`, `truncated_interruption` or `truncated_cancel`.
A capture failure (an invalid or lost payload) closes the session with the
`action_capture_invalid` error; the engine never silently degrades to off. The
contract is specified in
[Duplex Action Capture](../design/feature/duplex_action_capture.md).

`vllm_omni.clients.inline_duplex.InlineDuplexClient` wraps a `DuplexOmni`
behind the `DuplexClient` API, so the same application code runs in-process
(no server) or over the network:

```python
from vllm_omni.clients.inline_duplex import InlineDuplexClient
from vllm_omni.clients.minicpmo_4_5 import create_duplex_session_config

config = create_duplex_session_config(ref_audio=audio_data_url(Path("reference_voice.wav")))
async with InlineDuplexClient(omni, model="openbmb/MiniCPM-o-4_5", config=config) as client:
    await client.stream_pcm(question)
    await client.commit()
    async for response in client.responses():
        ...
```

`examples/online_serving/barge_in_client.py --inline` drives the barge-in
scenario this way. The inline client has no transport, so it has no
reconnect, resume, heartbeat or event-acknowledgement machinery.

## API Reference

This section is the complete wire contract of `/v1/realtime?duplex=1`: how
the dialect relates to the OpenAI Realtime protocol, which surfaces each
model's capability flags gate, a catalogue of every client-to-server and
server-to-client event, and a JSON example for each. `DuplexClient` speaks
exactly this contract; raw WebSocket clients (any OpenAI Realtime client, or
your own) can use it directly. The ordering and cardinality rules behind it
are specified in the normative contract section of
[Full-Duplex Runtime (MiniCPM-o 4.5)](../design/fullduplex.md); a
compatibility change must update this section together with that table and
its protocol tests.

### Endpoint and transport

The endpoint is `ws(s)://<host>/v1/realtime`. On a deployment whose pipeline
declares a `duplex_plugin` and whose deploy configuration declares
`session_mode: duplex`, a bare connection is already a duplex session, so a
stock Realtime client needs no vendor query parameter. Use `?duplex=1`
(`1`, `true` or `on`) to require native duplex.

Use `?duplex=0` (`0`, `false` or `off`) to select the
[turn-based Realtime handler](realtime_openai_duplex_api.md) on a duplex
deployment that serves chat. Deployments without a chat handler, including
session-only deployments, return `Realtime API is not available`.

For native duplex, supplying `model` in the URL starts a default session
before the first client event. Set `autostart=0` or `resume=1` to defer
that step. Send `session.update` to open a new session with your settings
or `session.resume` to resume an existing session.

Every message is one JSON object per WebSocket
text frame, discriminated by `type`. Inbound events are applied in arrival
order through one per-session mailbox; outbound events preserve that order
and carry a monotonically increasing `server_event_seq`, which is the replay
cursor for `session.resume`. Client events may carry an `event_id`, echoed in
`error.error.event_id` when the event is rejected.

Session identity is the server-allocated `session_id` (`duplex-<uuid>`,
announced in `session.created`; a `session_id` the client puts in the session
object is ignored, and ids are never reused); `attachment_generation`
names the current socket. The `epoch` advances on destructive cancellation,
including `input.cancel`. Automatic MiniCPM sessions retain the epoch across
`response.cancel`, `output_audio_buffer.clear`, and barge-in when the resident
interruption succeeds. The `turn_id` counts committed model turns.
The `response_id` (item id `item_<response_id>`) names one assistant utterance.

**Tier** in the tables below: **1** means identical to OpenAI Realtime in
name and semantics; **2** means an OpenAI event name carrying vLLM-Omni
extensions that a stock OpenAI client ignores; **3** means vLLM-Omni only,
with no OpenAI counterpart.

### Capability negotiation by model

Output availability is deployment-specific. `capabilities` includes
`supported_output_modalities` and `default_output_modalities`. Omitting both
`modalities` and `output_modalities` uses the deployment defaults. Explicit
lists must be nonempty and contain `text` and/or `audio`. Names are
case-insensitive and normalized to lowercase, so `["Audio", "Text"]` remains
accepted by speech deployments. Duplicate entries after normalization and
non-list values are rejected explicitly. If both aliases are supplied they
must agree after normalization. A request for unavailable output fails with
`unsupported_output_modality` at session open, `session.update`, or
`response.create`, including the inline Python API. Rejected updates preserve
the current configuration and rejected output requests allocate no model work.

A deployment with one final text stage defaults to `text` and disables playback
ACKs, audio truncation, and inter-stage handoff. Synthesis-only `voice` and
non-default `speed` fail with `unsupported_parameter`; audio format defaults
remain accepted for client compatibility. Text replies commit the emitted text
without playback ACKs even under `ack_only`; cancellation retains the emitted
prefix and discards stale output. Whitespace-only replies are not stored as
assistant turns; meaningful text retains its emitted whitespace verbatim.
On text-only deployments, when a reply starts before its input commits,
history places the owning input before that reply and subsequent input
after it. A terminal native LISTEN uses the same history policy as normal
completion, including when the continuation budget is exhausted;
`conversation: "none"` keeps its text out of history and releases
zero-audio response state without an ACK.
The unconditional playback-policy bypass applies to deployments without audio
output. On speech deployments, text replies with zero generated/sent audio and
no audio-completion dependency commit without an ACK. Text that depends on
complete audio follows alignment and playback checks. A text modality override
alone does not implement per-request TTS skipping.
Targeted playback ACKs for text-only items
and audio truncation on text-only deployments fail with `unsupported_operation`
without modifying history. The default MiniCPM three-stage deployment continues
to advertise text and audio. `minicpmo_4_5_duplex_thinker_only.yaml`
advertises text only. Text arrives as `response.output_text.delta` events; a
delta does not mark a unit or reply boundary. `response.done` carries engine
metrics under `metadata.vllm_omni.stage_metrics`, and the first non-empty text
delta carries server TTFT under `metadata.vllm_omni.response_request_metrics`.
A reply that ends without audio (continuation limit, failure, cancellation, or
`conversation: "none"`) releases its playback state; uncommitted text is
discarded. A late ACK for it fails with `playback_item_not_found` (or
`unsupported_operation` on text-only deployments).

The event vocabulary is uniform, but several surfaces are gated by the
`capabilities` object the server returns in `session.created`; a client must
branch on those flags rather than on the model name. MiniCPM-o 4.5, MiniCPM-o 5.5 and
PersonaPlex are on the plugin contract today; the Nemotron VoiceChat column
records what its integration advertises once the follow-up PR ports it:

| Capability | MiniCPM-o 4.5 | MiniCPM-o 5.5 | PersonaPlex | Nemotron VoiceChat | Gated surface |
| --- | --- | --- | --- | --- | --- |
| `implementation_level` | `model_native_duplex` | `model_native_duplex` | `model_native_duplex` | `model_native_duplex` | model-owned `response.listen` / `response.speak` (constant: every duplex model is model-native) |
| `chunk_period_ms` | 1000 | 1000 | 80 | 80 | the model unit that `response.listen` decisions and camera frames align to |
| `supports_session_resume` | yes | yes | no | yes | `session.resume`, `session.resumed`, `session.replaced`, replay after a transport drop |
| `supports_barge_in` | yes | yes | no | no | `barge_in`, `turn.signal{event:"barge_in"}`, `overlap_policy=barge_in_on_speech`, `turn_detection.server_vad` |
| `supports_audio_truncate` | yes | yes | no | no | `conversation.item.truncate` and truncating `playback.ack` adjusting the stored assistant item |
| video input (`video_frames` on append) | consumed by Stage 0 | consumed by Stage 0 | ignored | ignored | omni camera track |
| text input (`input.text.append`) | incremental prefill | unsupported | unsupported | unsupported | `text` in `optional_input_modalities`; `auto_response: true` |
| tool calls | no | yes, declared | no | yes | `response.function_call_arguments.*`, `function_call` items |

Everything else in the catalogue — session lifecycle, heartbeat and event
acknowledgement, append/commit/clear, the response envelope, playback
acknowledgement, and the error envelope — behaves identically for every
model. Two PersonaPlex specifics follow from its capabilities rather than from
special-casing: a model with `supports_client_commit=false` auto-responds
without `extra_body.auto_response`, and `response.cancel` /
`output_audio_buffer.clear` restart its conversation context (a new Stage 0
request replays the voice/persona prefill).

### Session options that control model time

A few `extra_body` keys change how the server advances the model between
client inputs. They are model-neutral. `silence_continuation` and
`silence_continuation_max_lead_units` can be changed with any `session.update`;
turning `silence_continuation` off also stops a silence unit that was already
waiting for its slot. `clock` and the two `input_clock_unit_*` timeouts are set
when the session is created and cannot be changed afterwards, and `clock`
requires a model that supports it (see below).

| `extra_body` key | Default | Effect |
| --- | --- | --- |
| `silence_continuation` | `true` | `false` stops the server from feeding the model silence units of its own while a response is running. Use it when the client streams its microphone continuously (silence included), so the model only ever hears audio the client sent. |
| `silence_continuation_max_lead_units` | `2` (once `playback.ack` is received) | Bounds how many unacknowledged audio units synthetic silence continuation may run ahead of client `playback.ack` before pausing until `playback.ack` advances. Sessions that never send `playback.ack` remain uncapped when omitted. Once a session sends `playback.ack`, the adaptive cap stays active for the rest of the session and the client must continue sending incremental `playback.ack` updates while audio plays; clients that only acknowledge at `response.done` or want uncapped lookahead alongside ACKs must set `0` / `false` (or set a positive integer to enforce an explicit cap immediately). |
| `clock` | unset | `"input"` makes the session *input-clocked*: model time advances only with client input, and every client input is acknowledged once its outputs are out (see below). Set it when the session is created. |
| `unit_receipts` | `false` | Experimental. Set at session creation to observe model units on the default clock. Requires a plugin supporting unit completion. Mutually exclusive with `clock=input`. |
| `input_clock_unit_timeout_s` | `15` | Input-clocked sessions only: liveness valve, see [Timeouts](#timeouts). Set it when the session is created. |
| `input_clock_unit_max_s` | `60` | Input-clocked sessions only: maximum unit age, see [Timeouts](#timeouts). Set it when the session is created. |

#### Unit receipts on the default clock

With `extra_body.unit_receipts=true`, the server sends
`input_audio_buffer.unit_done` after a client audio unit completes. Its
`decision` is `listen` or `speak`. The cumulative `audio_end_us` excludes
server-generated silence and padding added when flushing a partial unit.
Continue sending audio at the usual pace. The session keeps its existing
commit, silence continuation and cancellation behavior. A receipt covers
output available for that unit, including any audio emitted by the vocoder.

#### Input-clocked sessions

By default a duplex session runs on wall-clock time: the client paces its
input in real time, and the server fills gaps with silence so a turn keeps
going. A client that drives the model from a simulation, an evaluation
harness or an offline batch job wants the opposite: the model should advance
exactly as fast as input arrives — faster than real time when input is
already available, not at all while the client pauses — and the client must
know which outputs were caused by which input, independent of timing.

`extra_body.clock = "input"` in the configuration that creates the session
(for a Realtime WebSocket client, the first `session.update`, which opens the
session) gives that contract:

- The server never invents input: silence continuation is off. If the client
  sends nothing, nothing happens.
- Idle handling and resources are those of any duplex session: the same
  idle window (`idle_timeout_s`, default 300 s) and engine lease
  (`idle_ttl_s`), and a client that pauses longer than that between inputs
  is released like any idle session. The clock adds no resource handling of
  its own.
- A client that disconnects releases its session as usual: it is closed at
  once, or, for a model that supports session resume, expired after the
  deploy's `disconnect_grace_s`. Close the session (`session.close`) when an
  episode ends.
- After a resume (`session.resume`, for a model that supports it) the
  journaled acknowledgements are replayed, and `session.resumed` carries
  `session.input_index`: the `input_index` of the latest input that reached
  the session when the resume was handled. The value is final only once the
  old connection's reader has drained: the server does not wait for it, so
  frames the old connection had already read but not yet handed to the
  session (for example while the client resumed before the server saw the
  old socket close, or while that reader was blocked on a slow append) can
  still be admitted after `session.resumed`, with higher indices, and are
  then acknowledged as usual. Inputs beyond `session.input_index` that never
  reach the session are lost with the connection (no error, no
  acknowledgement). To avoid sending an input twice, resend only those
  after `session.input_index` that are not acknowledged on the new
  connection once the old socket has been closed or replaced (the client
  closed it, or saw it closed).
- Every `input_audio_buffer.append`, `input_audio_buffer.commit` and
  `response.create` that reaches the session gets exactly one
  `input_audio_buffer.processed`, in input order (a teardown acknowledges all inputs still owed with one event that
  covers `first_input_index` .. `input_index`). It is sent only after every
  output that input caused has been sent:
  for each model unit the input completed, the model's decision has been
  taken and, if it spoke, the output the model emitted for that unit (its
  text and audio deltas, and `response.done` if the response ended in that
  unit) went out first. "Emitted for the unit" is what the model's plugin
  marks as the end of the unit's output; a model whose last stage streams
  across units can emit the end of a unit's audio later, as it does in
  real-time operation. That lag is model-specific: each model documents
  its own in its entry under *Input-clocked sessions*. A unit settled
  without waiting for its output (`cancelled`, `aborted`, `timed_out`; see
  below) is the one exception: its acknowledgement does not wait for that
  output.
- So the outputs of an input are bracketed by acknowledgements, up to that
  model-specific lag: they come after the acknowledgement of an earlier
  input and before the input's own.
  (Units are acknowledged in order, so an acknowledgement can also cover
  output of earlier inputs that was still pending. Events no input caused —
  errors for other commands, session lifecycle events — are not bracketed.)
  A client that sends one input, waits for
  its acknowledgement, and repeats, gets the same event sequence whatever
  its pacing, given deterministic sampling and the same concurrent load on
  the server: which other sessions share a batch changes the model's
  numerics, with or without the clock.

```json
{
  "type": "input_audio_buffer.processed",
  "event_id": "event_5c1e…",
  "audio_end_ms": 3200,
  "unit_end_ms": 3000,
  "input_index": 16,
  "trigger": "input_audio_buffer.append",
  "units": [{"end_ms": 3000, "decision": "speak"}]
}
```

| Field | Meaning |
| --- | --- |
| `audio_end_ms` | Total input audio the session had handled up to and including this input (on a teardown acknowledgement, all audio it handled): the client's input position. The refused audio of a refused input (`decision: "rejected"`) is not counted, so there it says where the audio the session kept ends; audio the session handled but discarded without submitting it is counted (see below). |
| `unit_end_ms` | Input audio covered by the settled model units (completed by the model, or settled as below) created up to and including this input. |
| `input_index` | 1-based position of the acknowledged input among this session's acknowledged inputs. |
| `first_input_index` | Only on the acknowledgement a teardown sends: it acknowledges inputs `first_input_index` .. `input_index` at once (see below). |
| `trigger` | Client event type acknowledged (on a teardown acknowledgement, that of input `input_index`). |
| `units` | Settled model units created up to and including this input that no earlier acknowledgement reported, oldest first: `end_ms`, `decision`, and `reason` for a unit settled as `cancelled`, `aborted` or `timed_out`. A unit of a later input that settled first waits for that input's acknowledgement. |
| `decision`, `reason` | Only on the acknowledgement of an input the session refused before any of it, or the rest of it, reached the model: `"rejected"` and the error code. |

For audio input, `unit_end_ms` never exceeds `audio_end_ms` (a unit of a
commit-based model that also retains video frames counts the retained bytes,
so the bound covers audio-only input buffers). The difference is the input
not covered by a settled unit: audio still buffered toward the next unit,
audio of units still open, and audio the session discarded without submitting
it — an append the overlap policy dropped or did not buffer, a silent chunk
skipped in turn mode (`response.listen` with `reason: "silence_or_noise"`),
audio cleared by `input_audio_buffer.clear` or a cancel, and a committed turn
settled before it was submitted. It is therefore not a measure of backlog;
step on the acknowledgements themselves.

`units[].decision` is the model's decision for a unit it completed —
`listen`, `speak`, or a model-specific label — or one of these values for a
unit that will produce no further model output:

| `decision` | When | `reason` |
| --- | --- | --- |
| `dropped` | The unit's audio never reached the model (its append was called off, or queued behind a failed append). | — |
| `cancelled` | A cancel cancelled the unit or called off its append: `response.cancel`, `output_audio_buffer.clear`, a barge-in (client `barge_in` / `input.cancel`, or an overlap barge-in decided by the server); or a committed turn deferred behind the active response was not submitted because a cancel ended that response or its audio was dropped (`input_audio_buffer.clear`, or a short interjection discarded while the model speaks). | `client_cancelled`, `output_audio_buffer_clear`, `barge_in`, `turn_detected`, `input_cleared` or `short_overlap_discarded` |
| `aborted` | The session ended (closed, expired, or failed) with the unit open. | The close reason, e.g. `client_close`, `idle_ttl_expired`, `runtime_append_task_failed`. |
| `timed_out` | A timeout settled the unit. | `no_progress` or `max_age` |

The acknowledgement of an input the session refused before any of it, or the
rest of it, reached the model carries the same two keys at the top level:
`decision: "rejected"` and `reason` = the code of its `error` (see the
contract below). Both keys
are absent from every other acknowledgement, and from a teardown
acknowledgement that covers several inputs.

A *model unit* is one submission to the model's first stage: what the model's
input buffer cuts from appends (`capabilities.chunk_period_ms`, e.g. a 1 s
chunk or an 80 ms frame) or, for a commit-based model, one committed turn.
Settling a unit only releases the acknowledgements: if the model's output
for a settled unit still arrives, it is sent as usual and stays that unit's —
it is never credited to the next unit (except output of a cancelled
response, which is dropped). This includes a unit settled before the model had even accepted it, and a
deferred committed turn whose slot timed out before the response it waited
for ended and submitted it.

Settling does not cancel or fence the unit: a timeout leaves the model
running it, and only a cancel stops it. So the output of a unit settled as
`timed_out` can arrive after the acknowledgement that reported it. This is
the only case in which output follows the acknowledgement of the input that
caused it. The unit's entry in `units` (`decision: "timed_out"` with its
`reason`) tells the client that the acknowledgement abandoned the unit rather
than following its completion: the client should expect that output may still
come, attributed to that unit.

Input clocking is available only for models whose plugin declares it
(`DuplexModelPlugin.supports_input_clock`), because the engine needs the
model's real unit boundaries to know when a unit's output is complete. On any
other model, a session with `clock: "input"` is refused with error
`input_clock_unsupported` — at session creation, or on a `session.update`
that sets it.

Models that support input-clocked sessions, and how each maps onto units:

| Model | Unit | Decision | A speaking unit is complete when | Input |
| --- | --- | --- | --- | --- |
| MiniCPM-o 4.5 | 1 s audio chunk (an append submits every whole chunk it completes) | Stage 0 `listen` ends the unit; any other Stage-0 segment end makes it a speaking unit | its Talker segment has ended and Code2Wav has emitted the chunk that flushes the unit's remaining codes (`tts_is_last_chunk`) | audio, with optional frames in the same append |

For a speaking MiniCPM-o 4.5 unit, the acknowledgement guarantees that the
unit's text (unless the unit has 5 or fewer codec frames in all, whose text
can follow with the next unit's audio) and all of its audio that the
vocoder could synthesise by then have been emitted. The last codec frames
of a speaking unit that does not end the turn are synthesised together with
the next unit's codes, because of the vocoder's lookahead and because a
remainder shorter than 5 frames is carried into the next unit's first
chunk, so that audio goes out after the unit's acknowledgement, exactly
when real-time operation emits it: usually 200–440 ms (p10–p90), measured
up to about 0.76 s, and it can exceed 1 s under concurrent load. There is
no structural bound on it. The next unit is a speaking unit of the same
turn because the model rewrites a `<|listen|>` sampled while the turn is
open to `<|tts_bos|>`; a model change that allowed a listen mid-turn would
let the tail wait across listen units. The unit that ends the turn is
flushed completely before its acknowledgement.

With `auto_response=true`, an input-clocked MiniCPM-o 4.5 session accepts
`video_frames` alongside audio in the same `input_audio_buffer.append`.
Manual commits and deferred appends support audio only in this mode. Send at most one frame group per model unit, aligned with that unit's
audio. The buffer queues frame groups in append order and attaches one group
per unit; its acknowledgement waits for that unit's output.
A frame-only append is refused with `invalid_input_modality` and acknowledged
as `rejected`: independent vision units have no audio-clock boundary.
Sessions without the clock retain their independent vision input support.

An input-clocked session never overlaps turns: a commit during a response
waits for that response, also on a model that otherwise runs concurrent turn
requests, and the session's advertised
`capabilities.supports_concurrent_turn_requests` is `false` accordingly.

##### Acknowledgement contract

- **An input that only buffers audio.** An append that does not complete a
  unit (it buffers part of one), and a commit or `response.create` that
  submits nothing, creates no unit: it is acknowledged as soon as the
  acknowledgements of the inputs before it are out (its `units` lists
  whatever settled since the previous acknowledgement, often nothing).
- **A unit built from several appends.** A unit belongs to the input that
  completes it: the append whose audio fills it, or the commit that flushes
  it. The appends that only buffered its earlier audio are acknowledged as
  inputs that only buffer audio. Their audio counts in `audio_end_ms` at
  once and in `unit_end_ms` only once the unit settles, so it is reported on
  the acknowledgement of the completing input. For example, with 1 s units,
  appends of 600 ms and 600 ms followed by a commit are acknowledged with
  `audio_end_ms` / `unit_end_ms` = 600 / 0 (no unit), 1200 / 1000 (the unit
  the second append completed, `end_ms: 1000`) and 1200 / 1200 (the
  committed rest, `end_ms: 1200`).
- **A commit with audio short of a unit.** A commit submits the audio still
  buffered as the turn's final unit, owned by the commit. The server never
  adds silence of its own; if the model needs whole units, its input buffer
  pads that final submission to its unit boundary (MiniCPM-o pads with
  zeros), as in a session without the clock. The padding is not client
  input: it counts in neither `audio_end_ms` nor `unit_end_ms`, and the
  final unit's `end_ms` is the end of the client's audio. A commit with
  nothing buffered submits nothing and is acknowledged as an input that only
  buffers audio. When a model ends a turn without speech by discarding its
  audio, that audio counts as discarded (see the field table).
- **An input that submits several units.** An append longer than one unit
  submits every whole unit it completes, and a commit that flushes a backlog
  may submit more than one unit. So may an append in which server
  `turn_detection` ends a turn without `auto_response`: each detected segment
  is buffered and its turn committed before the next segment, and those turns
  belong to that append. The input still gets exactly one
  acknowledgement, after all of them, and `units` lists each of them. (This
  needs a model whose input buffer can emit its backlog,
  `PcmAppendBuffer.prepare_backlog`; on a model whose buffer does not, an
  append submits at most one unit and the rest waits for later appends.)
  Audio short of a whole unit stays buffered for the next append; at
  teardown it is not submitted (`audio_end_ms` − `unit_end_ms` on the
  teardown acknowledgement). Keep appends no longer than one unit to get one
  unit per acknowledgement.
- **An input rejected with an error.** An append, commit or
  `response.create` the server rejects with an `error` event caused nothing,
  and is acknowledged like an input that only buffers audio, in its input
  order (after the acknowledgements of the inputs sent before it):
    - Refused before any of it reached the model: when the session admits
      it (`input_backpressure`, `invalid_input_modality`) or when it prepares
      an append's audio (`input_backpressure`, `invalid_input_modality`,
      `bad_audio`, `bad_event`). The acknowledgement carries
      `decision: "rejected"` and `reason` = the error code, and the refused
      audio is not counted in `audio_end_ms`. An append that server VAD split
      into segments can be refused from a later segment on (`input_backpressure`
      for a segment that does not fit): the segments before it stay buffered
      and counted, the segments after it are not tried, and the
      acknowledgement's `audio_end_ms` is where the kept audio ends. Send the
      input again from `audio_end_ms` on (for `input_backpressure`, after a
      short back-off) if the model should hear it.
    - Rejected while the session handles it otherwise (e.g.
      `input_audio_buffer_empty`, `commit_aborted`, or `input_backpressure`
      for audio a commit-based model already buffered): a plain
      acknowledgement; the `error` says why.
- **An input rejected before it reaches the session.** An event the server's
  transport layer rejects gets only its `error`: it is not acknowledged and
  is not assigned an `input_index`. This covers a frame that cannot be read
  as an event (`invalid_json`, `event_too_large`, or `bad_event` for a frame
  that is not an object with a string `type`), an event that cannot be
  translated (e.g. `bad_audio` for undecodable audio,
  `unsupported_audio_format`, `bad_event`), and an event the engine's request
  queue did not take (`engine_backpressure`). The client identifies it by the
  error's `event_id`, the `event_id` of the rejected client event (a frame
  that could not be parsed has none), so give every input an `event_id`.
  `bad_audio` and `bad_event` can also come from the session (above); a
  client that keeps one input in flight tells the two apart by whether an
  acknowledgement follows the error.
  Inputs sent after the session began closing are refused with
  `session_closed` and are not acknowledged either (see teardown below).
- **A commit deferred behind an active response.** A commit that arrives
  while the model is still responding is retained and submitted once the
  response ends; its acknowledgement waits for that turn. This holds on
  every model: an input-clocked session never starts a turn while the
  previous one is still speaking, also on a model that otherwise overlaps
  turns. If a cancel ends
  the response first, or the turn's audio is dropped before it is submitted,
  the turn is settled as `cancelled` and the acknowledgement is sent. A
  cancel that keeps the committed audio (`output_audio_buffer.clear`, an
  overlap barge-in) leaves it for the next commit, which merges it, or
  `response.create`, which submits it; that input's acknowledgement then
  waits for the turn.
- **Cancellation.** `response.cancel`, `output_audio_buffer.clear`, a
  barge-in and `input.cancel` drop all model output of the cancelled
  response (the cancelled epoch). The units still open from it, and the
  appends the cancel called off, are settled as `cancelled` right after the
  cancellation's own events, and the acknowledgements they held back are
  sent. Native MiniCPM automatic sessions retain submitted units and acknowledge
  them as their work finishes; cancellation filters their old response output
  without advancing the epoch. The turn-end control can appear as a listen
  boundary with the next acknowledgement, at the same input time as the
  preceding unit. The cancel command itself is not acknowledged.
- **Failure after acceptance.** An append that fails after the model
  accepted it does not leave its acknowledgement to the timeouts: the failure
  closes the session, so its unit is settled with the teardown below
  (`aborted`, `reason` = the failure, e.g. `runtime_append_task_failed`).
- **Teardown / abandoned input.** When the session ends with
  acknowledgements owed — `session.close`, an idle or disconnect expiry, a
  runtime failure — the open units are settled as `aborted` and all owed
  inputs are acknowledged by a single `input_audio_buffer.processed`
  (`first_input_index` .. `input_index`, or the input's own acknowledgement
  when only one input was owed), sent before `session.closed` / `session.expired`.
  Owed inputs include those the session received but had not handled yet. A
  teardown therefore adds at most one event to the session's output however
  many inputs were in flight. Inputs that arrive after the session began
  closing are not acknowledged, and no acknowledgement follows the terminal
  event. (An engine shutdown sends no events at all. A session closed for
  `output_backpressure` suppresses ordinary events, this acknowledgement
  included; see [Output limits and slow consumers](#output-limits-and-slow-consumers).)
- **Server VAD.** With server VAD turn detection in a committing session,
  the commit the server derives at a detected turn end is handled inside
  the append that carried it, so that append's acknowledgement waits for
  the committed turn like any unit the append submitted (its `units` lists
  the turn). In an auto-responding session server VAD derives no commit.

##### Timeouts

Two timeouts keep a client from waiting forever on a model that breaks the
unit contract. Both settle the unit as `timed_out`, and the server logs a
warning (at most one per session every 30 s; the rest at debug level). Each
must be a positive number of seconds, or `null` for the default: any other
value is refused with `invalid_duplex_runtime_config`.

- **No progress** (`input_clock_unit_timeout_s`, default 15 s): units are
  open and the session's model pipeline produced nothing at all for that
  long (client input does not restart this window; it starts when the
  pipeline was idle and gets work). The oldest open unit is settled
  (`reason: "no_progress"`) and the window restarts.
- **Maximum unit age** (`input_clock_unit_max_s`, default 60 s): a unit is
  still open that long after it was submitted, although the model keeps
  producing output (e.g. a final stage that never marks the unit complete).
  The unit is settled (`reason: "max_age"`). Raise it for models with very
  long responses.

The timeouts guarantee that acknowledgements keep coming, not throughput. A
settled speaking unit keeps its place for its final-stage output, which stays
its own when it arrives, so attribution stays correct. If that output never
comes, the speaking units after it in the same epoch wait for their own
timeouts too (slow, but each acknowledgement still follows its own outputs),
and the server logs a warning naming the unit. A cancel (`response.cancel`,
or a barge-in) recovers from this state: it starts a new epoch, settles the
open units of the old one as `cancelled`, and the units after it are no
longer queued behind the missing output. No other event signals the state.

The timeouts only settle units, which releases acknowledgements; they free no
resources. A Stage-0 submission that stalls keeps holding its session's
resources and engine lease exactly as in a session without the clock (the
lease's idle expiry does not run while a submission is in flight). They are
reclaimed by the existing session-level paths: `session.close`, or a
disconnect (including the socket's `idle_timeout_s`) and, for a resumable
model, its `disconnect_grace_s`.

A commit or `session.update` is applied only after the appends sent before
it, and the session handles nothing else (a cancel included) while it waits.
If such an append stalls (its submission to the model never finishes), the
command does not wait past the timeouts: once a timeout is due for an open
unit of that append, or of an append it is queued behind (at the latest
`input_clock_unit_max_s` after that unit was submitted), or one of them was
already settled by a timeout, the command is rejected as for a failed append
(`commit_aborted` / `session_update_aborted`; a `function_call_output` item
waiting for it is dropped, as after a failed append), and the
acknowledgements the timeout releases follow, after any output that arrived
before it. A timeout due for any other unit does not abort the command; it
is settled once the command is done, so while a command waits for a stalled
append, an older unit's no-progress settling can be delayed up to that
bound. (An append whose units the model already completed but whose
submission never returns is waited for as in any duplex session.)

##### Fixed at creation; sessions without the clock

`clock`, `input_clock_unit_timeout_s` and `input_clock_unit_max_s` are fixed
when the session is created: a `session.update` that changes any of them is
rejected with error `input_clock_update_unsupported` and leaves the session
unchanged (repeating the same values is accepted).

A session without `clock: "input"` does not create the input clock: it
never receives `input_audio_buffer.processed`, and the clock adds no work to
its mailbox, appends or teardown.

### Session sampling knobs

`temperature`, `top_p` and `top_k` are session fields: set them when the session
opens or with any `session.update`; the `session.created` / `session.updated`
echo reports the values in effect. `top_p` must lie in `(0, 1]` and `top_k` must
be a positive integer; anything else is rejected with `invalid_top_p` /
`invalid_top_k` and changes nothing. Omitted or `null`, a knob keeps the model
plugin's default (MiniCPM-o 4.5 and Sage-Interaction sample stage 0 at
`top_p=0.8`, `top_k=20`). Every model that applies the session `temperature`
applies these too, except Haru, which takes `top_k` / `top_p` from `extra_body`. They are
session-scoped: a `response.create` carrying them is rejected with
`unsupported_native_response_options`.

### Compatibility with the OpenAI Realtime protocol

The Realtime dialect is, by design, an OpenAI-Realtime-compatible surface:
`RealtimeInputTranslator` / `RealtimeOutputProjector` exist to translate
the native duplex vocabulary onto OpenAI's schema so stock Realtime clients
work unmodified. The overlap falls into the three tiers used by the event catalogue below.

#### Tier 1: identical to OpenAI Realtime

| Direction | Messages |
| --- | --- |
| Client → server | `session.update`, `input_audio_buffer.append` / `.commit` / `.clear`, `conversation.item.create` / `.retrieve` / `.truncate` / `.delete`, `response.create`, `response.cancel`, `output_audio_buffer.clear` (OpenAI: WebRTC-only; here also a WebSocket event) |
| Server → client | `error` (same `{type, code, message, event_id, param}` envelope and the same classes `invalid_request_error` / `server_error` / `rate_limit_error`), `session.created`, `session.updated`, `input_audio_buffer.committed` / `.cleared` / `.speech_started` / `.speech_stopped`, `conversation.item.created` / `.added` / `.done` / `.deleted` / `.retrieved` / `.truncated`, `conversation.item.input_audio_transcription.completed`, `response.created`, `response.done`, `response.output_item.added` / `.done`, `response.content_part.added` / `.done`, `response.output_audio.delta` / `.done`, `response.output_audio_transcript.delta` / `.done`, `response.output_text.delta` / `.done`, `response.function_call_arguments.delta` / `.done`, `rate_limits.updated`, `output_audio_buffer.cleared` |
| Session fields | `model`, `modalities` / `output_modalities`, `instructions`, `voice`, `input_audio_format` / `output_audio_format` (beta spelling) **and** `audio.input.format` / `audio.output.format` objects (GA spelling), `turn_detection.server_vad {threshold, prefix_padding_ms, silence_duration_ms}`, `input_audio_transcription`, `input_audio_noise_reduction`, `tools`, `tool_choice`, `temperature`, `top_p`, `top_k`, `max_response_output_tokens`, `speed`, `tracing` |
| Object shapes | `realtime.session`, `realtime.item`, `realtime.response`; item content parts `input_text` / `input_audio` / `output_text` / `output_audio`; `function_call` and `function_call_output` items; `previous_item_id` chaining; `output_index` / `content_index` addressing |
| Sequencing | `response.created → output_item.added → content_part.added → deltas → *.done → content_part.done → output_item.done → response.done → rate_limits.updated`; `speech_started → speech_stopped → committed` |

The server deliberately emits and accepts **both** the beta and the GA
spellings at once (`response.output_audio.delta` alongside `output_modalities`,
`conversation.item.added` alongside `conversation.item.created`) so either
generation of OpenAI client parses the stream.

#### Tier 2: OpenAI names carrying vLLM-Omni extensions

A stock client ignores the extra keys; the extensions are additive.

| Message | Extension |
| --- | --- |
| `session.created` / `session.updated` | top-level `attachment_generation`, `resume_token`; inside `session`: `state`, `turn_state`, `epoch`, `turn_id`, `active_request_id`, `active_response_id`, `active_response_turn_id`, `overlap_policy`, `overlap_*_ms/rms`, `playback_commit_policy`, `playback`, `capabilities`, `ref_audio`, `extra_body`, `idle_timeout_s`, `response_format` |
| `response.created` / `response.done` / `response.listen` | `response_id` at top level; the raw duplex event under `response.metadata` (`duplex_event`), whose `response.created` carries `response_request_metrics` (`ttft_ms` / `ttfp_ms` once known, `measurement_origin`); `status_details.reason` uses vLLM reasons (`barge_in`, `client_cancelled`, `new_response`, …) |
| `response.output_audio.delta` | `format`, `sample_rate_hz`, `metadata{session_id, epoch, model_speak, end_of_turn, audio_duration_ms, audio_text_marks, playback, vllm_omni.response_request_metrics}` |
| `response.output_text.delta` | optional `metadata.vllm_omni.response_request_metrics` with server TTFT |
| `response.speak` (inserted before the first delta) | not an OpenAI event, but rides the OpenAI response envelope (`response_id`, `item_id`, `output_index`, `content_index`) |
| `input_audio_buffer.append` | `is_speech`, `video_frames` (+ `max_slice_nums`), `duration_ms`, `audio_end_ms`, per-event `format` / `sample_rate_hz` |
| `input_audio_buffer.commit` | `final`, `response_create`, `is_speech:false` (silence declaration) |
| `input_audio_buffer.committed` | the native `input.committed` event wrapped under `event` (`turn_id`, `epoch`, `history_len`, `message`, `response_create_deferred`) |
| `conversation.item.*` server events | echo of the originating event under `event` |
| `error` | the error **codes** are vLLM-Omni's (OpenAI standardises only the class); handshake-stage errors use the flat native shape `{type:"error", error:"…", code}` |

Semantic divergences hidden behind shared names:

- **Commit ≠ response.** In the native lane audio streams into the model
  before any commit; a commit may end in `response.listen` and no
  response, and the model may open a response with no commit at all.
  OpenAI: commit ⇒ item, `response.create` ⇒ exactly one response.
- `turn_detection.interrupt_response=false` is rejected; the VAD runs per
  session (Silero) and implies `overlap_policy=barge_in_on_speech`.
  `semantic_vad` (Silero + Smart Turn v3.2, `eagerness` low/medium/high/auto;
  setup in the [realtime web guide](https://github.com/vllm-project/vllm-omni/blob/main/examples/online_serving/realtime_web/README.md#semantic-vad-silero--smart-turn))
  is accepted for turn-based sessions only; auto-responding (native duplex)
  sessions refuse it with `unsupported_turn_detection`. On turn-based sessions
  the detector's commit honours `create_response`.
- Re-sending the same normalized `turn_detection` settings preserves the active
  speech and pause state. Changing settings (including switching modes or
  disabling VAD) while input is pending rejects the entire `session.update`
  with `unsupported_turn_detection`; commit or clear input before retrying.
  This also applies to identical settings after a backend failure disabled the
  detector: its replacement cannot reconstruct the buffered turn. Identical
  settings preserve pending input only when reusing the live detector (or when
  VAD remains disabled).
- `rate_limits.updated` is always an empty list (compatibility only).
- Cancellation never reuses a `response_id`; truncation is driven by
  `playback.ack` as well as `conversation.item.truncate`.

#### Tier 3: vLLM-Omni only

| Area | Messages / fields |
| --- | --- |
| Session lifetime | `session.heartbeat` / `session.heartbeat_ack`, `session.event_ack`, `session.close` / `session.closed`, `session.resume` / `session.resumed` / `session.replaced` / `session.expired` / `session.resync_required`; `server_event_seq`, `resume_token`, `attachment_generation`; query params `?duplex=1`, `autostart`, `resume` |
| Turn-taking | `response.speak`, `response.listen`, `overlap.decision`, `overlap_policy`, `barge_in`, `turn.signal`, `input.cancel`, `input.text.append`, `epoch` / `turn_id` fencing, `force_listen` |
| Playback truth | `playback.ack` / `playback.acknowledged`, `playback_commit_policy` (`ack_only` \| `commit_all_on_done`), `playback{generated_ms, sent_ms, played_ms, committed_ms}`, `history_committed`, `audio_text_marks` |
| Model time | `input_audio_buffer.processed`, `extra_body` (`silence_continuation`, `silence_continuation_max_lead_units`, `clock`, `input_clock_unit_timeout_s`, `input_clock_unit_max_s`), `session.input_index` on `session.resumed` (see [Session options that control model time](#session-options-that-control-model-time)) |
| Model negotiation | `capabilities{implementation_level, supports_input_append, supports_barge_in, supports_session_resume, chunk_period_ms, input_modes, …}`, `ref_audio`, `extra_body` (`auto_response`, `force_listen_count`, `duplex_initial_user_text`) |
| Diagnostics | `duplex.function_call.done`, the full error-code vocabulary (`REALTIME_ERROR_TYPES_BY_CODE` in `vllm_omni/engine/duplex/events.py`) |

#### Consequences for clients

- Event **names** are roughly 70 % OpenAI's; payloads are OpenAI's plus
  additive extensions; everything that makes the endpoint full-duplex —
  model-owned turn-taking, playback truth, interruption fencing, resumable
  sessions — lives in Tier 3.
- An **unmodified OpenAI Realtime client** can hold a conversation
  (commit-driven or `turn_detection: server_vad`), but it will never see
  `response.listen` / `response.speak`, cannot resume after a transport
  drop, will not receive replay after reconnect, and its server-side
  history is only as honest as `commit_all_on_done` allows because it never
  sends `playback.ack`.
- A **duplex-aware client** (`vllm_omni.clients.duplex.DuplexClient`) uses
  the Tier 3 surface on top of the same Tier 1 events, so both kinds of
  client can share one deployment and one event log.

### Turn-based Chat audio metadata

For turn-based models served through Chat fallback, non-empty audio choices
produced by the Omni Chat audio encoder include `audio_metadata`, in both
streaming and complete Chat responses. Text-only choices do not require it.

| Field | Meaning |
| --- | --- |
| `format` | Encoding of the returned audio, such as `pcm` or `wav`; `pcm16` requests normalize to `pcm`. |
| `sample_rate_hz` | Sample rate used by the encoder, in samples per second. |
| `frame_count` | Samples per channel in this chunk, or in the complete waveform for a non-streaming choice. Not a byte count. |
| `channels` | Number of audio channels. |

These values describe the waveform after audio transformations. Compressed
formats may add codec padding that is not included in `frame_count`.
The encoder uses a model-reported sample rate when available; Qwen3-Omni
currently omits it and uses the existing 24 kHz default. This metadata does
not independently determine a model's sample rate.

Chat fallback requests the session's output format explicitly. Its internal
`response.output_audio.delta` carries `format`, `sample_rate_hz`, `channels`,
and `audio_duration_ms`. The Realtime endpoint exposes output `format` and
`sample_rate_hz` on `response.audio.delta`, with duration in
`metadata.audio_duration_ms`; it does not currently forward `channels`.
The duration is cumulative for the response:
integer frames are summed before converting to milliseconds and rounding down.
Non-empty audio without valid metadata, or a sample-rate change within one
response, fails that fallback response with `response_error`.

In this Chat fallback path, `response.done.response.metadata.playback` reports:

- `generated_ms`: cumulative source-waveform duration.
- `sent_ms`: cumulative audio accepted into the server output path, including
  queued or journaled audio. A journaled event remains accepted if the
  subsequent send fails; this is not proof of socket delivery.
- `played_ms`: cumulative playback reported by the client.
- `committed_ms`: playback position used for history reconciliation.

The native model path still records audio before sending; it does not yet
share Chat fallback's output-acceptance timing. Only client playback reports
establish what was played. The existing duration-proportional text truncation
remains an approximation, not word-level audio alignment.

### Event catalogue

Every event type the Realtime route accepts or emits, with a worked example in the next section: 22
client→server and 44 server→client. Aliases (`input_text.append`,
`push_text`, `signal_turn`, `audio.playback_ack`, `close_session`, `close`)
share the payload of their canonical event and are not listed
separately; the alias table is `translate_realtime_command` in
`vllm_omni/engine/duplex/realtime_commands.py`. The pre-Realtime WAV-append
aliases `push_chunk` and `input.audio.append` are **not** accepted on this
route: send `input_audio_buffer.append` with one of the supported input
formats (`pcm16`, `pcm_s16le`, `s16le`, `pcm_f32le`, `g711_ulaw`,
`g711_alaw`).

#### Client to server

| Event type | Tier | Description |
| --- | --- | --- |
| `session.update` | 2 | Open handshake on first send (creates the session); later sends reconfigure it. OpenAI name; `session` object carries vLLM-Omni keys (`ref_audio`, `overlap_policy`, `playback_commit_policy`, `extra_body`, ...). |
| `session.heartbeat` | 3 | Keepalive; refreshes the engine session lease. |
| `session.stats.get` | 3 | Ask for the session's server-side stage work and audio by turn (no fields; returns every retained turn, up to the last 256); answered with `session.stats`. Needs `capabilities.supports_session_stats` (deploy `duplex_session.collect_stats: true`, single-host deployments only), otherwise `error` `session_stats_disabled`. |
| `session.event_ack` | 3 | Acknowledges received server events by `server_event_seq`; trims the resume replay journal. |
| `session.close` | 3 | Graceful close; answered with `session.closed`. |
| `session.resume` | 3 | Re-attach a live session on a new socket (`session_id`, `resume_token`, `last_received_server_event_seq`). |
| `input_audio_buffer.append` | 2 | Append one audio chunk. OpenAI name; extended with `is_speech`, `video_frames`, `duration_ms`, `audio_end_ms`, per-event `format`/`sample_rate_hz`. |
| `input_audio_buffer.commit` | 2 | Seal the buffered utterance into a user item. OpenAI name; extended with `final`, `response_create`, `is_speech:false`. |
| `input.commit` | 3 | Alias of `input_audio_buffer.commit` accepted by the runner. |
| `input_audio_buffer.clear` | 1 | Drop un-committed input audio. |
| `input.cancel` | 3 | Cancel pending input; advances `epoch`. |
| `function_call.cancel` | 3 | End one pending function call (`call_id`, `reason`: `cancelled` or `failed`). |
| `input.text.append` | 3 | Prefill a text fragment on models advertising text input; otherwise `native_text_append_unsupported`. |
| `conversation.item.create` | 1 | Add a completed user item (text, audio, or `function_call_output`) to history. |
| `conversation.item.retrieve` | 1 | Fetch a stored item by id. |
| `conversation.item.delete` | 1 | Delete a stored item by id. |
| `conversation.item.truncate` | 1 | Truncate an assistant item's audio/transcript at `audio_end_ms`. |
| `response.create` | 1 | Explicitly request a response with per-response overrides. Requires committed audio input; otherwise `response_create_without_input`. |
| `response.cancel` | 1 | Cancel the active (or named) response; native automatic MiniCPM retains the request and `epoch`, other paths advance `epoch`. |
| `output_audio_buffer.clear` | 1 | Discard queued output audio; native automatic MiniCPM retains the request and `epoch`, other paths advance `epoch` (OpenAI: WebRTC-only, here also WebSocket). |
| `barge_in` | 3 | Explicit hard interrupt; requires `capabilities.supports_barge_in`. |
| `turn.signal` | 3 | External turn-taking signal (e.g. `event:"barge_in"`); same capability gate. |
| `playback.ack` | 3 | Report cumulative playback progress (`played_ms`, `committed_ms`, optional `truncate`). |

#### Server to client

| Event type | Tier | Description |
| --- | --- | --- |
| `session.created` | 2 | Session opened. OpenAI name; adds `attachment_generation`, `resume_token` and vLLM-Omni keys inside `session` (`id` is the server-allocated session id, `epoch`, `turn_id`, `playback`, `capabilities`, ...). |
| `session.updated` | 2 | Echo of the effective session config after every `session.update` (same extended `session` object). |
| `session.heartbeat_ack` | 3 | Reply to `session.heartbeat`. |
| `session.stats` | 3 | Reply to `session.stats.get`: `request_event_id` and a raw `stats` document (per turn: `status`, `final`, `late_spans`, chunks with `submitted_ns`, `handled_ns`, `done_ns`, `complete` and per-stage `[start_ns, duration_ns]` spans, plus the turn's audio pieces; times relative to the session open). Not journaled, so never replayed on resume. |
| `session.closed` | 3 | Last event on the socket, emitted once the engine released the session; `reason` ∈ `client_close`, `disconnect`, `timeout`, `transport_error`, `shutdown`, `output_backpressure`, `close_details_exceed_output_limit`, ... |
| `session.resumed` | 3 | Resume accepted; carries the new `attachment_generation` and rotated `resume_token`; journaled events are replayed after it. |
| `session.replaced` | 3 | Sent to the superseded socket when another socket resumes the session. |
| `session.expired` | 3 | Engine lease reaped (`disconnect_grace_expired`, `idle_ttl_expired`); socket closes after it. |
| `session.resync_required` | 3 | Replay impossible (`journal_gap` / `journal_overflow`); client must start a new session. |
| `input_audio_buffer.speech_started` | 1 | Speech onset detected (server VAD, client hint, or RMS heuristic). |
| `input_audio_buffer.speech_stopped` | 1 | Speech end detected. |
| `input_audio_buffer.committed` | 2 | Commit accepted. OpenAI name; wraps the native `input.committed` payload under `event` (`turn_id`, `epoch`, `response_create_deferred`, ...). |
| `duplex.input.processed` | 3 | Stage0 finished the committed model unit. Match `event.item_id` and `event.epoch` to the commit advertising `processing_required: true`. For a speaking unit, `event.response_id` identifies its already-bound response when available. |
| `input_audio_buffer.cleared` | 1 | Input buffer cleared (after `input_audio_buffer.clear` or `input.cancel`). |
| `input_audio_buffer.processed` | 3 | Input-clocked sessions only: one per append / commit / `response.create`, after all of its outputs (see [Input-clocked sessions](#input-clocked-sessions)). |
| `conversation.item.added` | 2 | Item entered history (GA spelling). OpenAI name; carries `previous_item_id` and echoes the originating event. |
| `conversation.item.created` | 2 | Same as `conversation.item.added` in the beta spelling; both are emitted. |
| `conversation.item.done` | 2 | Item finalized (GA spelling). |
| `conversation.item.input_audio_transcription.completed` | 1 | Transcript of a committed user audio item (model-produced). |
| `conversation.item.deleted` | 2 | Reply to `conversation.item.delete` (echoes the request under `event`). |
| `conversation.item.retrieved` | 1 | Reply to `conversation.item.retrieve`. |
| `conversation.item.truncated` | 2 | Reply to `conversation.item.truncate` (echoes the request under `event`). |
| `response.created` | 2 | A visible assistant response starts. OpenAI name; top-level `response_id`, raw duplex event under `response.metadata`. |
| `response.output_item.added` | 1 | Assistant item (or `function_call` item) attached to the response. |
| `response.content_part.added` | 1 | Audio/text content part opened on the assistant item. |
| `response.speak` | 3 | Model chose to speak (native lane); at most once per response, before the first audio delta. |
| `response.output_audio.delta` | 2 | One ordered audio chunk. OpenAI name; adds `format`, `sample_rate_hz`, `metadata{epoch, model_speak, end_of_turn, audio_text_marks, playback}`. |
| `response.output_audio_transcript.delta` | 1 | Transcript text paired one-to-one with each audio delta. |
| `response.output_text.delta` | 2 | Text delta for text-modality responses; optional server TTFT under `metadata.vllm_omni.response_request_metrics`. |
| `response.output_text.done` | 1 | Final text of a text-modality response. |
| `response.output_audio.done` | 1 | Audio stream closed for the response. |
| `response.output_audio_transcript.done` | 1 | Full transcript (concatenation of the deltas). |
| `response.content_part.done` | 1 | Content part finalized with its transcript/text. |
| `response.output_item.done` | 1 | Assistant item finalized. |
| `response.done` | 2 | Terminal event; `status` ∈ `completed` \| `incomplete` \| `cancelled` \| `failed` (`incomplete` with `status_details.reason: "continuation_limit"` when the continuation budget ends the response). OpenAI name; vLLM-Omni `status_details.reason` values and raw duplex event under `metadata`. |
| `rate_limits.updated` | 1 | Compatibility event after every `response.done`; always an empty list. |
| `response.listen` | 3 | Model chose to keep listening at a unit boundary or after a silence commit. Carries `response_id` when the decision terminates a precreated response (a `response.done` with the same id follows); otherwise no `response.created` precedes it. |
| `response.function_call_arguments.delta` | 1 | Tool-call arguments delta (Nemotron VoiceChat). |
| `response.function_call_arguments.done` | 1 | Tool-call arguments complete. |
| `duplex.function_call.done` | 3 | Raw fallback when a model tool call is malformed. |
| `duplex.function_call.settled` | 3 | A function call ended without a result; details under `event`. |
| `duplex.function_call.suppressed` | 3 | The session refused to publish a repeat of a pending or abandoned call; `blocked_by_state` says which. Details under `event`. |
| `output_audio_buffer.cleared` | 1 | Reply to `output_audio_buffer.clear`. |
| `playback.acknowledged` | 3 | Reply to `playback.ack`; returns the playback ledger and `history_committed`. |
| `overlap.decision` | 3 | How an append that overlapped an active response was handled (`drop` \| `listen` \| `barge_in`); details under `metadata`. |
| `turn.event` | 3 | A turn-taking signal the session accepted (`event`, resulting `turn_state`). |
| `error` | 2 | Error envelope. OpenAI shape and classes; vLLM-Omni error codes. |

### Message examples

Field values are illustrative; base64 payloads are shortened to `"…"`.
`C→S` = client sends, `S→C` = server sends. Every `S→C` event on the wire
additionally carries `"server_event_seq": <int>` (omitted below for brevity).

#### Session lifecycle

`C→S session.update` (first one = open handshake)

```json
{
  "type": "session.update",
  "event_id": "evt_0001",
  "session": {
    "model": "openbmb/MiniCPM-o-4_5",
    "modalities": ["audio", "text"],
    "instructions": "You are a concise voice assistant.",
    "input_audio_format": "pcm16",
    "output_audio_format": "pcm16",
    "ref_audio": "data:audio/wav;base64,…",
    "turn_detection": null,
    "overlap_policy": "listen_only",
    "playback_commit_policy": "ack_only",
    "temperature": 0.7,
    "idle_timeout_s": 300,
    "extra_body": {
      "auto_response": true,
      "force_listen_count": 0
    }
  }
}
```

For PCM16 output, set `session.audio.output.format.rate` to an integer
from 8,000 to 192,000 Hz. For example, use
`{"type": "audio/pcm", "rate": 16000}` as the format for 16 kHz audio.
If both fields are present, `format.rate` takes precedence over
`audio.output.sample_rate_hz`. Both `session.updated` and `session.resumed`
report the effective rate.

G.711 (`g711_ulaw` or `g711_alaw`) uses 8,000 Hz. Omit the output rate or
set it to `8000`. An invalid rate, including one inherited when switching
to PCM16, returns `bad_event` and leaves the previous session settings intact.

`S→C session.created`

```json
{
  "type": "session.created",
  "attachment_generation": 1,
  "resume_token": "rt_3f9c…",
  "session": {
    "object": "realtime.session",
    "type": "realtime",
    "id": "duplex-5f2a…",
    "model": "openbmb/MiniCPM-o-4_5",
    "state": "open",
    "turn_state": "idle",
    "epoch": 0,
    "turn_id": 0,
    "active_request_id": null,
    "active_response_id": null,
    "active_response_turn_id": null,
    "modalities": ["audio", "text"],
    "output_modalities": ["audio", "text"],
    "instructions": "You are a concise voice assistant.",
    "voice": null,
    "response_format": "pcm16",
    "input_audio_format": "pcm16",
    "output_audio_format": "pcm16",
    "audio": {
      "input": {"format": {"type": "audio/pcm", "rate": 16000}, "sample_rate_hz": 16000},
      "output": {"format": {"type": "audio/pcm", "rate": 24000}}
    },
    "temperature": 0.7,
    "max_tokens": null,
    "speed": null,
    "idle_timeout_s": 300.0,
    "overlap_policy": "listen_only",
    "overlap_short_ack_ms": 700,
    "overlap_barge_in_ms": 1200,
    "overlap_silence_rms": 0.003,
    "playback_commit_policy": "ack_only",
    "turn_detection": null,
    "input_audio_transcription": null,
    "tracing": null,
    "playback": {"generated_ms": 0, "sent_ms": 0, "played_ms": 0, "committed_ms": 0},
    "capabilities": {
      "implementation_level": "model_native_duplex",
      "supports_input_append": true,
      "supports_barge_in": true,
      "supports_session_resume": true,
      "supports_session_lease": true,
      "supports_multi_session": true,
      "chunk_period_ms": 1000,
      "input_modes": ["append_audio_chunk"],
      "signal_sources": ["model_native", "client_event", "server_policy"],
      "target_barge_in_latency_ms": null
    }
  }
}
```

`S→C session.updated` (same `session` object; follows the first
`session.created` and every later `session.update`)

```json
{"type": "session.updated", "session": {"object": "realtime.session", "id": "duplex-5f2a…", "…": "…"}}
```

`C→S session.heartbeat` / `S→C session.heartbeat_ack`

```json
{"type": "session.heartbeat"}
```

```json
{"type": "session.heartbeat_ack", "session_id": "duplex-5f2a…"}
```

`C→S session.stats.get` / `S→C session.stats`

Clients derive per-turn busy RTF (union of all stage spans / emitted audio) and
stall ratio from the raw document with
`vllm_omni.benchmarks.duplex_session_metrics.session_stats_turn_metrics`; a turn
counts only once the server marks it `final` (RFC #8325): the model turn completed,
every response bound to it ended (a draining TTS response included) and every
chunk was handled. A cancelled turn (barge-in, session close) never becomes final,
and spans that arrive after a turn is final are counted in `late_spans` instead of
changing it. A chunk's `done_ns` is the end of its last stage span: the wait for
the next input is not engine time. Given the snapshot's `stages`, the helper also
withholds numbers for a turn that emitted audio but has no spans from some stage
(`missing_stage_ids`). The server still answers while the session closes. Times are
comparable only when every stage runs on the API server's
host.

A unit receipt acknowledges an ordered input decision. It does not finalize
a turn. While a turn is open, draining, cancelled or has unhandled or
truncated chunks, `complete` stays false and `done_ns` stays null.
For latency analysis with stats enabled, keep these intervals separate.

- Union the selected `stage_work` spans for host-side engine work. Gaps are
  excluded and overlapping spans count once.
- The optional `handled_ns` is null until an output marks the chunk handled.
  Subtract `submitted_ns` for elapsed server time from acceptance to the
  latest handling mark. This includes waiting and may change before finality.
  A mark can cover multiple chunks and does not imply successful delivery.
- For client latency, time the send and matching unit receipt on the same
  client clock, using session and cumulative audio end to match receipts.
  Do not equate receipt order with chunk sequence or subtract server times
  from client times. Report chunk timings per unit only with a verified
  one-to-one mapping.

```json
{"type": "session.stats.get", "event_id": "evt_42"}
```

```json
{"type": "session.stats", "session_id": "duplex-5f2a…", "request_event_id": "evt_42",
 "stats": {"schema_version": 1, "clock": {"source": "CLOCK_MONOTONIC", "unit": "ns", "origin": "session_opened"},
  "stages": [{"stage_id": 0, "name": "thinker", "completed_step_scheduled_tokens": 132}, {"stage_id": 1, "name": "talker"}, {"stage_id": 2, "name": "code2wav"}],
  "turns": [{"epoch": 0, "turn_id": 0, "status": "done", "final": true, "late_spans": 0, "response_ids": ["resp-…"],
   "chunks": [{"seq": 1, "turn_seq": 1, "submitted_ns": 4000312000, "done_ns": 4291000000,
    "complete": true, "truncated": false,
    "stage_work": [{"stage_id": 0, "spans": [[4001100000, 48000000]], "completed_step_scheduled_tokens": 132}]}],
   "audio": [{"response_id": "resp-…", "emitted_ns": 4215000000, "duration_ms": 520.0}]}],
  "dropped_turns": 0, "dropped_spans": 0}}
```

MiniCPM-o 5.5 duplex sessions with stats enabled also report up to 32 recent
Stage 0 snapshots in `stats.resources`. The first periodic query runs after
10 seconds. Each query follows the previous one by at least 10 seconds.
`recorded_ns` is relative to session open. Per-replica `routes` preserve
[EngineCore and worker gauges](../design/fullduplex.md) and their absolute
monotonic sample times. Read each EngineCore's KV counts once across ranks.
Missing routes, errors and null readings mean unavailable data.

On managed close or expiry the server attempts a final `session.stats`
without a request ID before the terminal event. Sampling has a one-second
budget and delivery is best effort within the existing output limit.
Cancelling the local task stops waiting for a reply. An RPC already sent
to an EngineCore or worker may continue running after cancellation.
The last sample distinguishes `cleanup` (completed, failed or unconfirmed)
from `visible_state` (residual, no_visible_state or unavailable).
An early terminal during independent request cleanup can only report
unconfirmed cleanup. The scheduler's deferred frees lack session identity,
so `pool_release` remains unconfirmed even with empty request tables.
No reaper retry revises an already emitted report.

To track token workload with `duplex_session.collect_stats` enabled, read
`stats.stages[].completed_step_scheduled_tokens` for the cumulative workload
of one stage since the session opened. For Thinker comparisons select
`stage_id == 0` and compare at matched counts as well as matched elapsed times.
Each `turns[].chunks[].stage_work[]` entry reports the same field for that
chunk alone. Both fields are optional until the first count arrives.

The unit is one token scheduled for a request in a completed scheduler step
with a returned runner row. It includes prefill without a sample, speculative
positions later rejected and stale results under their original chunk.
Known KV load failures and missing rows are excluded. A successful recompute
counts again. Reserved prompt slots, generation limits, logical context length
and accepted output tokens measure different quantities. This counter cannot
measure exact GPU execution, graph padding or separate encoder work.

Counts arrive with the next raw output for the request. A snapshot can lag
in-flight or buffered work, and an abort can strand unsent counts. Reports for
unknown, evicted or already final chunks are ignored. Totals already recorded
survive cancellation, turn eviction and span truncation. Use the stage total
directly. Summing retained chunks can miss older work, and summing successive
snapshots double-counts it.

`C→S session.event_ack`

```json
{"type": "session.event_ack", "server_event_seq": 48}
```

`C→S session.close` / `S→C session.closed`

```json
{"type": "session.close"}
```

```json
{"type": "session.closed", "session_id": "duplex-5f2a…", "epoch": 3, "reason": "client_close", "event": {"type": "session.closed", "reason": "client_close"}}
```

`C→S session.resume` (new socket, `?duplex=1&autostart=0`)

```json
{
  "type": "session.resume",
  "session_id": "duplex-5f2a…",
  "resume_token": "rt_3f9c…",
  "last_received_server_event_seq": 40
}
```

`S→C session.resumed` (activation; the token is rotated, then journaled
events with `server_event_seq > 40` are replayed in order)

```json
{
  "type": "session.resumed",
  "session_id": "duplex-5f2a…",
  "session": {"id": "duplex-5f2a…", "state": "open", "epoch": 3, "turn_id": 2, "...": "the engine's current session object"},
  "attachment_generation": 2,
  "resume_token": "rt_a71e…"
}
```

In an input-clocked session the `session` object also carries
`input_index`, the index of the latest input that reached the session (see
*Input-clocked sessions*).

`S→C session.replaced` (sent to the superseded socket, which is then closed)

```json
{"type": "session.replaced", "session_id": "duplex-5f2a…", "attachment_generation": 1}
```

`S→C session.expired`

```json
{"type": "session.expired", "session_id": "duplex-5f2a…", "reason": "disconnect_grace_expired"}
```

`S→C session.resync_required`

```json
{"type": "session.resync_required", "session_id": "duplex-5f2a…", "reason": "journal_gap"}
```

#### Input

`C→S input_audio_buffer.append` (200 ms of 16 kHz PCM16 = 6400 bytes)

```json
{
  "type": "input_audio_buffer.append",
  "event_id": "evt_0042",
  "audio": "…",
  "input_audio_format": "pcm16",
  "sample_rate_hz": 16000,
  "duration_ms": 200,
  "audio_end_ms": 1200,
  "is_speech": true
}
```

with camera frames (omni video; rides the append that closes a 1 s model
unit; each entry is a **bare** base64 JPEG/PNG — no `data:` URL prefix).
Only a model whose Stage 0 interleaves a frame track at unit boundaries takes
this field; a turn model has no such boundary and rejects it, expecting
`conversation.item.create` with `input_image` content instead.

```json
{
  "type": "input_audio_buffer.append",
  "audio": "…",
  "input_audio_format": "pcm16",
  "sample_rate_hz": 16000,
  "duration_ms": 200,
  "audio_end_ms": 1200,
  "video_frames": ["/9j/4AAQSkZJRg…", "/9j/4AAQSkZJRg…"]
}
```

`S→C input_audio_buffer.speech_started` / `speech_stopped`

```json
{"type": "input_audio_buffer.speech_started", "audio_start_ms": 1040, "item_id": "item_9b2d…"}
```

```json
{"type": "input_audio_buffer.speech_stopped", "audio_end_ms": 2860, "item_id": "item_9b2d…"}
```

`C→S input_audio_buffer.commit`

```json
{"type": "input_audio_buffer.commit", "event_id": "evt_0060", "final": true}
```

alias form accepted by the runner (`input.commit`)

```json
{"type": "input.commit", "final": true}
```

silence/noise declaration (no runtime append; answered with `response.listen`)

```json
{"type": "input_audio_buffer.commit", "final": true, "is_speech": false}
```

`S→C` commit fan-out (in this order)

```json
{
  "type": "conversation.item.added",
  "previous_item_id": null,
  "item": {
    "id": "item_9b2d…",
    "object": "realtime.item",
    "type": "message",
    "role": "user",
    "status": "completed",
    "content": [{"type": "input_audio", "transcript": "what is the weather today"}]
  }
}
```

```json
{"type": "conversation.item.created", "previous_item_id": null, "item": {"id": "item_9b2d…", "…": "…"}}
```

```json
{
  "type": "input_audio_buffer.committed",
  "previous_item_id": null,
  "item_id": "item_9b2d…",
  "event": {
    "type": "input.committed",
    "session_id": "duplex-5f2a…",
    "turn_id": 1,
    "epoch": 0,
    "history_len": 1,
    "message": {"role": "user", "content": [{"type": "audio_url", "audio_url": {"url": "native-duplex:input-audio"}}]},
    "realtime_item_id": "item_9b2d…"
  }
}
```

```json
{
  "type": "conversation.item.input_audio_transcription.completed",
  "item_id": "item_9b2d…",
  "content_index": 0,
  "transcript": "what is the weather today"
}
```

```json
{"type": "conversation.item.done", "previous_item_id": null, "item": {"id": "item_9b2d…", "status": "completed", "…": "…"}}
```

Queue acceptance does not prove the model has consumed the audio. When
`capabilities.supports_input_processing_ack` is true and the commit submits a
distinct model unit, `input_audio_buffer.committed.event.processing_required`
is true. This includes an idle manual session whose commit requests a response
and submits its buffered audio. A commit that only retains audio for a later
`response.create` omits the flag. Wait for `duplex.input.processed.event.item_id` and `.epoch` matching
the commit's top-level `item_id` and `event.epoch` before considering that input
processed. A delayed `response.listen` may belong to earlier queued audio.
`model_listen: true` means the committed unit chose silence. This includes
Sage delegates with an empty query. For a speaking unit, wait for
`response.done` with the `event.response_id` from `duplex.input.processed`
when present. This ID stays valid when a reply is reserved before Stage0
confirms an interruption. Otherwise, match the unit's `model_turn_id` and epoch
to `response.created.response.metadata.duplex_event` when available, including
for a standalone tool call, then wait for that response ID to finish. If the model ends the
turn without opening a response, it emits a `response.listen` with reason
`model_turn_completed_without_output` or `continuation_limit`, the same epoch, and a matching
`response.metadata.vllm_omni.model_turn_id`. A listen from a later
silence-padding unit can arrive before the reply opens. Any open response must
still finish before a client closes the session. A response failure terminates
the request without promising a processing event. If the model fails before
opening a response, that failure has no response ID. Omni-DuplexEval restarts
its quiet window on the error so a queued unit has time to open a response.
If one opens, the evaluator waits for its `response.done` or the drain deadline.
For an explicit commit promising a processing acknowledgement, only the matching
input decision and its turn's terminal event can finish the normal wait. An
unattributed model error can end the wait at the full drain deadline if it
arrived after the commit and any matching acknowledgement, all observed
responses have finished, and the quiet window has elapsed. In server VAD mode, an unmatched
`input_audio_buffer.speech_started` keeps the turn open until the drain deadline.
The evaluator retains the original error in either case. For example, MiniCPM-o
reports `runtime_data_plane_unterminated_unit` if Stage0 reaches its token limit
without a unit terminator.

A commit deferred behind an active response can be combined with later input before
Stage0 receives it. Its acceptance event omits `processing_required`, as shown below.
Completing the earlier response releases the deferred input. If an unattributed
error arrives, the evaluator keeps waiting for the deferred input's listen or
reply until the drain deadline. It records the error even if a reply follows.
If the deadline passes with only the earlier reply complete and that error
unanswered, the sample reports `response_done: false`.

```json
{
  "type": "input_audio_buffer.committed",
  "previous_item_id": "item_9b2d…",
  "item_id": "item_c044…",
  "event": {"type": "input.committed", "session_id": "duplex-5f2a…", "turn_id": 2, "epoch": 0, "history_len": 3, "response_create_deferred": true, "message": {"…": "…"}}
}
```

`C→S input_audio_buffer.clear` / `S→C input_audio_buffer.cleared`

```json
{"type": "input_audio_buffer.clear"}
```

```json
{"type": "input_audio_buffer.cleared"}
```

`S→C input_audio_buffer.processed` (input-clocked sessions only: one per
`input_audio_buffer.append`, `input_audio_buffer.commit` and
`response.create`, in input order, after every output the input caused; see
[Input-clocked sessions](#input-clocked-sessions))

```json
{
  "type": "input_audio_buffer.processed",
  "event_id": "event_5c1e…",
  "audio_end_ms": 3200,
  "unit_end_ms": 3000,
  "input_index": 16,
  "trigger": "input_audio_buffer.append",
  "units": [{"end_ms": 3000, "decision": "speak"}]
}
```

`C→S input.cancel` (advances `epoch`; also answered with `input_audio_buffer.cleared`)

```json
{"type": "input.cancel"}
```

`C→S input.text.append`

```json
{"type": "input.text.append", "text": "and tomorrow?"}
```

MiniCPM-o 4.5 accepts non-empty text fragments in a native session with
`extra_body.auto_response: true` (the default). Each fragment is tokenized and
prefilled immediately as its own model unit, using the checkpoint's native
`streaming_prefill(text_list=...)` format. It does not wait for the complete
text, reset the session, or insert synthetic input audio. Tokenization occurs
per fragment, so send complete words when possible. The first unforced fragment that opens a response after an interruption starts a
new user turn in the retained conversation context.

Text can be interleaved with microphone appends on the same connection:

```python
await client.append_text("Remember this code: ", force_listen=True)
await client.append_audio(pcm_chunk, is_speech=True)
await client.append_text("blue whale. Answer the spoken question.")
```

`force_listen: true` prefills the fragment while suppressing generation for
that unit. It does not cancel speech already generated. Omit it, or set it to
false, on a later text unit to open the assistant turn; an unforced audio
unit retains the native listen/speak decision. Text fragments need no audio
commit or `response.create`. To collect a complete mixed input
before answering, send `force_listen: true` on **both** the intermediate text
and audio events, then release it on the final text fragment. The low-level
`client.send` method can set this hint on an audio event.

Text and completed media units use the same ordered append queue. Complete
buffered media units are submitted before the next text fragment. Audio appends
that are eligible to run also submit all complete units on the default wall
clock, even after text has opened the reply. A partial
microphone unit stays buffered while a text unit is prefilled; text does not
advance the audio clock or consume the partial PCM. With the default silence
continuation enabled, that partial unit does not block the text-triggered
response from continuing. The buffered audio reaches the model only when
later audio completes its unit or an audio commit flushes it. To include all
microphone samples in the answer, finish or commit the audio before releasing
the final text fragment. Queued appends and complete media units retain
priority over generated silence. Text is subject to the
session's pending-input byte limit, counted as UTF-8. Text that cannot be encoded
as UTF-8 is rejected with `bad_event` for that event. Empty text and manual
`auto_response: false` sessions are rejected. This capability is separate from
`supports_text_only_turn`, which controls `conversation.item.create` followed
by `response.create`; that message-based path is unchanged.

`C→S conversation.item.create` (text turn, or a tool result)

```json
{
  "type": "conversation.item.create",
  "previous_item_id": null,
  "item": {
    "type": "message",
    "role": "user",
    "content": [{"type": "input_text", "text": "Summarise what I said."}]
  }
}
```

```json
{
  "type": "conversation.item.create",
  "item": {"type": "function_call_output", "call_id": "call_7d1f", "output": "{\"temperature_c\": 24}"}
}
```

`C→S conversation.item.delete` / `S→C conversation.item.deleted`

```json
{"type": "conversation.item.delete", "item_id": "item_9b2d…"}
```

```json
{"type": "conversation.item.deleted", "item_id": "item_9b2d…", "event": {"type": "conversation.item.deleted", "item_id": "item_9b2d…"}}
```

`C→S conversation.item.retrieve` / `S→C conversation.item.retrieved`

```json
{"type": "conversation.item.retrieve", "item_id": "item_resp_01"}
```

```json
{"type": "conversation.item.retrieved", "item": {"id": "item_resp_01", "object": "realtime.item", "type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_audio", "transcript": "It is sunny, 24 degrees."}]}}
```

`C→S conversation.item.truncate` / `S→C conversation.item.truncated`

```json
{"type": "conversation.item.truncate", "item_id": "item_resp_01", "content_index": 0, "audio_end_ms": 1850}
```

```json
{"type": "conversation.item.truncated", "item_id": "item_resp_01", "content_index": 0, "audio_end_ms": 1850, "event": {"…": "…"}}
```

Audio truncation requires audio produced by the target item's response.
Imported text context and replies that have not produced audio return
`bad_event`, without changing history, playback progress, or pending truncation.
A known duration of zero is a bound, not an unspecified duration.

After a successful acknowledgement, `conversation.item.retrieve` returns the truncated
transcript. Without text/audio alignment marks, its prefix is estimated from
the requested position and that response's retained audio duration; this is not
exact word alignment. For a reply that previously produced audio, if neither
alignment nor duration remains, an explicit truncate clears the transcript
conservatively. An empty truncated assistant
item remains addressable for subsequent ACKs; use `conversation.item.delete`
to remove it. Delayed progress ACKs cannot change finalized history and report
`history_committed: false`, without repeating tool-result settlement.

#### Response lifecycle

`C→S response.create`

```json
{
  "type": "response.create",
  "event_id": "evt_0070",
  "response": {
    "modalities": ["audio", "text"],
    "instructions": "Answer in one sentence.",
    "output_audio_format": "pcm16",
    "temperature": 0.6,
    "max_output_tokens": 256,
    "metadata": {"trace": "turn-3"}
  }
}
```

`S→C response.created`

```json
{
  "type": "response.created",
  "response_id": "resp_01",
  "response": {
    "id": "resp_01",
    "object": "realtime.response",
    "status": "in_progress",
    "status_details": null,
    "output": [],
    "modalities": ["audio", "text"],
    "metadata": {"duplex_event": {"type": "response.created", "session_id": "duplex-5f2a…", "response_id": "resp_01", "epoch": 0, "turn_id": 1}}
  }
}
```

`S→C conversation.item.added` / `conversation.item.created` (assistant item, `status: in_progress`)

```json
{
  "type": "conversation.item.added",
  "previous_item_id": "item_9b2d…",
  "item": {"id": "item_resp_01", "object": "realtime.item", "type": "message", "role": "assistant", "status": "in_progress", "content": []}
}
```

`S→C response.output_item.added`

```json
{"type": "response.output_item.added", "response_id": "resp_01", "output_index": 0, "item": {"id": "item_resp_01", "object": "realtime.item", "type": "message", "role": "assistant", "status": "in_progress", "content": []}}
```

`S→C response.content_part.added`

```json
{"type": "response.content_part.added", "response_id": "resp_01", "item_id": "item_resp_01", "output_index": 0, "content_index": 0, "part": {"type": "audio", "transcript": ""}}
```

`S→C response.speak`

```json
{
  "type": "response.speak",
  "response_id": "resp_01",
  "item_id": "item_resp_01",
  "output_index": 0,
  "content_index": 0,
  "metadata": {"session_id": "duplex-5f2a…", "epoch": 0, "model_speak": true}
}
```

`S→C response.output_audio.delta` (one ~1 s unit, 24 kHz PCM16)

```json
{
  "type": "response.output_audio.delta",
  "response_id": "resp_01",
  "item_id": "item_resp_01",
  "output_index": 0,
  "content_index": 0,
  "delta": "…",
  "format": "pcm16",
  "sample_rate_hz": 24000,
  "metadata": {
    "session_id": "duplex-5f2a…",
    "epoch": 0,
    "model_speak": true,
    "end_of_turn": false,
    "audio_duration_ms": 1000,
    "audio_text_marks": [{"text_chars": 11, "audio_end_ms": 1000}],
    "playback": {"generated_ms": 1000, "sent_ms": 1000, "played_ms": 0, "committed_ms": 0}
  }
}
```

`S→C response.output_audio_transcript.delta` (exactly one per audio delta)

```json
{"type": "response.output_audio_transcript.delta", "response_id": "resp_01", "item_id": "item_resp_01", "output_index": 0, "content_index": 0, "delta": "It is sunny"}
```

`S→C response.output_text.delta` / `response.output_text.done` (text modality)

```json
{"type": "response.output_text.delta", "response_id": "resp_02", "item_id": "item_resp_02", "output_index": 0, "content_index": 0, "delta": "Tomorrow looks"}
```

```json
{"type": "response.output_text.done", "response_id": "resp_02", "item_id": "item_resp_02", "output_index": 0, "content_index": 0, "text": "Tomorrow looks cloudy."}
```

`S→C response.output_audio.done` / `response.output_audio_transcript.done`

```json
{"type": "response.output_audio.done", "response_id": "resp_01", "item_id": "item_resp_01", "output_index": 0, "content_index": 0}
```

```json
{"type": "response.output_audio_transcript.done", "response_id": "resp_01", "item_id": "item_resp_01", "output_index": 0, "content_index": 0, "transcript": "It is sunny, 24 degrees."}
```

`S→C response.content_part.done`

```json
{"type": "response.content_part.done", "response_id": "resp_01", "item_id": "item_resp_01", "output_index": 0, "content_index": 0, "part": {"type": "audio", "transcript": "It is sunny, 24 degrees."}}
```

`S→C response.output_item.done` / `conversation.item.done`

```json
{"type": "response.output_item.done", "response_id": "resp_01", "output_index": 0, "item": {"id": "item_resp_01", "object": "realtime.item", "type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_audio", "transcript": "It is sunny, 24 degrees."}]}}
```

```json
{"type": "conversation.item.done", "previous_item_id": "item_9b2d…", "item": {"id": "item_resp_01", "status": "completed", "…": "…"}}
```

`S→C response.done` (completed)

```json
{
  "type": "response.done",
  "response_id": "resp_01",
  "response": {
    "id": "resp_01",
    "object": "realtime.response",
    "status": "completed",
    "status_details": null,
    "output": [{"id": "item_resp_01", "object": "realtime.item", "type": "message", "role": "assistant", "status": "completed", "content": [{"type": "output_audio", "transcript": "It is sunny, 24 degrees."}]}],
    "metadata": {"type": "response.done", "session_id": "duplex-5f2a…", "response_id": "resp_01", "epoch": 0, "committed": true, "playback": {"generated_ms": 2400, "sent_ms": 2400, "played_ms": 2400, "committed_ms": 2400}}
  }
}
```

`S→C response.done` (cancelled by barge-in)

```json
{
  "type": "response.done",
  "response_id": "resp_01",
  "response": {"id": "resp_01", "object": "realtime.response", "status": "cancelled", "status_details": {"type": "cancelled", "reason": "barge_in"}, "output": [{"id": "item_resp_01", "status": "cancelled", "…": "…"}], "metadata": {"…": "…"}}
}
```

`S→C rate_limits.updated`

```json
{"type": "rate_limits.updated", "rate_limits": []}
```

`S→C response.listen`

```json
{
  "type": "response.listen",
  "session_id": "duplex-5f2a…",
  "epoch": 0,
  "response": {"object": "realtime.response", "status": "listening", "metadata": {"type": "response.listen", "session_id": "duplex-5f2a…", "epoch": 0, "reason": "model_listen"}}
}
```

`C→S response.cancel`

```json
{"type": "response.cancel", "response_id": "resp_01"}
```

`C→S output_audio_buffer.clear` / `S→C output_audio_buffer.cleared`

```json
{"type": "output_audio_buffer.clear"}
```

```json
{"type": "output_audio_buffer.cleared", "response_id": "resp_01"}
```

`C→S barge_in` / `turn.signal`

```json
{"type": "barge_in"}
```

```json
{"type": "turn.signal", "event": "barge_in", "payload": {"source": "client_vad"}}
```

function-call response (Nemotron VoiceChat tools)

```json
{"type": "response.output_item.added", "response_id": "resp_fc_01", "output_index": 0, "item": {"id": "item_fc_01", "object": "realtime.item", "type": "function_call", "status": "completed", "name": "get_weather", "call_id": "call_7d1f", "arguments": "{\"city\":\"Hong Kong\"}"}}
```

```json
{"type": "response.function_call_arguments.delta", "response_id": "resp_fc_01", "item_id": "item_fc_01", "output_index": 0, "call_id": "call_7d1f", "delta": "{\"city\":\"Hong Kong\"}"}
```

```json
{"type": "response.function_call_arguments.done", "response_id": "resp_fc_01", "item_id": "item_fc_01", "output_index": 0, "call_id": "call_7d1f", "arguments": "{\"city\":\"Hong Kong\"}"}
```

raw fallback when a model tool call is malformed (`call_id`/`name` missing)

```json
{"type": "duplex.function_call.done", "event": {"type": "function_call.done", "session_id": "duplex-5f2a…", "epoch": 0, "call_id": null, "name": null, "arguments": "{"}}
```

#### Playback

`C→S playback.ack` / `S→C playback.acknowledged`

```json
{"type": "playback.ack", "response_id": "resp_01", "item_id": "item_resp_01", "played_ms": 1000, "committed_ms": 1000}
```

```json
{
  "type": "playback.acknowledged",
  "event": {
    "type": "playback.acknowledged",
    "session_id": "duplex-5f2a…",
    "epoch": 0,
    "item_id": "item_resp_01",
    "played_ms": 1000,
    "committed_ms": 1000,
    "truncate": false,
    "playback": {"generated_ms": 2400, "sent_ms": 2400, "played_ms": 1000, "committed_ms": 1000},
    "history_committed": false
  }
}
```

truncating ack after an interruption (what was actually heard)

```json
{"type": "playback.ack", "response_id": "resp_01", "played_ms": 1850, "committed_ms": 1850, "truncate": true}
```

Send `response_id` or `item_id` to identify the playback being acknowledged.
For compatibility, an omitted ID can select the active response. For a finished
response, the server can infer its pending or stored assistant item if it belongs
to the most recently started response associated with current playback. Older
pending replies and imported history do not change that target, including after
a partial ACK moves it into stored history. A stored item must also have produced
audio. The session retains that fact after releasing the full playback records,
including for replies without text. An imported item's `item_`
prefix alone does not make it a playback target. An older reply is not selected
in place of a deleted current item, even if that older reply produced audio;
send its ID explicitly to acknowledge it. With no identifiable target, an ordinary ACK updates only
the current playback cursor; a hard ACK (`truncate: true`) returns `bad_event`
before changing history or playback. Explicitly naming a non-response item still returns
`playback_item_not_found`. The `truncate` flag is preserved through command
translation, including the legacy `audio.playback_ack` alias. A
`turn.signal` with `event: "playback_ack"` takes the same ACK fields inside
`payload` and emits both `playback.acknowledged` and `turn.event` on success. Once a
hard-stopped response finishes generating, it no longer blocks `response.create`,
including while its history-calibration evidence is retained. An ordinary
partial ACK still means playback is in progress.

#### Overlap and barge-in

`S→C overlap.decision`

```json
{
  "type": "overlap.decision",
  "session_id": "duplex-5f2a…",
  "epoch": 0,
  "policy": "listen_only",
  "action": "listen",
  "reason": "long_overlap_speech",
  "metadata": {"overlap_ms": 1400, "buffer_audio": true, "defer_runtime_append": true, "force_listen": true}
}
```

```json
{"type": "overlap.decision", "session_id": "duplex-5f2a…", "epoch": 0, "policy": "barge_in_on_speech", "action": "barge_in", "reason": "server_vad_utterance_active"}
```

server-VAD session (`session.update` fragment) and the annotated append the
translator forwards internally (shown for reference; clients never see it)

```json
{"type": "session.update", "session": {"turn_detection": {"type": "server_vad", "threshold": 0.5, "prefix_padding_ms": 300, "silence_duration_ms": 500}, "overlap_policy": "barge_in_on_speech"}}
```

```json
{"type": "input_audio_buffer.append", "audio": "…", "format": "pcm16", "sample_rate_hz": 16000, "is_speech": true, "force_listen": true, "vad": {"backend": "silero", "is_speech": true, "speech_active": true, "speech_started": true, "speech_stopped": false, "speech_probability": 0.93}}
```

#### Errors

`S→C error` — Realtime shape

```json
{
  "type": "error",
  "error": {
    "type": "invalid_request_error",
    "code": "input_audio_buffer_empty",
    "message": "input_audio_buffer.commit requires a non-empty input audio buffer.",
    "event_id": "evt_0060"
  }
}
```

```json
{"type": "error", "error": {"type": "invalid_request_error", "code": "unsupported_turn_detection", "message": "turn_detection.interrupt_response=false is unsupported; use turn_detection=null for model-owned listen/speak", "event_id": "evt_0001", "param": "turn_detection"}}
```

```json
{"type": "error", "error": {"type": "server_error", "code": "runtime_append_failed", "message": "stale epoch: expected 1, got 0"}}
```

```json
{"type": "error", "error": {"type": "rate_limit_error", "code": "resource_exhausted", "message": "duplex_session_capacity_exhausted: limit=4"}}
```

Handshake-stage errors (before the Realtime projector is bound) use the
flat native shape:

```json
{"type": "error", "error": "Unknown or expired duplex session: duplex-5f2a…", "code": "session_resume_expired"}
```

#### Coverage

The examples above cover every event type the Realtime route emits or
accepts (verified by diffing the `type` literals in
`vllm_omni/engine/duplex/events.py` and `vllm_omni/engine/duplex/commands.py`
against this document). Not shown, because they never reach a client
unprojected: the session-internal events the runner produces
(`input.committed`, `input.cancelled`, `audio.cancelled`,
`response.output_audio.delta`, `response.text.delta`, `function_call.done`)
— their Realtime projections are the examples above (see the name map at the
end of this section). Every public event is a typed `DuplexEvent` whose
`to_realtime()` is the wire object; every client event is parsed into a
typed `DuplexCommand` by `command_from_realtime()`.

#### Internal to Realtime name map

The session runner emits these session-internal events; the Realtime
projector (`vllm_omni/engine/duplex/realtime_events.py`) renames and fans
them out into typed events before they reach a client.

| Internal event | Realtime projection |
| --- | --- |
| `input.committed` | `conversation.item.added` / `conversation.item.created`, `input_audio_buffer.committed`, `conversation.item.input_audio_transcription.completed`, `conversation.item.done` |
| `input.cancelled` | `input_audio_buffer.cleared` |
| `response.output_audio.delta` (with `audio_transcript`) | optional `response.speak`, then `response.output_audio.delta` and `response.output_audio_transcript.delta` |
| `response.output_audio.done` / `response.output_text.done` | `response.output_audio.done` / `response.output_text.done` |
| `response.text.delta` | `response.output_text.delta` |
| `audio.cancelled` | optional `output_audio_buffer.cleared`, then the cancelled terminal events and `response.done` with `status: "cancelled"` |
| `function_call.done` | `response.created`, `response.output_item.added` (`function_call` item), `response.function_call_arguments.delta` / `.done`, `response.output_item.done`, `response.done` |
| `playback.acknowledged` | `playback.acknowledged` (wrapped verbatim under `event`) |
| `session.resumed`, `session.replaced`, `session.expired`, `session.resync_required`, `session.heartbeat_ack` | passed through unchanged |

## Known Limitations

- Several surfaces are capability-gated per model (see *Capability
  negotiation by model* above): PersonaPlex does not support session resume,
  barge-in, or audio truncation; Nemotron VoiceChat does not support barge-in
  or audio truncation; MiniCPM-o 4.5 and 5.5 consume camera frames.
  MiniCPM-o 5.5 and Nemotron VoiceChat can produce tool calls.
- MiniCPM-o 4.5 accepts incremental text through `input.text.append` as described
  above. `conversation.item.create` with an `input_text` part followed by
  `response.create` still requires `supports_text_only_turn`; MiniCPM-o rejects
  that path with `text_only_turn_unsupported`. An initial text prompt can also
  be supplied through `initial_user_text` or the legacy
  `extra_body.duplex_initial_user_text` on `session.update`.
- `turn_detection` supports `server_vad` and, for turn-based sessions,
  `semantic_vad`, both with `interrupt_response=true`; `interrupt_response=false`
  is not supported.
- `input_audio_transcription` and `input_audio_noise_reduction` are accepted
  and echoed but no separate transcription or noise-reduction stage runs;
  transcripts come from the model.
- `rate_limits.updated` is emitted for compatibility only and always carries
  an empty list.
- Session capacity is bounded by `duplex_session.max_sessions` in the deploy
  configuration. When capacity is full and sessions are closing, the server
  can wait up to 15 seconds for a slot to be released. If capacity is still
  unavailable, the server returns retryable `resource_exhausted`
  (`rate_limit_error`).
- A duplex deployment serves the websocket route and, when supported by the
  model, ordinary `/v1/chat/completions` requests on the same engine without a
  session per request (see [Start the Server](#start-the-server)). Other
  turn-based HTTP routes report "not available" in duplex mode. To use the
  ordinary online serving stack, select `session_mode: turn` as described in
  [Full Duplex](full_duplex_api.md#enable-full-duplex).
