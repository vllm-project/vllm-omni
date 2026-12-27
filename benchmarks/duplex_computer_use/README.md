# Duplex computer use: comparing model paths

A closed-loop client that asks a served model to click coloured squares on a small simulated screen, applies the
clicks and scores them. It compares several ways to build a realtime computer-use agent on
`/v1/realtime?duplex=1` (the question comes from [#12492](https://github.com/vllm-project/vllm-omni/issues/12492)):

| `--path` | Who sees the screen | How a click arrives | What starts the next action |
| --- | --- | --- | --- |
| `minicpmo` | MiniCPM-o 4.5 | `click(x, y)` in its text, because the server has no tool support for this model | the model |
| `sage` | Sage-Interaction | a `delegate` call whose query is `click(x, y)` | the model |
| `sage-planner` | Sage-Interaction hears the user; a vision model behind `/v1/chat/completions` looks at its own screenshots | `click(x, y)` from the planner | the planner loop, until Sage delegates something new |
| `native-tools` | a full-duplex model with video and declared tools; none fits yet (see below) | a declared `click` tool | the model |
| `qwen-vad` | Qwen3-Omni, as image items | a declared `click` tool | server VAD after speech, otherwise the client: tool result, fresh image, `response.create` |
| `oracle`, `random` | nobody | simulated | a timer; no server needed |

The last column matters when reading the results. A good follow-up score on `sage-planner` or `qwen-vad` shows that
the loop around the model works, not that the model acts on its own.

`native-tools` streams audio and frames like `minicpmo`, but clicks through real tool calls. It is for a model that
takes continuous audio and video, supports declared tools and goes on by itself after a call result
(`function_call_output_continuation: automatic`). No model in this repository does all of that yet, so only CPU tests
with a scripted server cover this path. A model without tools refuses the session, and the trial's `failure` says so.
A session that opens doesn't prove that the model fits: one that ignores video or waits for `response.create` just
scores badly. Pass `--no-unit-receipts` for a model without unit receipts.

## The task

Each trial is one session with its own seed:

1. The user says "Keep clicking the blue square every time it moves."
2. After a hit, or 10 s without one, all four squares move. This repeats for three silent follow-ups.
3. The user says "Now click the red square instead." Two silent follow-ups come after it.

That is 7 targets per trial and 105 with the default 15 trials. All paths get the same seeds, recordings, 640x480 frames
and 0-1000 coordinates, but not the same frame timing (see [Reading the numbers](#reading-the-numbers)). The model never
gets a target position or a score: every call result is the word `ok`.
A session's instructions replace the model's default ones, so each path sends that default first, if the model has one,
and then the task. Colours, layouts and speech are simple on purpose. This measures the realtime loop, not GUI skill on real pages.

## Run it

Check the scorer without a server:

```bash
python -m benchmarks.duplex_computer_use run --path oracle --output-dir results/oracle
python -m benchmarks.duplex_computer_use run --path random --output-dir results/random
```

Then serve a model and run its path. `espeak-ng` makes the recordings; use the same `--voice-dir` for every path.
You can put your own WAV files there. `result.json` records the checksum of each recording, and its text if this tool
made it.

```bash
vllm serve openbmb/MiniCPM-o-4_5 --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/minicpmo_4_5_duplex_thinker_only.yaml --port 8099

python -m benchmarks.duplex_computer_use run --path minicpmo --model openbmb/MiniCPM-o-4_5 \
  --voice-dir results/voice --output-dir results/minicpmo \
  --note revision=<checkpoint commit> --note vllm_omni=<commit> --note card="<GPU>" --note deploy=<file>
```

| Path | Deploy file | Extra arguments |
| --- | --- | --- |
| `sage` | `sage_interaction.yaml` | `--ref-audio speaker.wav`, because the checkpoint has no default voice |
| `sage-planner` | `sage_interaction.yaml`, plus any vision model with an OpenAI-compatible API | `--ref-audio`, `--planner-url http://127.0.0.1:8100/v1`, `--planner-model` |
| `qwen-vad` | `qwen3_omni_duplex.yaml` | none; the server needs `vllm-omni[server-vad]` |

### Concurrent sessions

For served paths, `--concurrency` (default 1) launches independent sessions in waves. Each session has its own
connection, screen, audio cursor and tool calls. `--trials` is the total number of scored sessions, not the number
per slot. Warm-ups run in separate, unscored waves. Choose a multiple of the concurrency for full waves.

For a server that supports native tools, reuse the same WAV directory across runs:

```bash
for n in 1 2 4 8; do
  python -m benchmarks.duplex_computer_use run --path native-tools --model "$MODEL" \
    --trials 48 --seed 0 --warmup 1 --concurrency "$n" --frame-mode paired \
    --voice-dir results/voice --output-dir "results/c$n"
done
```

Check that recording hashes, seeds and pacing match across runs. At concurrency above one, each scored trial
records a zero-based wave and slot. A failure counts against that trial and does not cancel its peers.
The next wave waits for the slowest session, so this measures bursts, not sustained load.

In `result.json`, `session_overlap` measures the interval from microphone start to session stopping on the client.
It reports the peak and the fraction of active time at the requested concurrency, excluding gaps between waves.
Sessions that never started streaming still count toward failures but have no measured window. This does not measure
simultaneous GPU execution. Native tool calls without a confirmed observation keep frame age unknown.

Put several results in one table:

```bash
python -m benchmarks.duplex_computer_use report results/*/result.json
```

Each output directory holds `result.json`, `result.md` and one JSON file per trial with every frame, click and server
event.

### Click tool trace

In `result.json`, interpret `summary.tool_trace` according to the selected path:

| Path | Calls, results sent, rejections | `verified_silent_hits` |
| --- | --- | --- |
| `native-tools` | Counts, including zero | Count, including zero |
| `qwen-vad` | Counts, including zero | `null` (no comparable frame-send evidence) |
| Other paths | No click tool trace | Omitted with its parent |

Zero means no qualifying events were recorded. Check `failed_trials` and misses separately, since a failed
connection can also produce zero calls. Older reports can omit the trace for zero calls or report a misleading
zero for Qwen. Do not infer a verified count from ordinary hits.

After the handshake, each served trial records a `session_started` trace row with the server-assigned
`session_id` alongside the trial's seed. The handshake payload is not logged. A seed identifies the workload,
not a connection. Join tool calls within a run by `(session_id, call_id)`, since sessions may reuse call IDs.

For paired 1 FPS, if the server trace records its unit sequence alongside the emitted `audio_end_us`, match
receipts by `(session_id, audio_end_us)`. Leave missing or ambiguous keys unmatched. Do not zip the logs by
position. For standalone vision receipts use `request_event_id` within the session instead. A failed handshake
has no start row, and a missing server ID stays null.
A published click tool call produces a local `click` row (with layout and outcome), or an
`unusable_action` row for an unsupported call or unreadable coordinates. Both get the same
neutral string `ok`. The row gains `result_sent_at_s` only after the client send returns.
All times use the client monotonic clock, not a server acknowledgement.

On a hit, `moved_to_layout` identifies the new screen. The first capture of **that layout**
adds `first_frame_id` and `first_frame_at_s` to the hit. These fields stay absent when
the episode ends or the layout changes again before capture. For paired and standalone input,
a separate `frame_sent` event records the frame ID, layout and local completion time
only after the send returns. Failed sends have no such event. Capture and send completion
cannot establish which frame the model consumed.

The original hit scores remain available. In `summary.tool_trace`, `verified_silent_hits`
counts silent tool hits in this trace order: `tool_result_sent` for the preceding hit,
first `frame_sent` for its new layout, then the next correct click. Trace order breaks
timestamp ties. This diagnostic applies to native tools, not the client-driven Qwen loop. A stale click followed by a correct retry can
qualify, so read this alongside first-click accuracy, misses and stale positions.
Use the number of silent targets as the denominator, including missed opportunities.

## Reading the numbers

- **First click right** is the headline. The `random` baseline clicks the centre of a random square every second. It
  still hits over 90% of the targets within 10 s, but only 25% of its first clicks are right. The interval counts each
  session once, because its targets are not independent.
- **Time to hit** runs from the end of the speech, or from the moment the screen changed for a silent follow-up, to
  the client holding the complete action. Its P50 is over all targets: a miss counts as slower than every hit. The
  hit latencies next to it cover hits only, so read them with the hit count. P95 needs 20 hits.
- Time to hit includes what a user would wait for: 200 ms audio chunks (32 ms for Qwen), a frame every second (a planner or tool
  loop takes its own frame right away) and, for Qwen, 500 ms of VAD silence. `screen_change_to_frame_p50_s` in
  `result.json` is the part of a follow-up spent waiting for the next frame.
- **Click outcomes**: `stale_position` is where the target was before the last move, `old_target` is the first square
  after the correction, `wrong_square` and `empty` are the rest. The screen ignores clicks made while the user is
  still speaking, right or wrong: they are listed but not scored.
- **Unusable replies** are clicks that name numbers but not in the requested format, calls whose arguments hold no
  click, and clicks that `sage` or `native-tools` puts in its speech or text. They are not applied to
  the screen. A target with neither a click nor an unusable reply is one the model did not act on.
- **Re-prompts** count how often the client had to ask Qwen again after an answer without a call.
- Qwen gets a new screenshot when the screen has changed and before each request. All screenshots of a trial stay in
  its context, up to the server's limit of 200.

## Which frame was behind a click

With unit receipts the client can name the last frame the model had finished in the unit that clicked. A receipt shows
that the unit finished, not that this frame caused the click. If a click spans two units, it gets the later frame.

| Path | Frame of a click |
| --- | --- |
| `minicpmo`, `sage` | from the `speak` or `delegate` receipt that follows the click |
| `sage-planner` | the screenshot in the planner's request |
| `native-tools` | unknown until a served model shows which receipt a call belongs to; the receipts are in the trace |
| `qwen-vad` | unknown, the model has no unit receipts |

`--frame-mode paired` (the default) puts each frame in the audio append that completes a second.
`--frame-mode standalone` sends it as an append without audio, whose receipt names it by `request_event_id`. This adds
a model unit per frame, so do not put both modes in one table. `--no-unit-receipts` turns the receipts off.

## Single-session standalone sweep

Use `sweep` with a native click tool server for a sustained test. The original `run` command still defaults to
paired 1 FPS with a spoken correction. Use the same recordings and seed across rates and report the two modes separately.

```bash
for fps in 1 2.5 4 5 10; do
  python -m benchmarks.duplex_computer_use sweep --model "$MODEL" --url "$URL" \
    --voice-dir "$KIT/voice" --seed 3 --fps "$fps" --window-s 30 --drain-s 2 \
    --output-dir "results/standalone-$fps"
done
```

The client sends a single spoken instruction followed by silence. Audio keeps its 200 ms schedule. A separate
visual deadline advances by 1/FPS from the same monotonic origin, skipping missed camera ticks. Transport and
encoding can still delay both streams. There are no manual commits or client-triggered responses.

First-click eligibility and its timeout begin when the last chunk carrying speech finishes sending,
including a partially filled chunk. Server errors such as input backpressure fail the sweep and
retain their code and message. The first correct click moves the target and starts a fixed window. Every later hit moves it again.
The first click is excluded. Stalls count toward elapsed time. A first-click timeout or broken session
produces a failure and a null summary in `sweep.json`. Retain these trials when comparing rates.

- At the first correct click, `pending_frames_at_first_hit` counts completed standalone frame sends with
  no matching VISION receipt observed yet. `oldest_pending_frame_ms_at_first_hit` measures from send start
  to that click on the client clock, or is `null` for an empty set. Trace order breaks timestamp ties.
  Late receipts leave this snapshot intact. It includes frames in transit or processing and cannot measure
  server queue depth. No first hit means no window and a null summary.
- `sends_per_s` counts standalone sends started and completed in the window.
- Following [the #12740 sweep](https://github.com/vllm-project/vllm-omni/pull/12740#issuecomment-7961592302),
  match each frame's event ID to the first VISION `unit_done.request_event_id` on the client clock.
  `receipts_per_s` and live P50/P90 (send start to receipt) only include in-window matches. A receipt at the
  end boundary is late. Count it in `late_receipts` if it arrives before the drain deadline. Frames still
  missing a match are `unmatched`. The client stops scheduling audio and video at the window boundary.
  It skips frames still being encoded at that point. Sends already in flight can finish during the drain,
  and late tool calls still receive a neutral reply without being scored.
- `ordered_hits_per_s` uses the result-send → new-layout frame-send → correct-hit order above, divided by the
  full window. Raw hits and stale clicks are separate. A matching receipt cannot identify which frame caused
  an action. Rates can differ since some actions can use frames submitted before the window.
