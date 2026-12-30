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

Both `--timeout-s` and `--click-interval-s` take a finite, positive number of seconds. The simulated screen
moves at each timeout, even if the next scheduled click is several seconds away.

Then serve a model and run its path. `espeak-ng` makes the recordings; use the same `--voice-dir` for every path.
You can put your own WAV files there. `result.json` records the checksum of each recording, and its text if this tool
made it. Replace the quoted placeholders in the `--note` arguments with the values for your run.

```bash
vllm serve openbmb/MiniCPM-o-4_5 --omni --trust-remote-code \
  --deploy-config vllm_omni/deploy/minicpmo_4_5_duplex_thinker_only.yaml --port 8099

python -m benchmarks.duplex_computer_use run --path minicpmo --model openbmb/MiniCPM-o-4_5 \
  --voice-dir results/voice --output-dir results/minicpmo \
  --note revision="<checkpoint commit>" --note vllm_omni="<commit>" --note card="<GPU>" --note deploy="<file>"
```

| Path | Deploy file | Extra arguments |
| --- | --- | --- |
| `sage` | `sage_interaction.yaml` | `--ref-audio speaker.wav`, because the checkpoint has no default voice |
| `sage-planner` | `sage_interaction.yaml`, plus any vision model with an OpenAI-compatible API | `--ref-audio`, `--planner-url http://127.0.0.1:8100/v1`, `--planner-model` |
| `qwen-vad` | `qwen3_omni_duplex.yaml` | none; the server needs `vllm-omni[server-vad]` |

Put several results in one table:

```bash
python -m benchmarks.duplex_computer_use report results/*/result.json
```

Every run writes `result.json` and `result.md`. Runs against a server also write a JSON trace per trial with
frame metadata, clicks and server events. When the last target closes, the client stops taking actions and
allows up to five seconds for an outstanding tool reply to finish. A failed or stalled reply fails the trial.
If the server reports `server_vad_unavailable` during a `qwen-vad` trial, even during the last reply, the trial
fails. The command exits with status 1 if any scored trial fails.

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
- **Unusable replies** include malformed clicks, calls whose arguments hold no click, and clicks in speech or
  text from `sage`, `native-tools` or `qwen-vad`. Only published tool calls can move the screen on these paths.
  A target with neither a click nor an unusable reply is one the model did not act on.
- **Re-prompts** count how often the client had to ask Qwen again after an answer without a call.
- Qwen gets a new screenshot when the screen has changed and before each request. All screenshots of a trial stay in
  its context, up to the server's limit of 200.

## Which frame was behind a click

With unit receipts the client can name the last frame the model had finished in the unit that clicked. A receipt shows
that the unit finished, not that this frame caused the click. If a click spans two units, it gets the later frame.
The client leaves a click's frame unknown if the frame was captured after the click. Sage can publish several
calls before their receipts arrive. Only a `delegate` receipt with the same `call_id` can identify a click's frame.
A suppressed repeat still advances the frame history. It has no ID, so it cannot claim another call's click.
Calls without a matching receipt, including calls on older servers that omit the ID, keep an unknown frame.

| Path | Frame of a click |
| --- | --- |
| `minicpmo` | from the next `speak` receipt after the click |
| `sage` | from the `delegate` receipt matching the published call ID |
| `sage-planner` | the screenshot in the planner's request |
| `native-tools` | unknown until a served model shows which receipt a call belongs to; the receipts are in the trace |
| `qwen-vad` | unknown, the model has no unit receipts |

`--frame-mode paired` (the default) puts each frame in the audio append that completes a second.
`--frame-mode standalone` sends it as an append without audio, whose receipt names it by `request_event_id`. This adds
a model unit per frame, so do not put both modes in one table. `--no-unit-receipts` turns the receipts off.
