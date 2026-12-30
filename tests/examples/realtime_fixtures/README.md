# Shared realtime fixtures

Each JSON file is one conversation that any realtime client can replay. It names
no language, player or test framework, so different clients can run the same file
and must end in the same state.
[`test_realtime_web_profiles.cjs`](../test_realtime_web_profiles.cjs) replays the
files against the Realtime Web UI.

For each entry in `variants`, a runner opens a new session, waits until the server
has accepted it, then carries out `steps` in order. It should fail on a step or an
expectation it does not know, and on an empty list of variants or steps.

| Field | Meaning |
| --- | --- |
| `description` | What happens and what the client must do. |
| `profile`, `turn_mode` | The Web UI profile and turn mode to use. `qwen3-turn` with `vad` means that the server detects speech (`server_vad`) and speech interrupts a reply (`interrupt_response: true`). |
| `sample_rate_hz` | Rate of the reply audio. It is 24000, the rate the Web UI plays at, so nothing is resampled and one frame is one sample. |
| `variants` | Each has a `name` and the server `events` that set it apart. |
| `steps` | What happens, in order. `do` names the step. |

The number of frames in `render` and `render_silence` must be a multiple of 128,
because the Web UI's player always renders 128 at a time.

| Step | Meaning |
| --- | --- |
| `receive` | Deliver `event` from the server and let the client settle. |
| `receive_audio` | Deliver one `response.output_audio.delta` for `response_id` with `frames` samples of 16-bit PCM at `sample_rate_hz`. The samples must not be zero. |
| `receive_variant_events` | Deliver the `events` of the current variant. |
| `render` | Run the player until it has rendered `frames` more frames of reply audio. A silent lead-in from a jitter buffer does not count. Count the frames taken from the queue, not the samples that differ from zero, since a fade-in starts at zero. |
| `render_silence` | Run the player for `frames` frames. All of them must be silent. |
| `expect` | Compare every field listed with the client. |

| Expectation | Meaning |
| --- | --- |
| `rendered_frames` | Frames of reply audio the player has rendered since the start. |
| `queued_frames` | Frames that wait in the player and have not been rendered. |
| `acknowledged` | Every `playback.ack` sent so far, in order. Compare the whole list, but only `response_id` and `played_ms`. Milliseconds round to the nearest one, so 256 frames at 24 kHz (10.67 ms) are 11 ms. Check it only while `rendered_frames` is at most 256, as explained below. |
| `microphone_open` | Whether captured audio would be uploaded now. |

A client may acknowledge at intervals while audio plays, but not before more than
256 frames (10.67 ms) of a reply have been rendered. Up to that point only an
interruption or the end of playback may send a `playback.ack`, so every client
has the same list. This is a rule for replaying these files, not a limit in the
realtime API.
