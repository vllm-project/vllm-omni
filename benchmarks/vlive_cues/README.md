# Does a brief visual cue change the next click?

A client sees two squares. Click the brighter one unless two arrows point in
opposite directions. In that case click the dimmer square, even if the arrows
disappear before the click. Ignore two parallel arrows.

Each shuffled pair shares the same square positions and brightness. One trial
shows opposing arrows for 40, 80, 120 or 160 ms. Its control shows parallel
arrows or no arrows. Both arrow patterns also appear mirrored.
The last frames are identical. A client that always picks
the brighter square gets half the trials right and zero complete pairs.

## Replay

From the repository root, use Python and Pillow to export a fresh directory.

~~~bash
work=$(mktemp -d)
python -m benchmarks.vlive_cues generate "$work/run" --seed 3 --pairs 75 --period-ms 200
~~~

Seed 3 is for reproduction. Omit `--seed` to draw a new seed for evaluation.
Use the same code and Python version for export and scoring. The scorer
checks the regenerated schedule against the private `config.json`. Each
export receives a new random ID, even if the seed is reused.

Give the replay harness only `$work/run/input/` and the task instruction.
Keep the config, pair membership and scores away from the client. Reset
the client's trial memory between layouts, keeping the instruction. Otherwise
a client can alternate answers on repeated layouts without using the arrows.
A trace alone cannot verify this reset or prove that a client saw a cue.

- Read `manifest.json` for the run ID, trial count, period and frame interval.
  The ID matches a trace to its export. It does not authenticate a trace.
- Present `<trial>_<offset>.png` in numeric order. Trial IDs and offsets start at zero.
  Each 192 × 112 frame is scheduled at `trial * period_ms + offset` milliseconds
  on one client clock. The files cover the period in 10 ms steps. The arrows
  start at 20 ms and disappear at the exclusive end of their duration.
- Choose 200 or 250 ms per trial for five or four opportunities per second.
  Keep the schedule running through stalls. A client can subsample frames.
  Do not expose future frames, filenames or the seed to the model.
- Record all clicks in arrival order. Copy the originating trial ID through
  the request and response, even across a deadline. Use integer pixel
  coordinates from the top left and integer `at_ms` relative to the start
  of the run. Break timestamp ties by array order.

A minimal `trace.json` looks like this. Replace the run ID with the manifest
value and the sample click with the client's observations.

~~~json
{"run_id":"<run_id>","clicks":[{"trial":0,"at_ms":150,"x":48,"y":75}]}
~~~

~~~bash
python -m benchmarks.vlive_cues score "$work/run" trace.json
~~~

This offline tool exports stimuli and scores traces. The client owns playback,
capture timing and inference. For comparisons, report the client, model and
code revisions, hardware, sampling policy, concurrency, warm-up and whether
timestamps were simulated. Scripted traces only validate scoring.

## Reading the result

Only the first click in a trial's half-open period can score. The click must
land inside the target's 29 × 29 pixels at or after 20 ms. Earlier clicks count
as `premature`. Further in-period clicks are `ignored_retries`. Clicks at or
after the deadline count toward `late_clicks` for the original trial. No in-period
click means a timeout. Unknown trials, decreasing timestamps and clicks before
the start of their own trial invalidate the trace.

- `correct_per_s` divides correct first clicks by the full scheduled duration.
  `windows_4_to_5_hz` counts complete five-second windows with 20 to 25 hits
  by click time. Windows start every second, overlap, and exclude the right
  endpoint. Runs shorter than five seconds have zero windows. A qualifying
  window needs at least 20 of 25 trials at 200 ms, or all 20 at 250 ms.
  Compare runs at the same period and check the error rates as well.
- `pair_accuracy` is the fraction of pairs with both trials correct.
- `false_switch_rate` is the fraction of controls whose first in-period
  click selects the dim square, including premature switches. `control_failures`
  also counts other control errors and timeouts. `controls_by_symbol`
  separates blank and parallel controls with their trial counts.
- `cue_miss_rate` is the fraction of swap trials without a correct first
  click, including timeouts. These are action-level error rates. A click
  alone cannot distinguish a missed observation from a bad decision.
- `correct_while_visible` and `correct_after_cue` split successful swap trials
  by cue expiry. `cue_to_correct_p50_ms` and `cue_to_correct_p95_ms` use
  nearest ranks over those successes, measured from scheduled cue onset.
  Both are `null` when no swap trial succeeds. A response beyond the
  deadline counts as a miss and contributes no latency. Read these values
  alongside `cue_miss_rate`. The `cues_by_width_ms` breakdown gives the
  trial count, misses, miss rate and both latency percentiles for each
  tested duration. Only conditions present in the run appear in breakdowns.
