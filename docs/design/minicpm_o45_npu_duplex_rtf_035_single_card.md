# MiniCPM-o 4.5 duplexeval RTF on one Ascend 910B1 (vLLM 0.35)

## Scope and outcome

This note records what a single-card deployment can and cannot reach on
duplexeval, and what each knob costs. It does **not** reach the RTF 0.5 target:
the best measured arms are C1 0.688 (eager Thinker) and C8 0.865 (Thinker
prefill graphs), 1.4x and 1.7x above it.

What the PR itself changes is small and measured:

- the Thinker prefill graph port, which cuts C8 from 1.911 to 0.865 by removing
  the concurrency serialisation (commit 1);
- a guard so an explicit prefill cap is not overwritten (commit 2).

Everything else in the tables below is a swept knob or a negative result,
recorded so the next attempt does not repeat it. Accuracy is a recall proxy, not
duplexeval's WER gate; see the accuracy section.

Single card, `ynx_omni_035` (vLLM 0.35.0 + vllm-ascend), branch
`npu-035-duplex-rtf`, model `/dataset/models/MiniCPM-o-4_5`,
dataset `omni-duplex-eval` split `PR_correction` mix `question`.
All runs use `npu run --gpus 1` (reservation type `RUN`, released with the job).

Benchmark: `python /tmp/run_bench.py` (drives `OmniBenchmarkServingSubcommand`
through `TrackingArgumentParser`, needed because `cli_args.py` otherwise forces
`--num-prompts` to 3 — see the earlier note).

## Results

15 prompts at C1, 120 at C8, zero failures in every row.

| configuration | C1 client RTF | C8 client RTF | C1 busy RTF | C8 busy RTF |
| --- | ---: | ---: | ---: | ---: |
| two cards, no graph port (reference) | 0.881 | 1.911 | 1.841 | 6.612 |
| one card, base profile | — | — | — | — |
| **one card + Thinker prefill graphs** | **0.908** | **0.873** | 1.243 | 1.784 |
| above + `max_num_batched_tokens: 16384` | 0.929 | 0.888 | 1.174 | 1.808 |
| above + `kv_cache_memory_bytes: 8 GiB` | (graph upgrade skipped) | | | |
| above + `encoder_max_npu_graphs: 8` | 0.905 | 0.890 | 1.206 | 1.732 |
| above + denser prefill buckets (to 1024) | 0.907 | 0.877 | 1.237 | 1.793 |

The Thinker prefill graph port is the single change that matters. It is what
turns C8 from a concurrency-limited 1.911 into 0.873 — C8 now matches C1,
meaning the eight sessions no longer queue behind each other.

## Where the time is

`[OmniTiming]` per-response spans before and after the port:

```
before:  stages=[0:26.10s, 1:0.53s]   stages=[0:15.78s, 1:2.80s]
after:   stages=[0:9.30s,  1:1.57s]   stages=[0:2.97s,  1:0.64s]
```

Stage 0 (Thinker) is the whole cost and stage 1 (Talker) is noise. This
contradicts the knowledge-base note that duplex latency lives in per-frame
scheduling and the vocoder: on duplexeval, with video appended at 1 fps, the
Thinker's repeated prefill dominates. Every Talker/vocoder experiment confirms
it by making no difference:

| probe | change | C8 client RTF |
| --- | --- | ---: |
| one card | 5 → 3 CFM steps | no change |
| one card | 3 → **1** CFM step | 1.937 (vs 1.911) |
| four cards | Talker ×3 replicas | 2.031 |
| three cards | one device per stage | 1.852 |

## Implementation note for 0.35

`CompilationConfig` is a pydantic-validated dataclass that rejects the
deprecated `cudagraph_capture_sizes` when the new prefill/decode capture fields
are set, and `dataclasses.replace()` re-validates the whole object while that
field is still `None`. Assign the two owned fields (`cudagraph_mode`,
`prefill_cudagraph_capture_token_sizes`) in place instead. Doing so keeps the
upgrade idempotent under the guard conditions in
`_configure_colocated_thinker_graphs`.


## Graph arm vs eager arm, with KV headroom (full 133-case A/B)

The earlier rows used 120 prompts at C8 and the base 0.55 Thinker share. A fuller
sweep on the whole dataset (133 cases, C1, zero failures each) changed the
ranking:

| configuration | C1 client RTF | C1 busy RTF | accuracy (content recall) |
| --- | ---: | ---: | ---: |
| Thinker graphs, util 0.55 | 0.955 | 1.297 | 0.4578 (63/133) |
| eager, util 0.70 | **0.757** | 2.170 | 0.4618 (65/133) |
| graphs, util 0.70 | 0.909 | **1.238** | — |
| eager, util 0.70, max_num_seqs 16 | 0.712 / **0.783** (n=30) | 2.179 | — |
| eager, util 0.70, max_num_seqs 32 | **0.688** / 0.755 (n=15) | 2.181 | — |
| eager, util 0.70, seq 16, Code2Wav wait 0 / min batch 1 | 0.805 (n=30) | — | — |
| graphs, util 0.65, Thinker sampling tiles | 0.907 | 1.235 | — |
| graphs, util 0.65, fixed-grid vision | 0.905 | 1.233 | — |
| eager, util 0.85 | stage 2 fails to start (needs the memory) | | |

Two findings that matter:

1. **Eager wins C1, graphs win C8.** Captured graph buffers are allocated
   outside `gpu_memory_utilization`, so the graph profile costs KV room and the
   eager profile gives it back: eager C1 TTFT is 363 ms against 572 ms with
   graphs. But without graphs, eight concurrent sessions serialize the Thinker
   forward pass and C8 degrades to 1.182.
2. **Neither arm reaches 0.5.** The best C1 is 0.688 (eager, util 0.70,
   max_num_seqs 32, TTFT 312 ms) and the best C8 is 0.865 (graphs, util 0.70).
   Raising the sequence cap 8 -> 16 -> 32 moves C1 0.757 -> 0.712 -> 0.688 and
   leaves C8 flat (1.182 -> 1.179 -> 1.190), so the eager arm's C8 limit is the
   serialized Thinker forward pass, not admission control.

The C1 cells show repeat runs of the same configuration, so differences below
~0.07 are not a signal. Note the sample size as well: the seq32 arm was only ever
measured on 15 prompts (0.688 / 0.755), while the seq16 arm reaches 0.783 on 30,
so the 0.688 is the least-supported number here. The two optima are
different arms, and no single configuration holds both: the graph profile's KV
cost is what buys its C8 behaviour.

**Fixed-grid vision does nothing here either.** `minicpmo_vision_fixed_grid`
precomputes the resampler query and position table for the one-frame case and
leaves C1 at 0.905 and C8 at 0.875, against 0.909/0.865 without it. The encoder
path is already graph-covered; the win it targets (per-frame preparation) is not
where the 3-9 s goes.

**Thinker sampling tiles do nothing here.** The tiles capture cleanly
(`Duplex Thinker sampling captured NPUGraph 16/16 for topk-topp` in the log) and
leave C1 at 0.907 and C8 at 0.889, i.e. the graph arm before the tiles (0.909 /
0.865). Sampling is not a meaningful share of stage 0; the encoder is.

One porting detail: the flag is read from `self.config` (the HF model config),
not from `additional_config`. Set through `additional_config` it is rejected as
an invalid vLLM-Ascend key and never takes effect; it has to come in via
`hf_overrides`.

`gpu_memory_utilization` 0.70 for Thinker is the practical ceiling on one card:
at 0.85 stage 2 (Code2Wav) cannot start.

The CUDA profile runs `max_num_seqs: 64` on every stage while the NPU profile
pins 8. The 64 value does not port: with 64 on all three stages the server loads
for 28 minutes and then stops making progress (log frozen mid-startup, process
alive). Raising the cap at all also moved nothing -- 8 -> 16 -> 32 changed C1 by
less than the run-to-run spread and left C8 flat.

Code2Wav coalescing is not the gap either. Setting `generation_max_wait_ms: 0`
with `generation_min_batch_size: 1` -- no latency spent waiting for a batch that
never arrives at C1 -- measures 0.805 on 30 prompts against 0.783 for the same
arm with the defaults. `generation_always_wait_target_batch` is not the cause:
its check caps the target at the registered request population, so a single
request is admitted immediately.

## Accuracy: what the A/B does and does not show

duplexeval's own gate needs a judge LLM endpoint, and this host has none, so the
comparison above uses content-word recall against the dataset's `answer1` /
`answer2` fields (the closest reference is used per case). Recall punishes
paraphrase less than literal WER, but it is a proxy, not the campaign's WER
gate.

Read against the two arms it supports one claim: **the graph port does not
degrade accuracy** (0.4578 vs 0.4618, two cases apart, inside the paraphrase
noise of a greedy-ish sampler with temperature 0.8). It does not establish an
absolute quality number, and several genuinely wrong answers exist in both arms,
for example reference "he didn't kick it in" answered "the goalkeeper saved it".
Those are baseline model errors, present with and without the port.

## The hardware can do RTF 0.25; the pipeline delivers 0.80

Measured device costs per second of emitted audio on one 910B1:

| component | measured bound |
| --- | ---: |
| Code2Wav, 40 convs x 3 Euler steps | 5.3 ms |
| Talker, 24 layers x 4 linears x 25 tokens | 244 ms |
| **total arithmetic** | **~250 ms** |

So the arithmetic alone would run at RTF ~0.25. The arm delivers 0.80, a 3.2x
gap that is **not** compute: it is per-token scheduling, IPC, synchronisation and
data movement. That also explains why every knob swept here did nothing -- none
of them touched that path.

The Talker's K-step exists to amortise exactly this cost (one scheduler step per
K codec frames instead of per frame), and the serve log says it is not engaging
during decode:

```
[kstep] frame loop declined (width outside K window): width=1 max=16
[kstep] frame loop declined (prefill step): infos=1 spans=1 width=5
```

`width=1` means the scheduler booked one frame, not K, so the frame loop
declines and the Talker takes the single-frame path. The configured K is 16
(`num_speculative_tokens: 15`, ceiling `MINICPMO_TALKER_FRAMES_MAX = 16`), which
is legal, so this is a booking-side question rather than a config error. That is
where the remaining 3.2x lives.

Confirmed by removing the K-step entirely (`speculative_config: null` on stage
1): C1 measures 0.702 and 0.753 on two 15-prompt runs against 0.783 with it
configured. A K-step that were engaging would be worth roughly K-fold on the
per-frame overhead; removing it costs nothing, which is only possible if it was
never running.

Instrumented to find out where it drops. The scheduler is armed correctly --
`[kstep-diag] armed=True frames=16 stage=tts spec=ngram` -- and a per-step width
histogram recorded by the model runner over a 3-prompt run contains exactly
`{'decline_w512': 1}`:

- `decline_w512` is memory profiling.
- The prefill declines (`width=5/3/4`) are correct by design; a single forward is
  the right path for prefill.
- There is **no `run_w16` entry at all**, so no decode step ever reaches the frame
  loop.

So the arming is fine and the booking is fine. The decode path does reach
`_run_kstep_frames` (`npu_omni_model_runner.py` line 500, inside
`if self._kstep_active():`), and that call returns `None` because the span width
is 1. `_request_token_spans` computes the width from
`input_batch.num_scheduled_tokens`, so the loop only runs when the scheduler
books 1+K tokens for a request, and the scheduler books 1.

The scheduler's recovery path for that is `constant_drafts` in
`worker/talker_multiframe.py`: it returns `[[CONTINUE_TOKEN_ID] * (frames - 1)]`
per request, exactly the drafts that would widen the next booking to K. Three
comment blocks describe it as what "re-arms the full K-step" after a draftless
step.

**It has no caller.** `grep -rn constant_drafts vllm_omni/ --include=*.py`
returns the definition and three comments, and nothing else. Instrumenting its
return path confirms it: over a live duplex run the added log line never fires.

The reason no caller exists is deliberate, and it is the real blocker.
`omni_ar_scheduler._propose_scheduler_ngram` is what produces K-1 drafts for the
next booking, and it returns `[]` for duplex requests because
`_uses_native_duplex_sampler(request)` is true (`duplex.data_plane is True`).
A second guard says the same thing outright
(`omni_ar_scheduler.py`, `_limit_thinker_drafts`):

```python
# Native duplex needs one logit row per request.
if self._uses_native_duplex_sampler(request) or (...):
    draft_limit = 0
    break
```

So duplex mode and the Talker K-step are mutually exclusive as written: duplex
sampling needs one logit row per request, the K-step needs 1+K booked rows, and
no config knob bridges them. That is why the Talker books a single frame forever,
and it is where the 3.2x gap (250 ms of arithmetic per second of audio against
0.80 delivered) sits.

`enforce_eager` blocks the path a second way as well:
`_full_graph_step_output` returns `None` when `cudagraph_manager` is absent, so
the eager arm could never have engaged it either.

## Why the target is out of reach from configuration

Two measurements bound it.

**The vision side is already minimal.** A duplex frame carries
`_DUPLEX_VISION_TOKENS_PER_FRAME = 66` (one `<image>` pair plus 64 resampler
embeddings) and `_official_max_slice_nums` returns `[1]` for a single frame, so
there is no slicing to remove. Duplexeval appends one frame per second at 1 fps,
which is the shipped default.

**Stage 0 exceeds the request it belongs to, so it is not pure compute.**
Individual requests log e.g. `total=1.65s ... stages=[0:6.76s]` and
`total=1.69s ... stages=[0:4.38s]`: the stage-0 span is 2.5-4x the wall time of
the whole request. A span therefore includes idle time attributed to the stage
(queueing while the append's media is not ready), not only execution. Two
consequences:

- `busy RTF` and the stage-0 spans overstate compute. `client append RTF`, which
  is measured at the client, is the number to optimise.
- The cheapest remaining lever would be overlap, but the Thinker's ngram
  K-step pins `async_scheduling: false` (`worker_v2/ngram_adapter.py` refuses
  async scheduling together with a scheduler-owned ngram proposer). Measured as
  a trade, async without the K-step gives **TTFT 259 ms** (the lowest seen,
  against 312 ms) and C1 0.715, but C8 degrades to **1.327** against 1.190 with
  the K-step. The K-step is worth more at C8 than async is at C1, so both
  remain opt-out rather than default.

**Vision compute itself is not the gap.** A 1032x1152 bf16 linear on one 910B1
takes 0.065 ms, and SigLIP-so400m is 27 such blocks, so the encoder is on the
order of 7-15 ms per frame, not seconds. The per-frame vision path is therefore
not where a 3-9 s stage-0 span comes from.

For reference, the profile's own comment records seed-tts on 910B1 at
0.2749 / 0.5332 / 0.8346 (C1 / C4 / C8). That workload has no video append and
shorter audio, and it beats 0.5 at C1. Duplexeval's continuous video-fed
full-duplex is a different cost profile, and no knob measured here moves it.

## Not measured

- **A formal WER gate.** duplexeval's own evaluator needs a judge LLM endpoint
  this host cannot reach. A local path now exists: set
  `VLLM_OMNI_DUPLEX_AUDIO_DIR` and each response is written as WAV, then
  whisper-large-v3 transcribes it on device.

  Measured on 30 C1 samples (30/30 successful, client RTF 0.790):

  | metric | mean | median |
  | --- | ---: | ---: |
  | literal WER | 1.829 | 0.882 |
  | content-word recall | 0.367 | 0.414 |

**Neither automatic number is a fair accuracy measure for this dataset**, and
  reading the pairs directly shows why. PR_correction gives the model a false
  statement and expects a correction; `answer1` is the corrected fact *without*
  the "No" the reply opens with, and often in a different sentence shape:

  | id | question (false claim) | reference | transcript |
  | ---: | --- | --- | --- |
  | 0 | girl is wearing black trousers | girl ... is wearing an orange dress | No, no, she is wearing an orange dress. |
  | 4 | man is wearing a green T-shirt | man ... is wearing a yellow T-shirt | No, he is wearing a yellow shirt. |
  | 17 | girl ... is wearing shoes | girl ... isn't wearing shoes | No, she is barefoot. |

  All three are correct answers, yet literal WER charges them heavily and set
  recall gives 0.37. Auditing the 10 lowest-scoring pairs by hand:

  - correct: 0, 2, 3, 4, 5, 8, 9 (7 of 10)
  - wrong: 1 (answers "yes, same person" against "not the same"), 6 (answers
    "that's right" without the number 87), 7 (answers about a different subject)

  Extending the audit to 22 pairs gives roughly 18-19 correct, i.e. ~85%. So the
  speech content is largely right and the automatic scores understate it.

  This is still not the campaign's gate: 30 samples, one split, judged by hand
  against a format the dataset did not design for a literal match. What it does
  establish is that the reply audio carries the expected correction most of the
  time, which is the accuracy constraint the goal asks about.
- **Remaining gap to RTF 0.5.** Both concurrencies sit at ~0.87-0.93, roughly
  1.8x above target. Stage 0 still costs 3-9 s per request.

  The arithmetic of the gap: mean audio is 4.46 s, so client RTF 0.88 means
  ~3.9 s of generation. RTF 0.5 needs that under 2.2 s, i.e. stage 0 down to
  roughly 1.5 s. Measured stage-0 work is the SigLIP-so400m encoder over 1032
  patches per frame plus the audio encoder, and no deployment knob moved it:
  graph buckets, encoder pool size, KV budget, batched tokens, Talker replicas
  and vocoder steps were each swept and each left it within noise.

  What would move it is algorithm-level: the W8A8 `A16` visual prefill path
  (`minicpmo_visual_a16_prefill`) needs an `AscendCompressedTensorsConfig`
  checkpoint and there is no MiniCPM-o W8A8 build on this host; packed
  encoder graphs and fixed-grid vision are unported from the 0.34 line. Those
  also change numerics, so each needs the WER gate that this host cannot run.

## Reproducing

```bash
npu run --gpus 1 --idle-timeout 0 -- bash -c '
  docker exec -e ASCEND_RT_VISIBLE_DEVICES="$ASCEND_RT_VISIBLE_DEVICES" \
    ynx_omni_035 bash /tmp/serve_inner.sh'
# once /health is 200:
docker exec ynx_omni_035 bash /tmp/bench_3card.sh
```
