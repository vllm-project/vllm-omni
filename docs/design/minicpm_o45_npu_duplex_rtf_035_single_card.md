# MiniCPM-o 4.5 Duplex on Ascend 910B1 with vLLM 0.35

## What changes

Each audio/video append can require a new Thinker prefill. The stock
FULL_DECODE_ONLY profile captures decode only. For a local single-card
910B1 Duplex deployment with one MRv2 replica per stage and no sharding,
the plugin selects FULL and prefill token buckets 80, 96, 160, 240, 320
and 400. Reusing graphs can reduce dispatch overhead for matching shapes.

The plugin checks the selected device and copies the compilation config
before changing it. Eager execution, explicit stage CLI compilation
overrides, existing prefill buckets and explicit prefill caps retain their
settings. The deployment YAML and session limit are unchanged.

## Historical measurements

These observations precede the review fixes. The benchmark used
Omni-DuplexEval PR_correction, question mix, vLLM 0.35.0 with vllm-ascend.
The original sweep reported 15 prompts at C1 and 120 at C8 with zero
request failures. Client RTF and Busy RTF have different timing boundaries.

| configuration | C1 client RTF | C8 client RTF | C1 busy RTF | C8 busy RTF |
| --- | ---: | ---: | ---: | ---: |
| two cards, no graph port (reference) | 0.881 | 1.911 | 1.841 | 6.612 |
| one card, base profile | — | — | — | — |
| **one card + Thinker prefill graphs** | **0.908** | **0.873** | 1.243 | 1.784 |
| above + `max_num_batched_tokens: 16384` | 0.929 | 0.888 | 1.174 | 1.808 |
| above + `kv_cache_memory_bytes: 8 GiB` | (graph upgrade skipped) | | | |
| above + `encoder_max_npu_graphs: 8` | 0.905 | 0.890 | 1.206 | 1.732 |
| above + denser prefill buckets (to 1024) | 0.907 | 0.877 | 1.237 | 1.793 |

The 1.911 reference used **two cards**, while 0.873 used one card.
A matched one-card run without the graph change is missing. These rows
cannot isolate the speedup from graph capture. The observed stage 0
spans ranged from about 13–26 s in the reference examples to 3–9 s with
graphs. Stage spans may overlap and include waiting.

## Other configurations

The sweep also recorded the following C1 results. Rows with fewer than
133 cases or repeated measurements should be interpreted separately.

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
| graphs, util 0.70, `minicpmo_talker_compact_decode` | 0.907 | — | — |
| eager, util 0.85 | stage 2 fails to start (needs the memory) | | |

With Thinker utilization 0.70 the graph configuration recorded C8 client
RTF 0.865. Eager C8 results at sequence caps 8, 16 and 32 were 1.182,
1.179 and 1.190. A four-card run with three Talker replicas recorded
2.031. Those experiments do not isolate replica count under the same
single-card graph configuration. None of these runs reached RTF 0.5.

Content-word recall against the closest reference was 0.4578 for graphs
and 0.4618 for eager over 133 cases. The two runs used different memory
settings. This proxy cannot establish official correction accuracy or WER
parity.

## Concurrency and Talker step width

One configuration recorded client RTF 0.879 at C1 and 0.877 at C8
(16 prompts at C8). Similar client RTF does not establish the absence
of queueing. Measure enqueue-to-admission time per request and vary
replica count and sequence cap independently before attributing a limit.

The K=8 probe (seven speculative tokens) recorded client RTF 0.881,
compared with 0.909 at K=16. At a matched output duration, twice as
many steps would also double the contribution of a fixed per-step
overhead. Neither actual step counts nor matched output durations and
step timings were recorded. These RTFs alone cannot identify a fixed
cost or predict a benefit from wider steps.

K=24 and K=32 failed before stage 1 became ready with
`LocalReplicaStartupError`. The cause remains unknown. These startup
failures do not establish a hardware or graph limit.

## Collecting response audio

Set `VLLM_OMNI_DUPLEX_AUDIO_DIR` to an empty output directory before a
Realtime DuplexEval generation run. Each nonempty response is saved as
`<split>/<sample_id>__<response_id>.wav` at the negotiated sample rate.
The runner escapes path separators in identifiers. WAV export adds I/O,
so use the same setting for both arms of a timing comparison.

**Use `--overwrite` or a fresh response directory to collect WAVs.**
Cached JSON has no PCM. A cache hit logs a warning and skips WAV export
without regenerating the sample. Use a fresh audio directory as well to
avoid mixing response IDs from earlier runs. Check for export warnings
and verify coverage before scoring WER. Export alone does not run ASR
or the official correction judge.
