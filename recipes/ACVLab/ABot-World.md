# ABot-World

> Experimental: offline image-conditioned generation and realtime interactive stepwise serving

## Summary

- Vendor: ACVLab (Amap CV Lab)
- Model: `acvlab/ABot-World-0-5B-LF`
- Task: image-conditioned interactive world generation
- Modes: offline generation and stepwise chunk output, with mid-generation camera keys over `WS /v1/realtime/video`
- Maintainer: Community

The ABot checkpoint and pipeline integration are Apache-2.0 licensed. The
optional TAEW2.2 decoder adapter includes the MIT notice from its upstream
implementation; obtain its weights separately from the official release.

> [!IMPORTANT]
> ABot-World currently requires `enforce_eager=True`. Current experiments show
> that disabling eager execution can reduce accuracy or generation quality; the
> root cause is still under investigation.

## Offline generation

Create `AsyncOmni` with the checkpoint path and
`model_class_name="ABotWorldCausalPipeline"`. Submit an image-conditioned
diffusion request with `height=512`, `width=832`, `num_frames=9`,
`num_inference_steps=4`, `max_sequence_length=512`, and
`extra_args={"flow_shift": 5.0}`. The official ABot checkpoint uses its native
single-directory layout and does not need a Diffusers `model_index.json`.

The bundled Wan2.2 VAE compresses space by 16 and the DiT applies a 2x2
spatial patch, so 512x832 produces 16x26 = 416 tokens per latent frame. The
FlashAttention paged-KV kernel requires this page size to be a multiple of 16.
480x832 (390 tokens) and 448x832 (364 tokens) are therefore rejected before
model execution.

Offline whole-clip frame counts must be `9 + 12k`, up to 117 frames. This
whole-clip safeguard is not a ten-tick limit on stepwise rollouts, which
decode 9 frames in the opening chunk and 12 in each subsequent chunk.

## Stepwise generation and decoder selection

The default `model_config={"abot_vae": "wan"}` uses the complete Wan2.2
decoder. Select `"taew2_2"` explicitly to use `taew2_2.pth` in the checkpoint
directory. Both retain the original Wan image encoder and the same normalized
48-channel, 16x spatial, 4x temporal latent contract. The tiny decoder is an
approximation, not a quality-equivalent replacement or a quantized Wan VAE.

```bash
python -c 'import json; from pathlib import Path; Path("actions.json").write_text(json.dumps([[[],[],[]]] * 35))'
python examples/offline_inference/diffusion/ar_diffusion_streaming_decode.py \
  --model /path/to/ABot-World-0-5B-LF \
  --model-class-name ABotWorldCausalPipeline --image /path/to/image.jpg \
  --prompt "The camera moves slowly forward through the scene." \
  --action-script actions.json --height 512 --width 832 \
  --frames-per-block 3 --temporal-compression 4 --enforce-eager \
  --model-config '{"abot_vae":"wan"}' --output-dir /path/to/abot-35ticks
```

This uses `step_execution=True`, `diffusion_streaming_output=True`, and one
`generate()` call for the complete rollout. It prepares the first image and
prompt once. The shared task runner saves decoded chunks as lossless RGB8
NumPy arrays and records their frame counts and timing in `summary.json`.
ABot checkpoint loading, default geometry, action-key adaptation, and decoder
selection remain in `vllm_omni/diffusion/models/abot_world/`; the runner contains
no ABot-specific imports or shape assertions. Native checkpoints declare their
block geometry through the two generic flags; Diffusers checkpoints continue
to read it from their transformer/VAE configs. Select the tiny decoder with
`--model-config '{"abot_vae":"taew2_2"}'`.
`--action-script actions.json` supplies one three-frame action
list per tick, for example `[[["w"],[],[]],[[],["j"],[]]]` for two ticks.
Actions must all be known at request start. For mid-rollout control, send
camera updates over `WS /v1/realtime/video` instead (below); a request uses
one or the other.

Both decoders own their temporal feature cache per session, following the
shared AR-Diffusion streaming decoder contract used by LingBot-World. Reset,
close, and fail-closed cleanup release that cache along with the session's KV.
The full decoder's persistent feature budget is separate from paged attention
KV; admission reserves both. Temporary decoder activations and model weights
are not included in the per-session persistent-state figure.

## Iris FantasyDecoder

The optional `fantasydecoder` backend accepts the same normalized Wan2.2
latents as the DiT produces. The Wan encoder still handles the input image.
To use it in the LF stepwise command above, put the Iris weights at
`FantasyDecoder/model.pt` inside the LF checkpoint directory and pass
`--model-config '{"abot_vae":"fantasydecoder"}'`. This enables the decoder
on the supported LF pipeline. Full Iris generation has additional conditioning
and a different first-frame schedule.

From the Omni source root, use the project's CUDA environment and install the
checkout containing the adapter. Make the pinned ABot-World decoder source
available to the Python process. Download only the two decoder checkpoints
for the standalone comparison.

```bash
uv pip install -e .
git clone https://github.com/amap-cvlab/ABot-World.git ../ABot-World
git -C ../ABot-World checkout --detach d4a4f2d7ed1a67f914f35558d0f98ed2de39e21c
export PYTHONPATH="$PWD:$PWD/../ABot-World${PYTHONPATH:+:$PYTHONPATH}"
export IRIS=/path/to/iris-decoder-weights
hf download acvlab/ABot-World-0-5-5B-Iris FantasyDecoder/model.pt Wan2.2_VAE.pth \
  --revision d2a58150d2362d36bbbe30093a6120e688707280 --local-dir "$IRIS"
```

### Replay saved latents

Capture one clip before decoding. For example, in the upstream
`stream_cli.py` loop collect each `latent` returned by `generate_next_block`.
Save them once in time order with the following three lines placed as indicated.

```python
blocks = []  # before the loop
blocks.append(latent.detach().cpu())  # immediately after generate_next_block
torch.save(torch.cat(blocks, dim=1).transpose(1, 2).contiguous(), "iris-latents.pt")  # after the loop
```

The file holds one floating-point tensor of shape `[1,48,T,H,W]`. Include the
opening image latent exactly once. With image conditioning the pinned Iris
CLI receives 4 latents on its first call (the prefix and three generated
latents) and 3 thereafter. The published checkpoint specifies groups of 3
with noncausal attention within each group. Upstream `decode_stream` carries
the unmatched latent forward and flushes it at the end. For two generator
blocks the decoder groups are therefore **3, 3, 1**, producing **9, 12, 4**
RGB frames. Calling cached `decode_to_pixel` directly on the arrivals 4, 3
would decode a partial group too early. [Upstream decoder](https://github.com/amap-cvlab/ABot-World/blob/d4a4f2d7ed1a67f914f35558d0f98ed2de39e21c/abot_world/iris/fantasydecoder/inference.py)

```bash
python -m benchmarks.diffusion.abot_fantasydecoder \
  --latents iris-latents.pt --fantasy-checkpoint "$IRIS/FantasyDecoder/model.pt" \
  --wan-checkpoint "$IRIS/Wan2.2_VAE.pth" --dtype bfloat16 --repeats 3 \
  --upstream --output iris-decoder.json
```

All paths replay the same GPU-resident latents, split using the checkpoint's
group size with a final short group when needed. Each pass starts a fresh
cache. The optional `--upstream` comparison calls the upstream
`decode_to_pixel(use_cache=True)` on those effective groups. The matched
Wan reference uses Omni's full Wan2.2 streaming decoder and applies the Wan
channel mean and standard deviation exactly once.

The JSON records input hashes, group sizes and warm decode FPS (RGB frames
divided by median synchronized rollout seconds). Timing excludes the warmup,
model loading, transfers, generation and video encoding. Per-frame MAE,
maximum absolute error, MSE and PSNR use float RGB in [-1,1] and a PSNR peak
of 2. Boundary entries compare the RGB change from the preceding frame to
the first frame of each new group, using a peak of 4. Frame indices start at
zero, and exact matches have PSNR `"inf"`. The upstream comparison checks
adapter parity. The Wan comparison measures decoder disagreement on this
clip. Ground-truth reconstruction quality and end-to-end serving FPS require
separate measurements.

## Realtime serving

Serve the stepwise topology with the AR-Diffusion deploy config:

```bash
vllm serve /path/to/ABot-World-0-5B-LF \
  --omni \
  --deploy-config vllm_omni/deploy/abot_world_stepwise.yaml \
  --port 8000
```

`--deploy-config` is required: the `abot_world` pipeline registers no default
deploy config, so callers that pass none keep their request-mode topology.
Clients use the generic WebSocket protocol in
[`docs/serving/streaming_video_output_api.md`](../../docs/serving/streaming_video_output_api.md).
`session.start` begins one rollout with the first frame at `image_reference`,
`width: 832`, `height: 512` and `num_frames: 12k - 3`; each AR block arrives as
a binary video chunk.

On a GPU that cannot hold the UMT5 encoder and the DiT together, add
`--diffusion-offload-config '{"mode":"module","components":["dit","text_encoder"]}'`.
The two then take turns on the GPU. The swap holds both in host RAM at once,
about 22 GB, and adds a few seconds to the start of each session. Output is
unchanged.

Mid-generation camera keys go in `session.interaction` under
`event.multi_modal_data.camera` and apply at the next chunk boundary. ABot
conditions on W/A/S/D/I/J/K/L key actions, not SE3 poses. In `state` mode each
transition lists the keys held from that point on. Keys stay held across
chunks until the next update, and a press released before the next boundary
still produces a one-frame pulse:

```json
{"type": "session.interaction",
 "interaction": {"event_id": "turn-left",
                 "event": {"multi_modal_data": {"camera": {
                   "mode": "state",
                   "transitions": [{"actions": ["j"], "client_ts_ms": 1200}]}}}}}
```

In `script` mode `frames` lists one action list per latent frame. It is
consumed three frames per chunk and padded with neutral frames once
exhausted:

```json
{"type": "session.interaction",
 "interaction": {"event_id": "dash",
                 "event": {"multi_modal_data": {"camera": {
                   "mode": "script",
                   "frames": [["w"], ["w"], ["w"], ["w", "a"], [], []]}}}}}
```

An update in one mode replaces the other mode's state. `transition_chunks`
must be omitted or zero, and a request that carries `camera_action_script`
rejects live camera updates. Chunk metadata acknowledges updates through
`started_event_ids`, `active_event_ids` and `completed_event_ids`; an update
replaced before any chunk used it is reported in `coalesced_event_ids`.

## Reproduce review evidence

Run from the repository root with the checkpoint, tokenizer, input image, and
optional tiny decoder weights already present locally. Reserve one GPU through
your cluster scheduler first. The benchmark does not select or reserve a GPU.

```bash
export ABOT_MODEL=/path/to/ABot-World-0-5B-LF
export ABOT_IMAGE=/path/to/image.jpg
export ABOT_RESULTS=/path/to/new-evidence-directory
export PYTHONPATH="$PWD"
for vae in wan taew2_2; do
  for phase in stepwise offline; do
    python -m benchmarks.diffusion.abot_review_evidence \
      --model "$ABOT_MODEL" --image "$ABOT_IMAGE" --vae "$vae" \
      --phase "$phase" --ticks 35 --repeats 3 \
      --output "$ABOT_RESULTS/$vae-$phase"
  done
done
python -m benchmarks.diffusion.abot_compare_quality "$ABOT_RESULTS"
```

- `stepwise`: 35 chunks from one `generate()` call, with the opening input
  prepared once and stateful decoding throughout.
- `offline`: the matched 117-frame whole-clip control. Quality compares its
  ten chunks with the first ten stepwise chunks. It is not a
  claim of 35-tick offline quality equivalence or official-upstream parity.

Both phases run one warmup rollout and three measured rollouts.
JSON records retain every tick, configuration, source hashes, memory snapshots,
and failures. CPU video validation, disk IO, and memory RPCs are outside timing.
Client wall time includes submission, inference, decode and CPU return, but
excludes MP4 encoding and public network transport. No profiler is enabled.
The CPU-only quality pass requires `ffmpeg`; it retains raw metric logs and
reports float PSNR plus lossless RGB8 PSNR/SSIM. Tiny-versus-Wan quality is
reported separately from streaming-versus-offline consistency.

CUDA Graph capture is disabled by construction (`enforce_eager=True` and
`warmup_cudagraph=False`), not benchmarked as an enabled optimization. Real KV
pool storage addresses and sizes must remain unchanged. Allocating pages from
that fixed pool is not a bucket-growth event; a normal clean-KV forward is not
a CUDA Graph capture. No stall is attributed to either without such evidence.

### Shared-runner validation (2026-10-11)

The shared-runner change was tested on the candidate based on
`39f01957bfb75a30ebc44cf92c6314c4a0d887ed`, with the source patch and hashes
retained separately from the historical measurements below. The final commit
and matching source hash are recorded in the PR's test results. Environment:
Python 3.12, PyTorch 2.13.0 / CUDA 13, vLLM 0.31.0, Diffusers 0.40.0,
Transformers 5.14.1; one scheduler-reserved GPU reported by the driver as
**NVIDIA L20X (140 GiB)**, driver 570.133.20, TP=1, BF16 eager.

Both `wan` and `taew2_2` passed one-request, three-tick GPU smoke checks:
finite RGB output at 512x832 with 9/12/12 frames, 33 frames total. The action
script used W, J, then D for each tick's three latent frames; seed 42 and the
prompt above were fixed. These cold smoke runs include startup and output IO;
they are not latency baselines or new 35-tick performance measurements.
The focused CPU regressions passed 103 tests, including generic checkpoint
geometry, pipeline overrides, error propagation, and incomplete-rollout checks.
The example tests are covered by the existing Buildkite CPU-simple sweep of
`tests/` outside the separately routed diffusion/engine/model-executor suites.

The canonical comparison attempted the unmodified official implementation at
[`5c3f7260f2346ebb60a49efb81a7db5bfe15d7e5`](https://github.com/amap-cvlab/ABot-World/tree/5c3f7260f2346ebb60a49efb81a7db5bfe15d7e5),
using checkpoint revision `6e1e819fbba9aa462d21b89837706efc0e6223a3` and full
Wan decoding. The DiT weights' SHA256 is
`fab41e21ee927eeebfd4d9d5b7120d0660f39d22c54fae45178b1db2e0fba127`.
Both paths used the same resized 512x832 official example image, prompt,
W/J/D controls and seed; even with matched inputs, canonical BF16/global RNG
and Omni FP32/session RNG are not bitwise aligned.

**Concrete blocker:** the installed `flash_attn` namespace does not expose
`flash_attn_varlen_func`. The official run fails before its first output chunk
with `AttributeError` in `wan/modules/attention.py:255`. Selecting the official
SDPA default does not unblock it: `wan/modules/causal_model.py:1196` explicitly
requests `backend='flash_attn'` for cross-attention. No official model or
attention code was patched, and no shared environment packages were replaced.
The import-level prerequisite can be checked in the canonical environment:

```bash
python -c 'import flash_attn; assert callable(getattr(flash_attn, "flash_attn_varlen_func", None)), "canonical FlashAttention API unavailable"'
```

Logs, frozen checkpoint/input hashes, the canonical driver and Omni RGB chunks
were retained outside the repository. There are no paired canonical outputs
or canonical PSNR/SSIM results yet. Qualification remains **Omni serving
consistency and integration smoke only**, not canonical quality equivalence,
weight-conversion/DMD/action-adapter equivalence, or official performance parity.
Rerun the paired comparison once a compatible canonical FlashAttention build
is available; matching a seed alone is not an exact-output oracle.

### Historical measured validation (2026-09-21)

The typed Session/Tick path measured here has since been removed; its rows
remain as historical data.

These measurements predate the current-head integration. They are historical
serving-consistency evidence, not a rerun on the final PR head or a comparison
against the canonical ABot implementation. Do not use them to qualify native
weight conversion, DMD scheduling, or action-adapter equivalence to upstream.

One scheduler-reserved **NVIDIA H200**, TP=1, BF16 eager, 512x832,
seed 42, four DMD steps plus one clean-KV forward per tick. Environment:
Python 3.12, PyTorch 2.13.0 / CUDA 13, vLLM 0.29.0, Diffusers 0.38.0,
Transformers 5.14.1. Both streaming
modes completed 35 ticks / 417 frames per rollout with finite RGB output.

Each value below is the median across three measured runs, excluding the
separate warmup. Steady statistics exclude the first chunk. The first-chunk
figure is CPU-ready chunk latency, not a network-delivered single-frame TTFT.

| Decoder / API | First chunk (ms) | Steady median (ms/tick) | Steady p95 (ms/tick) | Sum of 35 tick intervals (s) |
| --- | ---: | ---: | ---: | ---: |
| Full Wan / typed | 570.1 | 614.6 | 661.3 | 21.617 |
| Full Wan / stepwise | 606.3 | 611.9 | 628.1 | 21.460 |
| TAEW2.2 / typed | 858.3 | 295.7 | 316.0 | 11.073 |
| TAEW2.2 / stepwise | 870.7 | 295.3 | 323.3 | 11.161 |

The tiny path still uses the full Wan encoder for the input image, moving it
onto the GPU for encoding and back to CPU afterward. It improves steady decode
cost but does not improve first-chunk latency in this experiment. No separate
DiT/VAE operator times were measured, so these totals must not be used as an
operator attribution or an asynchronous-overlap claim.

Persistent **full Wan** decoder state measured **3,006,062,592 bytes/session**
(2.800 GiB), within the **3,040,460,800-byte** reservation (2.832 GiB).
Most cached features are FP32 even with BF16 weights; budgeting only BF16
underestimates residency. The total model-owned reservation, including image,
prompt and action conditions, is 3,131,236,352 bytes/session, separate from KV.
Tiny decoder state measured and reserved **17,891,328 bytes/session**.

Both backends retained two live decoding sessions. All six interleaved chunks
(A0/B0/A1/B1/A2/B2, with different camera controls) were bit-identical to their
corresponding solo controls. Each cache stayed bounded, closing A preserved B,
and closing both left no decoder state. Full-Wan peak PyTorch allocated memory
was 46.078 GiB; tiny peak was 41.775 GiB with this configuration. These include
the configured fixed KV pool (`gpu_memory_fraction=0.15`) and are not minimum
GPU-memory requirements or total driver memory usage.

For the control-free first 117 frames (**10 ticks**, `9 + 9 * 12`), all 40
same-backend chunk comparisons (two backends, typed versus offline and
stepwise) were bit-exact: SSIM=1, PSNR=infinity. The offline reference uses the
same per-frame decoder, isolating chunking and paged-KV changes rather than
whole-clip convolution kernel selection. Separately, tiny versus full Wan had
mean per-chunk float PSNR **30.13 dB** and RGB8 SSIM **0.7988**. This is a
single-scene consistency check, not a general image-quality certification.

All KV pool storage identities and sizes remained fixed at the snapshots;
CUDA Graph was disabled. The largest measured non-warmup full-Wan interval was
**802.1 ms** at zero-based typed tick **33**; it is retained in the data, not
labeled as a capture or bucket-growth stall without supporting evidence.

CPU regression checks (matching vLLM installation and pytest dependencies;
no checkpoint or GPU allocation needed):

```bash
pytest -o addopts= tests/diffusion/models/abot_world \
  tests/diffusion/ar_diffusion/test_streaming_decode.py \
  tests/diffusion/ar_diffusion/test_capability_runner.py -q
pytest -o addopts= tests/diffusion/models/abot_world tests/diffusion/ar_diffusion \
  -m 'core_model and cpu' --run-level=core_model -q
```

The focused run passed 79 tests. The broader diffusion CPU sweep passed 224
tests with 14 skipped and 1 deselected. The new CPU cases are already covered
by the existing Buildkite `tests/diffusion -m 'core_model and cpu'` sweep.

## Current limitations

- Only the `ABot-World-0-5B-LF` causal student checkpoint is supported.
- Mid-generation updates cover camera keys only; prompt updates are not wired
  on the stepwise path.
- AR-Diffusion stages require one replica.
- Stepwise mode emits multiple blocks from one request, and `max_num_seqs`
  must be one.
- SP/USP, pipeline/CFG parallelism, HSDP, VAE parallelism, quantization, Cache-DiT, and TeaCache are not supported.
- No AMD GPU, Ascend NPU, or Intel GPU support is claimed.
- DiT, clean-context KV commit, and VAE decode are serial; no asynchronous
  decode speedup is claimed.
- Reference images (5-view surround) are not yet integrated.

## References

- Checkpoint: <https://huggingface.co/acvlab/ABot-World-0-5B-LF>
- Official implementation: <https://github.com/amap-cvlab/ABot-World>
- Shared stepwise binding: <https://github.com/vllm-project/vllm-omni/pull/6844>
- Shared stateful decoder: <https://github.com/vllm-project/vllm-omni/pull/6533>
- Streaming video protocol: [`docs/serving/streaming_video_output_api.md`](../../docs/serving/streaming_video_output_api.md)
