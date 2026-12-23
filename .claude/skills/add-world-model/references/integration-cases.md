# World Model Integration Cases

Sources inspected on 2026-10-26 (Vidu S3 multi-hardware audit inspected on
2026-12-21 against `main` `494ea7ca8`): PR descriptions, relevant discussions,
and selected implementation files. The Hy-Nomas case also uses the supplied
integration conversation. Reported model results belong to these historical
revisions; they were not rerun while writing this skill.

## Source index

| Case | PR | Inspected revision | Relevant decisions |
| --- | --- | --- | --- |
| Hy-Nomas | [#9338](https://github.com/vllm-project/vllm-omni/pull/9338) | `257856d3afce694803f83fd60674f292b7a34583` | Modular loading, adapter isolation, parity, continuation, SP/offload. |
| Initial LingBot-World 2.0 draft | [#5022](https://github.com/vllm-project/vllm-omni/pull/5022) | `be7770f011b05ccd400335870c8ca7f9e8bd35ef` | Checkpoint, camera, condition, CPU versus device qualification. |
| Landed LingBot-World 2.0 integration | [#5491](https://github.com/vllm-project/vllm-omni/pull/5491) | `2ea66d1e4b8cc78845ee5f9aefe775a0da14d8d4` | Typed sessions, runner-owned KV, commit/failure, independent oracle. |
| LingBot stepwise | [#6844](https://github.com/vllm-project/vllm-omni/pull/6844) | `fbd2e1099ec52a1dacbdab02960988c6f9c8387c` | One request/many chunks, shared math, decoder frame-count failure. |
| LingBot long-rollout state | [#6838](https://github.com/vllm-project/vllm-omni/pull/6838) | `981dec06f5fb825bb884fdbaf585a1fe52a4924b` | Causal condition history, temporal RoPE, independent capacity limits. |
| ABot-World | [#6392](https://github.com/vllm-project/vllm-omni/pull/6392) | `b8438927806e9e4d24e93e58064d15382594f6c4` | Native discovery, shared runtime, VAE state, canonical-quality limits. |
| TaoMate-H3 streaming | [#8268](https://github.com/vllm-project/vllm-omni/pull/8268) | `609479c6d589350b49a6209cae73b6323bc0c554` | Segmented KV, LoRA reuse, teacher/student, hold/abort. |
| TaoMate-H3 full request and audio | [#8676](https://github.com/vllm-project/vllm-omni/pull/8676) | `79e3896a81a2dfbe1aeb415cdef87d1f35f9ca92` | Complete A/V, codec buffering, content and timestamp contracts. |
| TaoMate-H3 performance | [#8919](https://github.com/vllm-project/vllm-omni/pull/8919) | `9c8bd6e2648cb2e544ea57bd454adbc001d3cb53` | Clean timing, replay proof, async cleanup, revision-scoped evidence. |
| Vidu S3 baseline and realtime | [#11808](https://github.com/vllm-project/vllm-omni/pull/11808), [#11813](https://github.com/vllm-project/vllm-omni/pull/11813) | `52b317d9e92fb5aa4ff092d5188d88f36ace5c16` (merge of #11813) | Causal Avatar/Editing pipelines, AR-Diffusion streaming, shared entry-point guards. |
| Vidu S3 Pro backbone | [#12113](https://github.com/vllm-project/vllm-omni/pull/12113) | `244b5fb75ecf2c75db1dc6ae05de8c4b7589a89c` (merge of #12113) | INT8 weight expansion and expert residency. |
| Vidu S3 multi-hardware drift | [#11831](https://github.com/vllm-project/vllm-omni/pull/11831), [#11950](https://github.com/vllm-project/vllm-omni/pull/11950), [#11976](https://github.com/vllm-project/vllm-omni/pull/11976), [#11862](https://github.com/vllm-project/vllm-omni/pull/11862), [#12172](https://github.com/vllm-project/vllm-omni/pull/12172), [#12362](https://github.com/vllm-project/vllm-omni/pull/12362) | `defbb89510780fa2c3ea0641b8271730d44ac136` (merge of #12362) | Cross-layer hardware switch, submodule dispatch drift, config/platform discipline. |

The SHAs identify point-in-time snapshots. PRs #9338, #8676, and #8919 received
further commits after inspection. The Vidu S3 rows identify commits on `main`
that include the listed changes. Check current source before reusing a pattern.

## Hy-Nomas: component ownership and execution modes

PR #9338 uses the BF16 distilled `tencent/Hy-Nomas-Diffusers` checkpoint,
component JSON, shards, and existing modular discovery. Its pinned Hy-Nomas
package still supplies model computation, text handling, and Euler scheduling.
This is an external-adapter case; native ports follow the sibling diffusion
skill's oracle-only reference contract.

The integration moved checkpoint configuration and loading into the model
package, with public request fields in model extras. A permissive training
loader could miss camera weights, and some constructed submodules did not
consume factory device/dtype arguments. The final
[component construction and mapper](https://github.com/vllm-project/vllm-omni/blob/257856d3afce694803f83fd60674f292b7a34583/vllm_omni/diffusion/models/hy_nomas/hy_nomas_transformer.py)
checks duplicate, unexpected, and missing weights and normalizes placement.

Reference SDPA/distributed globals require worker isolation; SP reuses the
worker group. Ordinary generation, typed continuation, and realtime stepwise
output use distinct execution profiles. The three-turn run emitted 12/49/86
stable frames, totaling 147 after close: decoder lookahead spans turns.

The final performance baseline shifted by 16.91% relative to the opening run,
so the reported SP speedup remained preliminary. Match cache-clear and timing
lifetimes, recheck baselines, and report GPU allocated/reserved per rank,
separately from host PSS. See [#9338](https://github.com/vllm-project/vllm-omni/pull/9338).

## LingBot-World: independent quality and temporal boundaries

PR #5022 is an early checkpoint/camera/condition draft; #5491 is the landed
integration. Typed metadata is validated before committing chunk/event state.
The shared runner owns physical KV and session failure cleanup.

In #5491, direct/paged internal equality did not establish parity with the
unmodified official full-video run. Matching noise draw order reduced later
AR divergence in a diagnostic control, while a residual remained. Keep the
unmodified oracle and modified-noise diagnosis separate; see
[#5491's reference comparisons](https://github.com/vllm-project/vllm-omni/pull/5491).

PR #6844 shares DMD math between tick and stepwise paths, with clean-KV commit
at post-decode. Its historical stateless chunk decode returned 63 frames for
latents that decode to 81 frames in one shot. This demonstrates the need for
session-owned VAE history, rather than a current-version bug claim. See
[#6844](https://github.com/vllm-project/vllm-omni/pull/6844).

PR #6838 advances causal condition-encoder history and extends only the
current block's temporal RoPE values. Its long RoPE-crossing experiment also
raised the shared KV cap in an unmerged diagnostic patch. Qualify each bound
separately; that experiment does not prove unlimited default rollouts. See
[#6838](https://github.com/vllm-project/vllm-omni/pull/6838).

## ABot-World: native loading and qualification limits

PR #6392 reuses typed ticks, consumer, session, runner, and paged KV while
keeping native `ti2v` discovery, UMT5/Wan conversion, action conditioning, and
decoder selection model-local. A native checkpoint needs no synthetic index.

Review requested per-session VAE convolution-cache memory accounting and
multiple-live-session residency checks, plus continuous cadence and internal
offline/session comparisons beyond the original three-tick smoke. Sources:
[VAE admission](https://github.com/vllm-project/vllm-omni/pull/6392#discussion_r3949980655),
[long-session cadence](https://github.com/vllm-project/vllm-omni/pull/6392#discussion_r3889532589),
[internal parity](https://github.com/vllm-project/vllm-omni/pull/6392#discussion_r3889679297).
Choose a new model's test length from its own state boundaries.

Full Wan and approximate TAEW2.2 decoding have separate quality contracts.
At the inspected head, non-eager execution warns but continues through a path
associated with quality failures; inspect the
[configuration and generation code](https://github.com/vllm-project/vllm-omni/blob/b8438927806e9e4d24e93e58064d15382594f6c4/vllm_omni/diffusion/models/abot_world/pipeline_abot_world.py).
A future integration should enforce known correctness constraints.

The PR explicitly retains historical 35-tick serving-consistency evidence
separately from current smoke. Its official reference run was blocked by a
missing FlashAttention API, leaving no paired canonical PSNR/SSIM. Internal
finite RGB and serving consistency do not qualify official weight/DMD/action
equivalence. See [#6392's qualification limit](https://github.com/vllm-project/vllm-omni/pull/6392).

## TaoMate-H3: shared facilities and complete A/V

PR #8268 delegates clean-KV storage and scheduling to AR-Diffusion. Native
low-rank factors are validated and normalized for the shared LoRA manager;
teacher/student policy, packed layout, history, and decoding remain in the
[model pipeline](https://github.com/vllm-project/vllm-omni/blob/609479c6d589350b49a6209cae73b6323bc0c554/vllm_omni/diffusion/models/taomate_h3/pipeline.py).
Verify alpha/r, projection order, separate banks, captured addresses, and
exception-safe switching rather than copying another model's QKV remap.

Hold uses scheduler waiting and cancellation retires held sessions. Validation
covers prompt lengths, audio resets, replay, switching, and recovery. This
PR's MP4 transport is video-only despite model audio generation; see
[#8268](https://github.com/vllm-project/vllm-omni/pull/8268).

PR #8676 adds ordinary full requests and audio delivery. Real-codec regressions
exposed short-fragment buffering, AAC priming/leading content, empty-binary
metadata correspondence, rate changes, and multi-video ambiguity. Its current
CPU/codec evidence is separate from earlier GPU evidence; see
[#8676](https://github.com/vllm-project/vllm-omni/pull/8676).

PR #8919 keeps clean-KV commit eager, proves actual teacher/VAE graph replay,
propagates noise-prefetch Future exceptions, and closes its executor per
session. Instrumented dispatch is separate from clean interleaved AB/BA
timing through complete MP4 reception. Its performance results are tied to an
earlier measured parent/candidate, not the inspected review-fix head; see
[#8919](https://github.com/vllm-project/vllm-omni/pull/8919).

## Vidu S3: multi-hardware boundaries and configuration discipline

The Vidu S3 ports across CUDA, ROCm, MUSA, Ascend 910B4, and Ascend 950DT
illustrate why each optimization needs a check at the point of use.

- **Cross-layer hardware switches and chip-specific flags.** PR #11831 tied
  Avatar DAC placement, Ascend operator dispatch, process-global TorchNPU
  settings (`fast_runtime_settings`), and offline MP4 buffering behind a single
  `ascend_avatar_fast` boolean, and #12362 layered a chip-specific
  `enable_a5_dac` flag on top. Keeping placement (`dac_device`), operator
  dispatch, runtime settings, and host MP4 encoding independent prevents one
  change from silently altering unrelated layers.
- **Submodule and platform predicate drift.** PR #11831 routed
  `DenseAttention` and `RefinerAttention` through `vidu_attention` on NPU while
  leaving `MoEAttention` on PyTorch SDPA (preserved by #11976); #11950 gated
  offline residency probing on `is_gpu_device`, excluding NPU even though
  realtime probing already used `current_omni_platform.get_device_memory`;
  and mixed `device.type == "cuda"`, `is_cuda`, and `current_omni_platform.is_cuda()`
  checks blurred NVIDIA CUDA and ROCm boundaries.
- **Numerical differences.** In #11831 the refiner used CPU RNG on NPU and
  device RNG on GPU, while both backbones used CPU RNG. The accelerated
  910B4 Avatar path used W8A16 for eligible `Int8Linear` calls. Check activation
  precision alongside the weight format and compare truncation versus rounding
  when offline and streaming paths convert frames to uint8.
- **Weight layout and dispatch.** In #11831,
  [`W4A8Linear`](https://github.com/vllm-project/vllm-omni/blob/8e9ac1370959aebd2a6511cec4e91f7387affcba/vllm_omni/diffusion/models/vidu_s3/layers.py#L252-L274)
  selected the native G16 kernel for `int32` weights and otherwise used packed
  `uint8` weights. PR #12113 added
  [`use_int8_weight()` and the `int8` branch](https://github.com/vllm-project/vllm-omni/blob/244b5fb75ecf2c75db1dc6ae05de8c4b7589a89c/vllm_omni/diffusion/models/vidu_s3/layers.py#L326-L347).
  Check the selected kernel after weight conversion.
- **Residency at load time.** Vidu S3 validated `stage_residency` only in
  stepwise mode. Realtime resolved `"auto"` before `load_backbone`, while
  offline passed it through. With `expert_int8_weights=True` on CUDA, Pro
  W4A8 experts expanded to INT8 only for `"resident"`. Offline `"auto"` kept
  them packed. Check the effective policy and expert dtype in both modes.
- **VAE acceleration.** In #12172, `enable_vae_fast_path=False` skipped
  `apply_vae_fast_paths` when loading the Wan codec. The pipeline warned only
  when `vae_fast_path` or `vae_encode_fast_path` requested `"channels_last"`.
  Verify which encode and decode hooks were installed before timing the codec.
- **Configuration and entry points.** On unsupported hardware,
  `sm90_int8_kernel` silently fell back while `fp8_linear` failed fast. The
  shared video HTTP helper rejected `"ViduS3Pipeline"` by class name instead
  of checking a capability attribute.
