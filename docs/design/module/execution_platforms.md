---
title: Execution Platforms
kind: module
status: draft
owners:
  - "@gcanlin"
  - "@tjtanaa"
  - "@xuechendi"
primary_code_paths:
  - vllm_omni/platforms/**
  - vllm_omni/attention/**
primary_code_path_owners:
  # Additional owners scoped to attention kernels (quantized/custom attention)
  - paths:
      - vllm_omni/attention/**
    owners:
      - "@david6666666"
      - "@lishunyang12"
  # Additional owner for the Ascend NPU platform tree
  - paths:
      - vllm_omni/platforms/npu/**
    owners:
      - "@FayeSpica"
  # Additional owner for the ROCm platform tree
  - paths:
      - vllm_omni/platforms/rocm/**
    owners:
      - "@haic0"
  # Additional owner for the MUSA platform tree
  - paths:
      - vllm_omni/platforms/musa/**
    owners:
      - "@yeahdongcn"
related_code_paths: []
depends_on:
  - ar_runtime.md
  - diffusion/index.md
validation_paths:
  - tests/platforms/**
upstream_refs:
  - vllm.platforms
last_reviewed: 2026-12-14
---

# Execution platforms

Execution platforms isolate hardware-specific capability detection, worker
selection, patches, kernels, and configuration adjustments.

The CPU fallback `UnspecifiedOmniPlatform` provides a no-op `empty_cache()`:
CPU execution has no accelerator allocator cache, so shared cleanup paths can
release resources without replacing the original failure with a platform error.

External platforms use `Operator.register_oot(Implementation)` before model
construction and implement `forward_oot`. Overrides preserve the operator's
constructor, parameters, and outputs; `forward_native` is the default fallback.
Diffusion attention implementations dispatch external platforms to
`forward_oot` the same way. Only `SDPAImpl` provides it so far; resolution
rejects an explicitly selected backend whose implementation does not.

## Candidate invariants

### PLATFORM-INV-001: Capabilities are explicit

**Rule:** Hardware-dependent behavior MUST be guarded by platform selection or
capability detection and MUST fail clearly when unsupported.

### PLATFORM-INV-002: Portable code remains portable

**Rule:** Platform-neutral modules MUST NOT import a vendor implementation
directly when a common selection interface exists.

### PLATFORM-INV-003: Overrides are minimal

**Rule:** A platform implementation SHOULD override only behavior that differs
from the common or upstream implementation.

### PLATFORM-INV-004: Validation evidence is explicit

**Rule:** A platform PR MUST state whether its change can be validated without
an accelerator and MUST ship the matching evidence: a CPU-runnable contract
test when it can be, device evidence when it cannot.

## Platform PR validation policy

Most of `vllm_omni/platforms/**` is reviewable without hardware. The decision
gates, shape / dtype / length contracts and dispatch tables in that tree are
ordinary Python, and a reviewer without an accelerator can judge them - if the
PR says which kind of change it is and ships the evidence that kind needs.

This section adds no CI job, changes no gate, and requires no hardware that is
not already required today.

### Class declaration

A platform PR states in its description which class it is, in one line:

| Class | Default predicate | Evidence the PR has to ship |
| --- | --- | --- |
| **A - CPU-pinnable** | the change calls no Ascend kernel, captures no graph, and touches no device memory or collective | a **CPU-runnable** test that pins the *behavioural contract*, not a numeric snapshot |
| **B - device-bound** | it calls an Ascend kernel, captures a graph, or touches device memory or collectives | device evidence: card, SKU, command, result - and until that exists the PR does not claim to be verified |

The predicate is a default, not a gate. A file that only mentions `npu_*`
identifiers (`platform.py`, `profiler.py`) is class A in substance, and a PR may
declare the narrower class with a one-line reason. A reviewer who believes the
declaration is wrong says so in the review: the declaration is the author's
claim, and the review is where it is settled.

The tree this applies to is 69 Python files (`vllm_omni/platforms/npu/**` on
`main` = 95e605385). A coarse screen over the same tree on 2026-12-01
(`main` = ef247e1e0) put 48 of 66 files in class A and 18 in class B; that
split is a screen and not a conclusion - a file that imports `torch_npu` lazily
inside a function is still CPU-pinnable - so re-run it before using it as a
work list.

### Rules

1. **Declare the class.** One line in the PR description, with the reason.
2. **Class A evidence is a CPU-runnable contract test.** It pins the contract -
   which branch is taken, which shape is passed, what is rejected - and not a
   snapshot of today's numbers. A test that only reproduces current output
   values does not satisfy this rule.
3. **Class B evidence is device evidence.** Card, SKU, command, result. Without
   it the PR does not claim to be verified, and a green CI is not a substitute.
4. **The deciding predicate is written down.** A dtype gate, a shape, a length
   bound, a dispatch table: either a CPU test pins it, or the PR description
   states the predicate and where it lives. A contract that holds only for one
   class of inputs states that class and what happens outside it.
5. **Two paths that mean the same thing take their value from one source.**
   When the same semantic exists twice - float and quantized, native and
   fallback - both read it from one place, and one CPU test asserts that they
   agree.
6. **One contract, one rule.** A contract has several forms - object, array and
   scalar; directory and glob; two listeners of the same protocol. Fixing one
   form and leaving the others to an older rule is half a fix: either the rule
   covers every form, or the PR says which forms it does not cover. The same
   holds for the implementations of one contract: fixing the implementation
   that was found does not fix the others.
7. **A gate's output and level are part of its contract.** What a pre-commit
   gate points at, which cases a CI step actually ran, and whether that step's
   dependencies installed inside the supported version window are all part of
   the acceptance criteria. So is the level the gate claims: a gate that
   describes itself as nightly does not sit in a per-PR lane. A gate that
   rewrites files has two halves - the state machine that decides and the
   writer that acts - and both belong to the same contract: fixing only the
   writer leaves the promise unprovable.
8. **A new CI check is documented and narrower than its coverage.** It appears
   in `docs/contributing/ci/failures.md`, and its trigger scope is narrower
   than the set of cases it runs - otherwise it is a net cost.

### Shipping a CPU-runnable class A case

The repository's pytest fixtures import `torch` during collection, so a test
that needs no device still cannot be collected on a host without torch. Two
shapes work today:

- **In tree:** mark the file `core_model` and `cpu` and let the CPU suites
  collect it. `tests/platforms/npu/test_diffusion_platform.py` is the model to
  copy: it pins the capability dispatch table (`supports_diffusion_dense_flash_attention`,
  the paged backend choice) on CPU, and skips itself when `vllm_ascend` is not
  installed.
- **Outside the tree:** when the case has to run on a host without torch, load
  the leaf module and its test outside the repository tree (source loading
  plus `--noconftest`). RFC #11459 carries a runnable recipe for that shape.

Either way the case belongs to the lane that owns the file, so it runs where
the code changes.

### Where these rules come from

Every rule above was written from a review finding, not from theory:

| Rule | Origin |
| --- | --- |
| 2 + 4 | #10477 - the dtype gate did not cover the dtype the cast depends on; the author added the gate and two CPU cases |
| 2 + 4 | #9972 - the NPU BF16 branch had no CPU-reachable pin at all |
| 4 | #10551 - an unconditional `.contiguous()` on the BF16 path, while the test pinned values instead of the layout contract |
| 4 + 5 | #10320 - two representations of "this row has no runtime info" behaved differently |
| 5 | #9521 - the quantized packed path enforced a weaker contract than the float path |
| 6 | #50115 (upstream vllm) - the Mooncake frame check was fixed while the two MoriIO listeners kept the old rule |
| 7 | #53638 (upstream vllm) - a gate that describes itself as nightly sat in a per-PR lane |
| 7 | #6980 - the gate's writer was fixed while its detector still could not see the old state |
| 8 | #9615 - the new check was missing from the CI overview and its matrix was broader than the coverage it added |

The line references, the CPU-runnable reproduction of each finding, and the
data points collected since the RFC was filed are in
[RFC #11459](https://github.com/vllm-project/vllm-omni/issues/11459).

## Safe-change guide

Validate common import paths without the target accelerator and run focused
tests in a fresh `uv` environment on every affected device platform.

## MiniCPM-o Ascend shared KV

The MiniCPM-o MRv2 Thinker worker extends Ascend's shared-attention eligibility
before KV budgeting and allocation. Both call the same predicate and reuse
Ascend's existing standardized backing allocator; installed `vllm-ascend`
sources remain unchanged. The extension accepts only DSpark full-attention
and native duplex-window groups with identical, unpadded FP16/BF16 pages.
KV transfer, context parallelism, KVPP and sparse SFA retain their original
paths. Other models, stages and MRv1 also retain Ascend's original predicate.
The scheduler still owns block lifetimes and each group's block table;
sharing the backing does not share live request contents or shorten context.
Without DSpark the new mixed-group path is inactive.
Focused coverage lives in `tests/platforms/npu/test_minicpmo_shared_kv.py`.

MiniCPM-o qualifies common exact-prefill shapes during startup and other
eligible graphs on first use. Qualification returns the reference result
while comparing hidden state and KV or codec, stop and KV state. Successful
checks enable later replay. See the [Ascend deployment recipe](gh-file:recipes/OpenBMB/MiniCPM-o-4_5-Ascend.md).

## MiniMax H3 image NPU adapter

The NPU model-patch hook defaults the image pipeline to single-tile VAE decoder
graphs and the native FP32 encoder. Reduced encoder precision and tile batching
are approximate and require explicit configuration. Multiple decoder streams
remain an alternative to batching. Graph disable/eager overrides retain native
VAE execution, and explicit batching/stream or FP32/batching conflicts are rejected.
Implicit graphs fall back to native VAE execution with a warning when NPUGraph
APIs are unavailable, `TASK_QUEUE_ENABLE=2`, or `ASCEND_LAUNCH_BLOCKING=1`.
Explicit graph enablement rejects these conditions before installing wrappers.
Environment variables must be fixed before NPU runtime initialization.
Other platforms and pipelines retain their existing behavior. Graph buffers
belong to the VAE instance, and weight relocation invalidates its captures.
User configuration and precision limits are documented in the
[Ascend image guide](../../user_guide/diffusion/minimax_h3_image_npu.md).

H3 deterministic execution defaults on and restores the caller's enabled and
warn-only modes when forward returns or raises. NPU internal formats and JIT
compilation are disabled for graph-enabled forwards and restored on exit as well;
setup does not modify them. `npu_disable_internal_format` and
`npu_disable_jit_compile` independently apply the same forward-scoped settings to
graph-off controls. Both options default to false. All three settings apply to the
worker's full forward, including the DiT; runtime controls also work with
determinism disabled. This preserves caller settings after failed initialization
and inline engine teardown. Graph replica outputs are copied on the producer
stream before reuse, then joined to the consumer stream.

AdaLN host staging defaults on only for the NPU H3 image pipeline when its
projection cache is enabled, weights are unquantized and DiT offload/HSDP is
absent. Explicit `minimax_h3_adaln_offload=false` keeps weights resident;
existing CUDA SM120 defaults and other pipeline defaults are unchanged.
