# MiniMax H3 attention strategies

MiniMax H3 uses the shared attention strategy configuration to select a fixed
attention layout at each denoising iteration. Operations identify their component,
layer and role: `minimax_h3.token_refiner` or `minimax_h3.dit`. Both the primary
transformer and optional reference transformer expose separate inventories.

## Example recipe

`recipes/attention/minimax-h3-subblock-strategy.json`
keeps the first twenty iterations dense, then uses FA4 SubBlock sparse attention for
all DiT layers. Token refinement remains dense FLASH_ATTN throughout. Sparse
attention uses 64×64 blocks and target sparsity 0.75, including conditioning keys
in selection. This is an illustrative PoC recipe; the schedule and layer selection
are not tuned for optimal speed or quality.

Pass the recipe as `diffusion_attention_config` when constructing `Omni`. With
CPU offloading, use `diffusion_compile_granularity="regional"` and
`diffusion_compile_dynamic=True`. Resident execution also supports full-forward
compilation. For one graph per layout, disable the exact AdaLN cache with
`cache_config={"minimax_h3_adaln_cache": False}`; its default enabled mode
introduces eager cache boundaries. Run a representative warmup before measuring steady-state latency;
new input shapes or metadata can require additional compilation.

## Execution and limits

The chosen layout flows explicitly through token refinement and DiT blocks.
Packed-attention metadata is built for the concrete executor selected by that
layout. The strategy path is traceable; legacy providers keep their existing eager
attention boundary. Denoising progress advances once per Euler iteration and is
cleared when the loop exits, including cancellation and exceptions.

This integration supports single-device and pure strict Ulysses strategies. Packed sparse execution
supports one document per forward. Multi-request sparse packing, VDN-H3 checkpoints and approximate
Cache-DiT acceleration are unsupported. Set `cache_backend="none"` and omit the
quality override or use `quality="lossless"`. Requests selecting Cache-DiT are
rejected before changing its runtime hooks. Existing non-strategy behavior is
preserved.

## Ascend image-only spatial selection

The [image pipeline option](../../user_guide/diffusion/minimax_h3_image_npu.md#experimental-spatial-block-sparse-attention)
is an opt-in approximation for the legacy eager path. A selected strategy or
attention schedule retains ownership of execution. The option does not
register a new shared attention provider or modify FastH3 video routing.

The 128×128 image token grid corresponds to a 4096×4096 generation canvas
after applying `min_generation_area` and before resizing the decoded image.
For a text prefix followed by one such grid, the image pipeline
prepares one request-local permutation and its inverse. Only main DiT blocks
receive the plan. With `npu_h3_image_spatial_last_steps=N`, only the final
N denoising steps receive it. Earlier steps keep the original dispatch and
raster order. A scalar keep fraction without a step limit
applies to all eligible steps. Alternatively, disjoint spatial rules select
zero-based PDD steps and main DiT block indices. The pipeline expands rules
once at initialization. The main block loop only forwards a plan where the
rounded budget selects fewer than all blocks. Unselected calls stay on the
original path. A strategy or backend schedule still takes precedence.
After RoPE, the eligible local FLASH_ATTN path gathers valid
Q/K/V rows in 8×16 tile order. The end of the last tile fills a partial prefix
block. Per-head dot products of 128-row Q/K means rank key blocks at each
selected layer and step. The last mean uses the actual row count. Text blocks have
dense query rows and protected key columns. Image queries keep their diagonal
and select a rounded budget including protected keys. With neighbor protection
enabled, the pipeline builds one 3×3 adjacency mask per request. It does not
wrap at row boundaries or replace the fully protected text prefix. The operator receives
a binary mask and unpadded TND rows. Its output returns to raster order with
zero suffix padding before projection.

The CPU and single-A3 contracts are in
`tests/diffusion/models/minimax_h3/test_minimax_h3_image_spatial_bsa.py`.

## Validation

```bash
python -m pytest -q tests/diffusion/models/minimax_h3/test_minimax_h3_attention_strategy.py \
  tests/diffusion/models/minimax_h3/test_minimax_h3_strategy_schedule.py \
  tests/diffusion/models/minimax_h3/test_minimax_h3_contract.py \
  tests/diffusion/models/minimax_h3/test_minimax_h3_quantization.py \
  tests/diffusion/models/minimax_h3/test_minimax_h3_fasth3.py \
  tests/diffusion/models/minimax_h3/test_fasth3_checkpoint.py
```

Small real-model tests cover CPU eager/Inductor and CUDA resident, component
and layerwise offload. They compare eager and compiled outputs, warm each layout,
inspect sparse graph calls, and replay schedule changes without recompilation.
CUDA tests also warm and replay a second packed geometry. Contract tests cover
recipe dispatch, operation inventories, packed padding and quality-policy
rejection without changing Cache-DiT hooks.

Full-model benchmark results and their scope are recorded in the PR description.
A generated example does not establish general quality parity.

## Strict Ulysses

Set `num_gpus=2` and
`parallel_config={"ulysses_degree": 2, "ulysses_mode": "strict"}`. Use eager
execution or `diffusion_compile_granularity="regional"`; full-forward compiled
Ulysses is rejected. Head counts must divide evenly across Ulysses ranks.
The same path admits no offload, model-level CPU offload, or ordinary layerwise
CPU offload. Distributed layerwise offload, Ring/hybrid parallelism, and
multi-request sparse packing remain unsupported.

H3 retains its existing rank-local embedding/RoPE preparation, DiT sequence
sharding and output gathering. Token refinement remains replicated and skips
sequence-parallel attention. Each selected DiT executor uses the shared strict
Ulysses wrapper; packed suffix padding is removed before sparse selection.
Capability queries at the local attention boundary report the composed Ulysses
path via `resolve_execution_path(..., inputs_are_local=True)`.

```bash
test_file=tests/diffusion/models/minimax_h3/test_minimax_h3_strategy_ulysses.py
python -m pytest -q "$test_file" -m cpu
python -m pytest -q "$test_file" -m 'core_model and L4'
python -m pytest -q "$test_file" -m 'local_model and H100'
```

The test spawns two ranks; do not launch it with `torchrun`. CPU/Gloo coverage
uses SDPA in place of CUDA providers and checks production communication,
dense/mixed/sparse layout switching, padded/unpadded inputs, prepared/on-demand
RoPE, changed conditioning, eager/regional parity and warmed graph reuse.
Ready runs the packed MiniMax-H3 forward on two L4 GPUs with FlashInfer FA2.
It checks eager parity, local RoPE, padding removal, token refiner replication
and sparse head sharding. The shared test in
`tests/diffusion/attention/test_sparse_ulysses.py` checks regional compilation,
graph reuse and offload on two L4 GPUs.

The three local FA4 cases cover resident, model-level and layerwise execution
on two Hopper GPUs with FA4 `4.0.0b33`.

All three FA4 cases passed on two NVIDIA H100 NVL GPUs in 191.57 seconds
(3m11s), using the x86 v0.31.0rc1 image, vLLM `0.31.0`, PyTorch
`2.13.0+cu130` and FA4 `4.0.0b33`.
This validates the small-model two-GPU strategy cases with resident, model-level
and ordinary layerwise CPU offload. Full-checkpoint distributed generation
quality and latency have not been measured.

### Dense QKV on Ascend 950

For the unquantized BF16 video DiT with fixed dense FlashAttention, strict
Ulysses can accept Q/K/V grouped by destination rank. When MindIE-SD exposes
`num_head_partitions`, Eagle writes contiguous `[P, S_local, H/P, D]` tensors
for the three HCCL all-to-all exchanges. The receiver views each result as
`[1, P * S_local, H/P, D]`. Attention and the reverse exchange are unchanged.

The video pipeline selects this layout for its primary DiT at initialization
without a new flag. Its unbatched packed rows have three dimensions by
default. Eagle's grouped output has a leading partition axis, and the
producer passes the partition count in attention metadata. The separate
reference DiT, token refiner, older MindIE-SD versions, packed QKV and
symmetric memory retain their existing input layouts.

With [NPU HCCL overlap](sequence_parallel.md) and `C` chunks, the primary DiT requests `C * P`
partitions when both head counts divide evenly across those groups. Each
chunk views `P` consecutive groups as its send buffer. The reverse exchange
places each group back at its original head offset. The standard exchange
used for verification or fallback combines adjacent groups per destination.
For example, with 56 heads, four ranks and two chunks, Eagle writes eight
groups of seven heads. Chunk 0 sends groups 0–3 and chunk 1 sends groups
4–7. During stream capture the existing overlap gate selects the standard
exchange, which sends groups 0–1 to rank 0, 2–3 to rank 1, and so on.
With eight ranks and two chunks, 56 heads cannot be split into 16 equal
groups, so Eagle keeps its ungrouped output.
