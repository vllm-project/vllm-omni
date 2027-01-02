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

## Ascend dense transport

For the legacy MiniMax-H3 attention executor on Ascend, the
[three INT8 settings](../../user_guide/diffusion/attention_backends.md#minimax-h3-int8-dense-attention-on-ascend)
control the QKV projection and the dense QK and PV products. Resolve the actual
dense or sparse plan before choosing the Ulysses payload. The INT8 route
requires sequence-sharded input rows with all heads present. The strategy
executor, input exchange with local heads, reference reuse and partitioned
QKV use their existing communication contracts. All participating ranks
must agree on the payload before the first quantized exchange.

On the 50-layer legacy path, the first eligible projection of each transformer
call supplies packed metadata for a group vote. It includes layer routes,
step, lengths, quantized operands and wire layout. With a single Cache-DiT
Pattern 3 wrapper, the first vote covers the configured front and tail
blocks and explicitly marks the middle blocks as deferred. Cache-DiT alone
decides whether to reuse cached states after the front blocks. A hit needs
no middle plan. On a miss, the first executed middle block triggers a
second vote before exchanging its payload. Without a recognized cache
context, the first vote covers all layers. Dynamic routes still vote
individually. Plans expire at the end of each transformer call. Confirmed
sparse layers reuse the regular fused split, normalization and rotary
embedding path.

When both products use INT8 and the encoder supports `encode_rows`, the
sender writes contiguous destination slices ordered by token, Q/K/V role,
local head and channel. The receiver combines source and token axes as a
view. The Laser packer reads the strided role views directly. Other
encoders keep the original role-first layout. Neither layout changes the
scale granularity, the floating-point softmax or the BF16 inverse exchange.

The step vote uses the same 11 integers as a layer vote so mismatched
plans reach the same collective. A tag distinguishes the two messages.
Four 26-bit words encode two bits per layer, including deferred layers.
The planner reads metadata without loading offloaded weights. It discards
projection views after each vote. A changed agreed route raises an error
before transport.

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
