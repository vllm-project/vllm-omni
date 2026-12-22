# Pre-sharded HSDP loading

Use `--use-hsdp --hsdp-shard-size 8 --hsdp-weight-load-strategy pre_sharded`
to read rank-local slices from Hugging Face safetensors checkpoints. Set the
shard size to the available GPU count (or configure replication explicitly).
The default strategy, `full`, loads weights before sharding them. The same
`hsdp_weight_load_strategy` option is available through Python and stage engine
configuration.

Pre-sharded loading requires the default diffusion pipeline loader, supported
checkpoint key mappings, and checkpoint access on every worker. Tensor
parallelism and LoRA are unsupported. `num_weight_load_threads` controls the
safetensors reader's threads per rank.

Models that opt in to block-local loading, including the Cosmos 3 family, load
checkpoint-layout weights through sharded proxies. Models that use the direct
path read rank-local slices into the real model's sharded storage. That path
requires an unquantized checkpoint with matching runtime shapes and dtypes.

## Block-local weight loading

Each DiT root opts in with `_hsdp_pre_sharded_block_load = True` after its
block-local loading has been verified. This path requires dedicated DiT
checkpoint sources and the default HSDP layer layout (`hsdp_shard_layers=-1`).

Each rank reads its checkpoint slices into proxies with the checkpoint's dtypes
and shapes. The loader gathers one proxy group at a time, applies the source's
checkpoint adapter and tensor conversions, loads the real weights, and runs
post-load processing before sharding the real group. The adapter runs before
`convert_checkpoint_tensor`. This order allows online FP8 to quantize the
materialized BF16 block and allows a serialized quantization adapter to consume
its checkpoint scales. The last group for each DiT holds its remaining weights.

Groups follow `_hsdp_shard_conditions`, then the remaining DiT root. Models can
release initialized parameter storage to meta one block at a time during
construction, as Cosmos 3 and Edge do. Nonpersistent buffers and initialized
optional parameters keep their values. Encoders and VAEs follow their existing
loading paths.

Each group uses its own `load_weights()` when defined, otherwise
`AutoWeightsLoader`. Custom loaders receive group-local names and return the
loaded parameter names. Keep transformations such as QKV fusion local to the
appropriate group. The DiT root loader receives the remaining weights after its
blocks have been loaded and sharded.

## Weight tensor transforms

Provide `convert_checkpoint_tensor(name, tensor)` on the pipeline when checkpoint
tensors need conversion to the model's weight format, such as transposing or
reshaping weights.
