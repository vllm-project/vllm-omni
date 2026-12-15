# MiniMax-H3 BF16 FC1 and SwiGLU on Ascend TP2

This standalone benchmark tests whether starting the gate activation early
reduces the time spent between a token-sharded input and the input to FC2.
It includes one collective per variant. It does not change the vLLM-Omni
model, load a checkpoint, or measure an image request.

Each rank starts with half the input rows and a different weight shard.
Do not feed replicated TP activations into this all-gather.

- **Reference** — AllGatherMatmul (AGMM) computes all 7,168 gate/up pairs
  on each rank. The NPU SwiGLU operator consumes the complete projection.
- **Pipeline** — AGMM computes the first 2,048 pairs and returns the gathered
  input. A second launch processes the remaining 5,120 pairs. Cube computes
  128 × 256 tiles while two Vector subcores per Cube process ready gate/up
  pairs, including the prefix. Three BF16 buffers per Cube take 3.75 MiB in
  total per device. An output column has the same index in both variants.

The tail projection accumulates over all 5,376 features in FP32 and rounds to
BF16 before the FP32 gate. The output is BF16. The gate may round differently
from the reference.

## Run

Use one idle Ascend 910C exposing two local `Ascend910_9362` devices, a CANN
development environment with `bisheng`, PyTorch, torch-npu and HCCL.
The prototype targets dav-2201 and uses the CANN runtime control-address
interface and torch-npu's HCCL communicator accessor. Other versions of
those interfaces are untested. The benchmark depends on the headers from
[CATLASS](https://gitcode.com/cann/catlass), revision
`41bf90da655bba3c66d0acd7e00abe33960ecfd6`. The main loop uses
`BlockMmad` and the block swizzle, following the
[MatmulSiLU example](https://gitcode.com/cann/catlass/blob/master/examples/28_matmul_silu/README.md).
Obtain those headers separately under the CATLASS license. No CATLASS
headers or compiled libraries are included.

From the repository root, with the CANN environment active and
`CATLASS_INCLUDE` set to the absolute directory containing `catlass/catlass.hpp`:

```bash
d=benchmarks/kernels/minimax_h3_ascend
bash "$d/build.sh"
OMP_NUM_THREADS=2 HCCL_BUFFSIZE=200 python -m torch.distributed.run \
  --standalone --nproc-per-node=2 "$d/bench.py" --output timing.json
```

Choose a new output path on each run. The defaults use seed 8395 plus rank
for CPU-generated BF16 weights and inputs. Specify gathered row counts via
`--rows 16528 16512`. Counts must be positive multiples of 16 below 65,536.
The CLI accepts an even number of rounds so that both orders occur equally
often. Run only on hardware with enough free memory for both variants.

## Interpret the output

For each shape, the benchmark runs both variants twice before timing.
It compares the prefix and tail separately and rejects non-finite or
relative L2 errors of 0.001 or greater on either rank. This is a check on
the synthetic FC1 output, not an image quality threshold. Guard regions
around the scratch buffer are checked before and after timing.

Each round times five calls per variant by default. Both ranks synchronize
before the clock starts, then wait for the final NPU operation before the
clock stops. The variant order alternates for ten paired rounds. The JSON
reports both per-rank traces and the median of the slower rank in each round,
in milliseconds per call. Compare `ref_ms` and `opt_ms` at the same row
count. Setup, weight packing, FC2 and image generation are outside the timer.
The output includes the source digests, seed and framework versions.

CPU checks for channel ordering, input guards, error calculation and timing
aggregation require PyTorch and pytest.

```bash
python -m pytest --noconftest -o addopts= -q tests/benchmarks/test_minimax_h3_ascend_fc1.py
```
