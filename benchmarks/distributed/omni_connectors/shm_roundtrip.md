# Same-process CPU connector round trip

Run on Linux with a writable `/dev/shm`. Atomic publication needs
`O_TMPFILE` and `/proc/self/fd`. Use the normal vLLM-Omni Python environment.
Build the [release extension](../../../rust/README.md#shared-memory-connector)
from the clean candidate checkout. Before running, record the exact candidate
and upstream commits, build command, release profile, toolchain, extension
SHA-256 and driver SHA-256. Stop if any prerequisite fails.

From the checkout containing this driver, set the two absolute checkout
paths and an available CPU number. The commands replace `PYTHONPATH`
without inheriting any entries. The reference gets only upstream Python.

```bash
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export CUDA_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" VLLM_OMNI_SHM_WAKEUP=1
runtime=/absolute/path/to/candidate
upstream=/absolute/path/to/upstream
extension=$runtime/rust/target/connector/release
driver=$PWD/benchmarks/distributed/omni_connectors/shm_roundtrip.py
python=$(command -v python3)
cpu=7
work=$(mktemp -d)
cd "$work" || exit 1
PYTHONPATH="$runtime:$extension" taskset -c "$cpu" "$python" "$driver" \
  --cpu "$cpu" --backend python rust --layout locked atomic \
  --workload stream full kv --warmup 20 --repeats 200 --out "$work/candidate"
PYTHONPATH="$upstream" taskset -c "$cpu" "$python" "$driver" \
  --cpu "$cpu" --backend python --layout locked atomic \
  --workload stream full kv --warmup 20 --repeats 200 --out "$work/upstream"
```

The driver reads Git HEAD from the imported runtime's checkout and rejects
changes under `vllm_omni/` or `rust/`. It requires one CPU, one Torch thread
of each kind, enabled SHM wakeups and enabled Python GC. INFO logging is off.
Check both `run.json` files against the recorded revisions and hashes before
using results. Report the first valid run and disclose any rerun and its
reason. Compare backends only within the same candidate and layout. The
upstream reference runs separately and layouts run in fixed blocks.

## Workloads

- `stream` sends four consecutive 16 × 2048 bfloat16 decode spans. Receive
  includes the AR accumulator, growing from 16 to 64 rows.
- `full` sends one 256 × 2048 bfloat16 prefill tensor.
- `kv` uses a synchronous TP1 manager and four bfloat16 layers. Each
  key and value cache has eight pages of 16 tokens, four heads and width
  64. Send includes selecting pages `[5, 0, 3, 5, 1]` and trimming to 70
  tokens. Receive ends with the decoded cache tensors. The receive timeout
  is zero.

The first two workloads use the worker connector factory. The stream calls
the production merge method with the receiver and a per-request map. The
benchmark starts no worker threads or model. Rust timings combine physical
SHM I/O with the selected tensor, merge or compact KV code.

## Measurements

Each layout and workload gets a separate untimed probe per backend. It
checks production calls, including one put and one get per transfer and
the expected native operations. The measured endpoints have no counting
wrappers. Torch uses one intra-op and one inter-op thread. After warmup,
repeat one uses the listed backend order. Each subsequent repeat reverses
the previous order. Choose an even repeat count to balance both positions.

`raw.tsv` records one row per transfer. Three consecutive
`perf_counter_ns` readings bracket send and receive, including the
destructive read. Every timed `put` also calls `reap_consumed(max_keys=4)`.
The final explicit sweep is outside the timer. Fixture preparation, fresh key generation,
identity, shape, byte comparisons and cleanup checks are outside those
intervals. `wire_bytes` is the serialized size returned by the connector.
`summary.tsv` groups by layout, workload, backend and step. Each metric
reports its sample count, median, minimum and maximum in nanoseconds. At 100 or
more samples it also reports nearest-rank p99, the value at one-based
position `ceil(0.99 × n)` in ascending order. Steps from a stream stay separate.

`run.json` records runtime and driver identity, extension digest, CPU model,
affinity, thread counts and probe counters. Keep all three files together.
Expect 4,800 candidate rows and 2,400 upstream rows. Compare first-half and
second-half send medians within each group and investigate drift before
reporting. The p99 at 200 samples has only two higher positions.

These descriptive measurements cover per-chunk connector time, full payloads
and the KV handoff component in one process. No reader waits. They exclude
FIFO wakeup latency, model inter-chunk latency, cross-process contention,
device transfer and bandwidth. Release checks cover successful reads only.
