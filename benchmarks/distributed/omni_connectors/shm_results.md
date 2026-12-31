# CPU shared-memory connector results

**Rust had lower median times than Python for locked SHM and higher
medians for atomic SHM on the same PR3 revision.** Lower is better.
For each workload and step, the change is `100 × (Rust median / Python median − 1)`.

| PR3 Rust vs PR3 Python | Stream steps 1–4 | Full | KV |
| --- | ---: | ---: | ---: |
| Locked | −2.7% to −1.9% | −27.7% | −7.3% |
| Atomic | +10.4% to +10.9% | +8.8% | +8.3% |

PR3 Rust's p99 was lower than PR3 Python's in all six locked cases.
With atomic SHM, PR3 Rust's p99 exceeded PR3 Python's for stream steps
1–3 and KV and was lower for step 4 and full payloads. Only two samples
rank above p99. These 200 repeats share a process and do not establish
an overall speedup.

## Total time per transfer

Each cell shows **median / p99 / min / max** in µs. For each repeat,
add send and receive times before computing statistics. The median
averages sorted values 100 and 101. The p99 is sorted value 198.

| Layout | Workload | Step | Main Python (separate process, reference only) | PR3 Python | PR3 Rust |
| --- | --- | ---: | ---: | ---: | ---: |
| locked | stream | 1 | 263.285 / 323.676 / 213.013 / 453.836 | 276.75 / 446.673 / 211.91 / 1544.145 | 269.5415 / 402.963 / 209.957 / 450.089 |
| locked | stream | 2 | 273.3235 / 345.576 / 212.701 / 386.101 | 288.512 / 557.808 / 219.334 / 1812.499 | 280.7425 / 431.495 / 219.144 / 523.645 |
| locked | stream | 3 | 272.582 / 358.31 / 218.934 / 1454.769 | 288.9825 / 447.334 / 222.54 / 1070.261 | 282.37 / 408.523 / 221.258 / 1591.021 |
| locked | stream | 4 | 275.347 / 355.575 / 264.097 / 446.883 | 289.1375 / 506.392 / 225.195 / 579.517 | 283.6225 / 499.55 / 219.524 / 1647.364 |
| locked | full | 1 | 993.415 / 1118.63 / 955.379 / 1195.954 | 1040.046 / 1601.41 / 980.576 / 1764.842 | 751.5945 / 1332.554 / 693.578 / 1799.074 |
| locked | kv | 1 | 705.9555 / 787.812 / 685.062 / 879.38 | 729.284 / 1417.751 / 665.325 / 2608.856 | 676.1955 / 1242.488 / 588.184 / 2205.452 |
| atomic | stream | 1 | 127.355 / 239.792 / 119.671 / 562.095 | 130.255 / 202.153 / 120.272 / 1344.898 | 144.5115 / 231.115 / 134.077 / 260.279 |
| atomic | stream | 2 | 136.211 / 239.882 / 127.855 / 261.281 | 137.7835 / 198.366 / 127.695 / 298.009 | 152.4205 / 210.408 / 142.162 / 259.168 |
| atomic | stream | 3 | 137.914 / 239.692 / 130.44 / 1321.945 | 139.8525 / 232.528 / 130.961 / 298.479 | 154.364 / 237.888 / 145.057 / 254.098 |
| atomic | stream | 4 | 139.3465 / 250.131 / 131.152 / 459.066 | 140.098 / 268.073 / 131.722 / 1411.269 | 155.1405 / 219.023 / 146.059 / 281.638 |
| atomic | full | 1 | 565.171 / 1117.128 / 542.88 / 2346.953 | 580.885 / 2004.403 / 550.013 / 2876.028 | 631.8335 / 1304.422 / 592.832 / 1573.629 |
| atomic | kv | 1 | 492.6275 / 996.256 / 471.548 / 2257.198 | 499.6005 / 850.146 / 472.381 / 938.369 | 541.1015 / 992.378 / 509.638 / 1764.581 |

Within PR3, atomic Python medians were below the corresponding locked Rust
medians in all six cases. The layouts ran in fixed blocks. Main Python ran
after PR3 in a separate process. PR3 Python medians exceeded main's by
0.5–6.0% across all 12 rows. PR3 Rust's locked stream medians were also
2.4–3.6% above main's. These observations cannot isolate layout or
revision effects.

## Samples and drift

[`shm_samples.csv`](shm_samples.csv) contains 14,400 integer nanosecond
values from 7,200 transfers, checked against the original records. Rows
are ordered by arm (`main_python`, `pr3_python`, `pr3_rust`), layout,
workload and step in table order, then `send_ns` and `receive_ns`.
Within each group, `wire_bytes` is constant. Add the two rows column by
column from `r1` to `r200`, then divide the resulting statistics by 1,000
for µs. Warmups are excluded.

The preset check compared median send time in repeats 101–200 with
repeats 1–100. Changes ranged from −3.16% to +5.42% across the 36 groups.
None reached the 20% threshold in either direction.

A post hoc check found higher locked KV send times spanning the split.
Median send time in repeats 91–120 versus the other 170 was 672.724 vs
507.415 µs for PR3 Python and 620.8635 vs 451.086 µs for PR3 Rust.
The half-run check can miss such local variation. All samples are included.

## What was timed

The [driver](shm_roundtrip.py) measured a send immediately followed by
a destructive receive in the same process. Every send includes bounded
cleanup (`reap_consumed(max_keys=4)`). Fixture setup, key generation,
reference checks and the final cleanup sweep were outside the intervals.

- **Stream** used four successive 16 × 2048 bfloat16 decode spans.
  Receive included autoregressive accumulation from 16 to 64 rows.
- **Full** used one 256 × 2048 bfloat16 prefill tensor.
- **KV** measured the synchronous TP1 manager, including extraction,
  packing and decoding. Each of four bfloat16 layers had key and value
  caches with eight 16-token pages, four heads and width 64. Send selected
  pages `[5, 0, 3, 5, 1]` and trimmed to 70 tokens. Receive timeout was zero.

Ordinary payloads used MessagePack. The Rust option combines SHM I/O with
tensor handling and stream accumulation or compact KV packing and unpacking.
The results do not separate those costs. The reader never waited. This
benchmark excludes FIFO wakeup latency, cross-process contention, device
transfer and model execution, including end-to-end inter-chunk latency.
Release checks cover successful reads only.

## Reproduction

The only formal run took place on 2026-12-31 UTC. Both clean checkouts
used the same driver. Main has advanced since the reference commit dated
2026-12-30 (UTC−08). The benchmark files leave PR3's runtime and build
inputs unchanged.

| Input | Revision or SHA-256 |
| --- | --- |
| PR3 runtime and release build | `548c541275361f0c5562be9f1d740d31b0306933` |
| Main Python reference | `9fe4bc3d10a7c6fdb4ba5c3ebb24e654d837e399` |
| `shm_roundtrip.py` | `17e2b7f8b9d73e272432d31eeb18f8f6926ba2cecf185012924b45997f76b9b4` |
| `_omni_connector.so` (ABI 3) | `49154dc73abe825b6e81d3dafffaff4e3aef86be37b2324023d5fe2ae87374a8` |
| `shm_samples.csv` | `2b47abf5f71974fa955a58b3d5e4d23f0f8a5b281c984eb3c93cc6f6c70b7d72` |

- Linux 7.0.0-44-generic, x86-64, AMD Ryzen 7 255. Both processes ran
  on CPU 7. SMT sibling CPU 15 was shared, so the core was not isolated.
- CPython 3.12.3, PyTorch 2.14.0+cpu, vLLM 0.36.0+cpu, NumPy 2.4.6 and
  msgspec 0.23.0. Torch used one intra-op and one inter-op thread. Python
  GC and SHM wakeups were enabled. INFO logging was disabled.
- rustc and Cargo 1.101.0, locked offline release build with the `connectors`
  feature. The digest identifies the measured binary. Rebuilds can differ.

For each layout and workload, an untimed probe checked one put and one get
per transfer, payload equality and the expected native call counts per
backend. Timed endpoints had no counting wrappers. After 20 warmups per
backend, PR3 ran Python first on odd repeats and Rust first on even repeats.
The second process ran only main Python, without the extension.

If your Python environment already has the dependencies, follow the
[standard instructions](shm_roundtrip.md). To match the measured setup,
build the extension at the PR3 revision above and use the guide's shell
setup through `cd "$work"` with a fresh directory. Set `EXTRA_DEPS` and
`VLLM_DEPS` to the absolute paths of the two additional dependency
directories shared by both processes. **Replace** the guide's two driver
commands with the following pair. Each output directory must be new.

```bash
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_OFFLINE=1
deps="${EXTRA_DEPS:?}:${VLLM_DEPS:?}"
PYTHONPATH="$runtime:$extension:$deps" taskset -c 7 "$python" -P -B "$driver" \
  --cpu 7 --backend python rust --layout locked atomic \
  --workload stream full kv --warmup 20 --repeats 200 --out "$work/candidate"
PYTHONPATH="$upstream:$deps" taskset -c 7 "$python" -P -B "$driver" \
  --cpu 7 --backend python --layout locked atomic \
  --workload stream full kv --warmup 20 --repeats 200 --out "$work/upstream"
```
