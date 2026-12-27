# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project
import collections
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
events = collections.Counter()
dense = collections.Counter()
heads = collections.Counter()
kernels = {"both": "LaserPvFuse", "pv8": "LaserPvOnly", "qk8_all": "LaserTuned"}
received_modes = collections.Counter()
executed_modes = collections.Counter()
for file in (root / "trace").glob("*.jsonl"):
    for line in file.open(encoding="utf-8"):
        row = json.loads(line)
        key = row["event"]
        events[key] += 1
        if key == "ulysses10_rx":
            mode = row.get("mode", "both")
            assert mode in kernels and row["scale_dtype"] == "torch.float32"
            qk8, pv8 = mode != "pv8", mode != "qk8_all"
            expected = ["torch.int8" if flag else "torch.bfloat16" for flag in (qk8, qk8, pv8)]
            assert row.get("dtypes", [row["code"]] * 3) == expected
            assert row["shape"] == [1, 105527, 7, 128]
            assert row["scales"] == [[1, 7, 825] if qk8 else None] * 2 + [[7] if pv8 else None]
            received_modes[kernels[mode]] += 1
            heads[row["rank_in_group"]] += 1
        if key == "dense10":
            assert row["kernel"] in kernels.values() and row["blocks"] == 826 and row["total"] == 105536
            executed_modes[row["kernel"]] += 1
            dense[row["rank"]] += 1
counts = dict(events=events, dense=dense, received=heads)
print(json.dumps(counts, sort_keys=True))
(root / "summary.json").write_text(json.dumps(counts, indent=2))
assert len(heads) == len(dense) == 8 and len(set(heads.values()) | set(dense.values())) == 1
assert events["fallback"] == 0 and events["dense"] == 0 and events["dense10"] > 0
assert events["ulysses10_rx"] == events["dense10"]
assert events["sparse"] > 0
assert received_modes == executed_modes
