import collections
import json
from pathlib import Path
import sys

root=Path(sys.argv[1])
events=collections.Counter()
dense=collections.Counter()
heads=collections.Counter()
for file in (root/"trace").glob("*.jsonl"):
    for line in file.open(encoding="utf-8"):
        row=json.loads(line)
        key=row["event"]
        events[key]+=1
        if key=="ulysses10_rx":
            assert row["code"]=="torch.int8" and row["scale_dtype"]=="torch.float32"
            assert row["shape"]==[1,105527,7,128] and row["scales"]==[[1,7,825],[1,7,825],[7]]
            heads[row["rank_in_group"]]+=1
        if key=="dense10":
            assert row["kernel"]=="LaserPvFuse" and row["blocks"]==826 and row["total"]==105536
            dense[row["rank"]]+=1
counts=dict(events=events,dense=dense,received=heads)
print(json.dumps(counts,sort_keys=True))
(root/"summary.json").write_text(json.dumps(counts,indent=2))
assert len(heads)==len(dense)==8 and len(set(heads.values())|set(dense.values()))==1
assert events["fallback"]==0 and events["dense"]==0 and events["dense10"]>0
assert events["ulysses10_rx"]==events["dense10"]
assert events["sparse"]>0
