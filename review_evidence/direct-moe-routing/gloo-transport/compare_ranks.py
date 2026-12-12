import json
from pathlib import Path

root=Path(__file__).resolve().parent
rows=[]
for rank in [0,1]:
    base=json.loads((root/f"base-rank{rank}.json").read_text())
    candidate=json.loads((root/f"candidate-rank{rank}.json").read_text())
    assert len(base)==len(candidate)==12
    for a,b in zip(base,candidate):
        keys=("rank","kind","rows","topk","dtype","expert_ids","weight_bytes")
        assert all(a[k]==b[k] for k in keys) and a["exact"] and b["exact"]
        assert b["gathered_router_bytes"]==a["gathered_router_bytes"]*64//(2*b["topk"])
        rows.append(dict(rank=rank,transport=b["kind"],dtype=b["dtype"],topk=b["topk"],input_rows=b["rows"],ids_and_weights_exact=True,
                         base_route_bytes=a["gathered_router_bytes"],candidate_route_bytes=b["gathered_router_bytes"]))
out=dict(ranks=2,cases_per_rank=12,all_24_rank_cases_exact=True,scope="two-process CPU Gloo transport, Hunyuan routing outputs",results=rows)
(root/"summary.json").write_text(json.dumps(out,indent=2)+"\n")
