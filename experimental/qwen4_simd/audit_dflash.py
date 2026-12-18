"""Reconstruct overlap and validate reuse after the guarded worker exits."""
import json
import math
import sys
from pathlib import Path
import numpy as np

def intersection(start, stop, intervals):
    """Union of measured target intervals clipped to one draft command."""
    if not (math.isfinite(start) and math.isfinite(stop) and start < stop):
        raise ValueError("Invalid draft GPU timestamps")
    end=start
    covered=0.
    for x,y in sorted(intervals):
        if not (math.isfinite(x) and math.isfinite(y) and x<=y):
            raise ValueError("Invalid target GPU timestamps")
        covered+=max(0,min(stop,y)-max(end,x))
        end=max(end,y)
    if not covered:
        raise ValueError("Draft ran outside target command intervals")
    return covered

def audit(out,shadow=False,*,predictions=None,write=True):
    report_path = out / "overlap.json"
    if write:
        report_path.unlink(missing_ok=True)
    records=[line.split() for line in (out/"worker.log").read_text().splitlines()]
    def rows(tag):
        selected=[r for r in records if r and r[0]==tag]
        rows_by_pos={int(r[1]):r[2:] for r in selected}
        if len(rows_by_pos)!=len(selected):
            raise ValueError(f"Duplicate {tag} position")
        return rows_by_pos
    gpu,stops,extra,joins,reuse=map(rows,("dfgpu","q4stop","q4extra","dfjoin","dfreuse"))
    ids=json.loads((out/"result.json").read_text())["output_ids"]
    offline=None if predictions is None else np.fromfile(predictions,np.uint32).reshape(127,7)
    if not gpu or gpu.keys()!=joins.keys() or gpu.keys()!={p for p in stops if p<190}:
        raise ValueError("Incomplete draft launch or join trace")
    chains={p:{} for p in gpu}
    for r in records:
        if r and r[0]=="q4chain" and int(r[1]) in chains:
            group=chains[int(r[1])]
            layer=int(r[2])
            if layer in group:
                raise ValueError("Duplicate verifier layer")
            group[layer]=tuple(map(float,r[-4:]))
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    if len(ids)!=128 or not reuse.keys()<=gpu.keys():
        raise ValueError("Invalid output or reuse trace")
    cursor=64
    for position,stop in stops.items():
        width,keep=map(int,stop[:2])
        if cursor!=position or not 1<=keep<=width<=4:
            raise ValueError("Invalid verifier trace")
        cursor+=keep
    if cursor!=191:
        raise ValueError("Incomplete request")
    duration=overlap=wait=hits=matched=changed=0
    min_fraction = 1.0
    max_join = 0.0
    ready=[]
    for p,row in gpu.items():
        a,b=map(float,row[:2])
        guess=list(map(int,row[2:]))
        assert a<b and len(guess)==7 and min(guess)>=0 and max(guess)<248320
        if offline is not None: matched+=sum(offline[p-64]==guess)
        n,k=map(int,stops[p][:2])
        if not shadow and len(ready)>=n-1:
            proposed=list(map(int,stops[p][4:]+extra[p][1:]))[:n-1]
            assert p in reuse and proposed==ready[:n-1]
            changed+=int(proposed!=list(map(int,reuse[p][1:n])))
        else:
            assert p not in reuse
        ready=guess[k:] if guess[:k]==ids[p-63:p-63+k] else []
        assert int(joins[p][0])==len(ready)
        delay = float(joins[p][1])
        if not math.isfinite(delay) or delay < 0:
            raise ValueError(f"Invalid join time at position {p}")
        max_join = max(max_join, delay)
        wait += delay
        if chains[p].keys()!=set(range(40)):
            raise ValueError(f"Incomplete verifier intervals at position {p}")
        intervals=[pair for x,y,z,w in chains[p].values() for pair in ((x,y),(z,w))]
        try:
            covered=intersection(a,b,intervals)
        except ValueError as error:
            raise ValueError(f"Position {p} failed concurrency check") from error
        min_fraction = min(min_fraction, covered / (b-a))
        hits+=1
        overlap+=covered
        duration+=b-a
    report=dict(rounds=len(gpu),overlapping=hits,draft_gpu_s=duration,intersection_s=overlap,
                min_round_fraction=min_fraction,max_join_s=max_join,
                fraction=overlap/duration,join_s=wait,reused=len(reuse),changed=changed,
                offline_matches=None if offline is None else int(matched),total=len(gpu)*7)
    print(report)
    if offline is not None and matched!=len(gpu)*7:
        raise ValueError("Check predictions")
    if write:
        report_path.write_text(json.dumps(report,indent=2))
    return report

if __name__=="__main__":
    audit(Path(sys.argv[1]),"--shadow" in sys.argv)
