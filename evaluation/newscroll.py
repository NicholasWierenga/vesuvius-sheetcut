"""Frozen follow-up using previously untouched PHerc. 139 winding groups."""
import argparse
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path
import time

import numpy as np
import requests
from numcodecs import blosc
from scipy import ndimage as ndi

from evaluation import data
from evaluation.halo import chunks, assemble
from evaluation.score import probe_sets, retrieval, outcomes, write_csv, summary
from evaluation.extension import outside, propagate_scores
from sheetcut.cut import propose
from sheetcut.extend import extend
from sheetcut.forest import FULL

ROOT = Path(data.__file__).resolve().parents[1]
NEW = {
    46: "20260325000000-w046_20260325", 47: "20260206000001-w047_2026020613",
    48: "20260219000001-w048_2026021912", 49: "20260318000000-w049_20260318",
    50: "20260302000001-w050_2026030220", 51: "20260306000001-w051_2026030600",
}
DEV = [(36,32,21),(36,32,24),(60,20,29),(41,32,29),(48,33,29),(54,35,26),
       (57,35,26),(48,33,20),(47,21,24),(35,20,27),(56,35,23),(59,35,23),
       (60,33,18),(47,24,30),(57,35,21),(36,32,18)]
SCOUT = [(48,23,29),(53,24,30),(53,32,32),(36,32,23),(42,23,32),(47,21,26)]
BANDS = ((33,41),(42,50),(51,59))
TRIPLES = ((46,47,48),(49,50,51))


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def distance(a,b):
    return max(abs(x-y) for x,y in zip(a,b))


def draw(work):
    old_plan = json.loads((ROOT/"evidence"/"plan.json").read_text())
    prior = DEV + SCOUT + [tuple(row["index"]) for row in old_plan]
    assert len(prior)==82 and len(set(prior))==82
    assert set(NEW).isdisjoint({w for row in old_plan for w in row["group"]}|{35,36,37})
    prior_tiles = set().union(*(set(chunks(p)) for p in prior))
    meshes = {w:data.mesh(work/"data",w) for w in NEW}
    queues = []
    for low, high in BANDS:
        for group in TRIPLES:
            eligible = set.intersection(*(data._covered(meshes[w],(low,high)) for w in group))
            queue = sorted(idx for idx in eligible if prior_tiles.isdisjoint(chunks(idx)))
            seed = 1390000 + 100*low + group[0]
            np.random.default_rng(seed).shuffle(queue)
            queues.append((low, group, queue))
            print("geometry candidates", low, group, len(eligible), len(queue), seed, flush=True)
    chosen = []
    for _ in range(4):
        for low, group, queue in queues:
            while queue:
                idx = queue.pop()
                if all(distance(idx, c["index"])>=2 for c in chosen):
                    chosen.append(dict(index=list(idx),group=list(group),band=low))
                    break
            else:
                raise RuntimeError("Insufficient geometry")
    chosen_keys = [c["index"] for c in chosen]
    keys = set().union(*(set(chunks(idx)) for idx in chosen_keys))
    assert not keys & prior_tiles
    qa = dict(cases=len(chosen), prior=len(prior), prior_tiles=len(prior_tiles),
              new_tiles=len(keys), reused_tiles=len(keys & prior_tiles),
              min_prior_linf=min(distance(a,b) for a in chosen_keys for b in prior),
              min_fresh_linf=min(distance(a,b) for a,b in combinations(chosen_keys,2)))
    assert qa["min_prior_linf"]>=2 and qa["min_fresh_linf"]>=2
    print(qa)
    planpath=work/"plan.json"
    if planpath.exists():
        assert chosen==json.loads(planpath.read_text())
    else:
        planpath.write_bytes(json.dumps(chosen, indent=2).encode())
        (work/"overlap.json").write_text(json.dumps(qa,indent=2))
    print("plan sha256",sha(planpath),flush=True)
    return chosen

PLAN_HASH = "35226a729c156f1307a450174ee3ac51adc367ff255b81a65c4a24245bb5f9ad"


def inputs(work, plan):
    for w, seg in NEW.items():
        prefix = data.BASE + f"segments/{seg}/mesh/{seg[:14]}-on-20250728140407-9.362um.tifxyz/"
        for k in "zyx":
            yield work/"data"/f"PHerc0139_w{w:03}.{k}.tif", prefix+k+".tif"
    for row in plan:
        idx = np.array(row["index"])
        yield work/"data"/("ct."+"_".join(map(str,idx))), data.CT+"/".join(map(str,idx))
        main = tuple(idx*128//192)
        for key in chunks(idx):
            rel = "data" if key==main else "halo"
            yield work/rel/("m7."+"_".join(map(str,key))), data.M7+"/".join(map(str,key))


def fetch_all(work, plan):
    assert sha256((work/"plan.json").read_text().encode()).hexdigest()==PLAN_HASH
    recorded = []
    total = 0
    with requests.Session() as session:
        for path, url in inputs(work, plan):
            if not path.exists():
                path.parent.mkdir(parents=True,exist_ok=True)
                for attempt in range(4):
                    try:
                        with session.get(url, stream=True, timeout=25) as response:
                            response.raise_for_status()
                            if total + int(response.headers.get("Content-Length",3_000_000))>158_000_000:
                                raise ValueError("Byte cap exceeded")
                            b = response.raw.read(3_000_001)
                            if len(b)>3_000_000 or len(b)!=int(response.headers.get("Content-Length",len(b))):
                                raise IOError("Unexpected object size")
                            path.write_bytes(b)
                        break
                    except (requests.RequestException,IOError):
                        if attempt==3:
                            raise
                        time.sleep(2**attempt)
            size = path.stat().st_size
            total += size
            recorded.append(dict(file=path.relative_to(work).as_posix(),url=url,bytes=size,sha256=sha(path)))
            if len(recorded)%18==0: print(len(recorded),total,flush=True)
    print("files",len(recorded),"bytes",total,flush=True)
    p = work/"inputs.csv"
    if p.exists():
        import csv
        with p.open() as f:
            existing = list(csv.DictReader(f))
        assert len(existing)==len(recorded)
        assert all(str(r[k])==s[k] for r,s in zip(recorded,existing) for k in r)
    else:
        write_csv(p,recorded)

def evaluate(work,case):
    idx=case["index"]
    key="-".join(map(str,idx))
    ct,lab=data.block(work/"data",idx)
    fg=lab==1
    _, cut, _=propose(ct,lab)
    assert cut.dtype==bool and not (cut & ~fg).any()
    original=assemble(work,idx)
    core=(slice(32,160),)*3
    assert np.array_equal(original[core],fg)
    count=dict(nodes=0,on_mask=0)
    seeds=probe_sets(work/"data",case,fg,counts=count)
    targets=outside(work/"data",case,original)
    strata=dict(block=key,group=case["group"][0],band=case["band"])
    local,pairs,outer=[],[],[]
    for m,change in (("raw",np.zeros_like(cut)),("cut",cut)):
        base=ndi.label(fg & ~change,FULL)[0]
        votes={w:base.ravel()[q] for w,q in seeds.items()}
        local.append(dict(**strata,method=m,**count,probes=sum(map(len,seeds.values())),
                          windings=len(seeds),foreground=int(fg.sum()),
                          removed=int(change.sum()),**retrieval(votes)))
        if m=="raw":
            ref=outcomes(votes)
        for (u,v),verdict in outcomes(votes).items():
            pairs.append(dict(**strata,method=m,a=u,b=v,original=ref[u,v],outcome=verdict))
        ids,support=extend(original.astype(np.uint8),core,change)
        assert np.array_equal(ids[core],base)
        assert not ((ids>0) & ~original).any()
        perf=propagate_scores(ids,seeds,targets,core)
        outer.append(dict(**strata,method="compete_"+("original" if m=="raw" else m),
                          seeds=sum(len(seeds[w]) for w in seeds if len(targets[w])>=5)
                          if perf["f1"] is not None else 0,**perf))
        del ids,support
    return local,pairs,outer


def score(work,plan):
    assert sha256((work/"plan.json").read_text().encode()).hexdigest()==PLAN_HASH
    local,pairs,outer=[],[],[]
    for n,c in enumerate(plan,1):
        start=time.perf_counter()
        l,p,e=evaluate(work,c)
        local.extend(l)
        pairs.extend(p)
        outer.extend(e)
        print(n,"of",len(plan),round(time.perf_counter()-start,2),flush=True)
    for name,rows in [("blocks",local),("pairs",pairs),("extension",outer),
                      ("summary",summary(local,pairs))]:
        write_csv(work/(name+".csv"),rows)
    print("Finished",len(plan),flush=True)

def report(work):
    import csv
    out=[]
    for endpoint,fn,m0,m1,third in (
        ("outer","extension","compete_original","compete_cut","wrong"),
        ("core","blocks","raw","cut","separation"),
    ):
        with (work/(fn+".csv")).open() as f:
            records=list(csv.DictReader(f))
        assert len(records)==48
        before=[r for r in records if r["method"]==m0]
        after=[r for r in records if r["method"]==m1]
        assert len(before)==len(after)==24
        assert [(r["block"],bool(r["f1"]),r["probes"]) for r in before]==[
            (r["block"],bool(r["f1"]),r["probes"]) for r in after]
        for lo,group in [(None,None)]+[(band[0],g[0]) for band in BANDS for g in TRIPLES]:
            sel=[i for i,r in enumerate(before) if r["f1"] and
                 (lo is None or (int(r["band"])==lo and int(r["group"])==group))]
            def values(rows,name):
                return np.array([float(rows[i][name]) for i in sel])
            row=dict(endpoint=endpoint,band=lo,group=group,scored=len(sel))
            if sel:
                delta=values(after,"f1")-values(before,"f1")
                probes=values(before,"probes")
                row["probes"]=int(probes.sum())
                row["seeds"]=int(values(before,"seeds" if endpoint=="outer" else "probes").sum())
                for key in ("f1","recall",third):
                    a,b=values(before,key),values(after,key)
                    row[key+"_original"]=float(a.mean())
                    row[key+"_cut"]=float(b.mean())
                    row[key+"_delta"]=float((b-a).mean())
                row["better"]=int((delta>1e-10).sum())
                row["worse"]=int((delta< -1e-10).sum())
                row["ties"]=len(sel)-row["better"]-row["worse"]
                if lo is None:
                    sims=np.random.default_rng(128).choice(delta,(20000,len(delta))).mean(axis=1)
                    row["lower"],row["upper"]=np.percentile(sims,[2.5,97.5]).tolist()
                    row["drop_largest"]=np.mean(np.sort(delta)[:-1]).item()
                    row["probe_weighted_delta"]=np.average(delta,weights=probes).item()
                    print(json.dumps(row,indent=2))
            out.append(row)
    (work/"effects.json").write_text(json.dumps(out,indent=2))


if __name__=="__main__":
    blosc.set_nthreads(1)
    data.SEGMENTS.update(NEW)
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work",type=Path)
    parser.add_argument("--stage",choices=["plan","fetch","run","report","all"],default="all")
    args=parser.parse_args()
    if args.stage!="report":
        args.work.mkdir(parents=True,exist_ok=True)
        cases=draw(args.work)
        if args.stage!="plan":
            fetch_all(args.work,cases)
        if args.stage in ("run","all"):
            score(args.work,cases)
    if args.stage in ("run","all","report"):
        report(args.work)

