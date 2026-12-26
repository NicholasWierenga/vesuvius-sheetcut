"""Supplementary transfer check on PHerc. 1447 (a second ESRF scroll)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi

from sheetcut.cut import propose
from sheetcut.forest import FULL
from .baselines import erosion
from .data import fetch, block, _covered
from .score import outcomes, retrieval, probe_sets, summary, write_csv

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc1447/"
CT = BASE+"volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr/0/"
M7 = BASE+("representations/predictions/surfaces/"
           "20250521151220-surface-20260413222639-surface-m7-L0-th0.2.zarr/0/")
MESH = {58: "20260928183143", 60: "20260928183144", 62: "20260928183145"}


@lru_cache(None)
def vertices(cache, w):
    code = MESH[w]
    url = BASE+f"segments/{code}-w{w:03}/mesh/{code}-on-20250521151220-8.64um.tifxyz/"
    return np.stack([tifffile.imread(fetch(cache/f"PHerc1447_w{w:03}.{k}.tif", url+k+".tif"),
                                     maxworkers=1) for k in "zyx"], -1)


def select(cache):
    choices = sorted(set.intersection(*(_covered(vertices(cache, w), (0, 200))
                                        for w in MESH)))
    np.random.default_rng(1447).shuffle(choices)
    result = []
    for idx in choices:
        if all(max(abs(a-b) for a, b in zip(idx, p)) >= 2 for p in result):
            result.append(idx)
        if len(result) == 24:
            break
    return result


def run(args):
    idx, work = args
    cache = work/"data_1447"
    name = "-".join(map(str, idx))
    ct, labels = block(cache, idx, CT, M7)
    fg = labels == 1
    _, edits, _ = propose(ct, labels)
    methods = dict(raw=ndi.label(fg, FULL)[0], erosion=erosion(labels),
                   cut=ndi.label(fg & ~edits, FULL)[0])
    probes = probe_sets(cache, dict(index=idx, group=list(MESH)), fg, reader=vertices)
    results, pairs = [], []
    for method, ids in methods.items():
        votes = {w: ids.ravel()[q] for w, q in probes.items()}
        if method == "raw":
            ref = outcomes(votes)
        results.append(dict(block=name, method=method, probes=sum(map(len, probes.values())),
                            foreground=int(fg.sum()), removed=int(edits.sum()) if method == "cut" else 0,
                            **retrieval(votes)))
        for (u, v), verdict in outcomes(votes).items():
            pairs.append(dict(block=name, a=u, b=v, original=ref[u, v],
                              method=method, outcome=verdict))
    return results, pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plan = select(args.work/"data_1447")
    (args.out/"plan.json").write_text(json.dumps(plan, indent=2))
    rows, pairs = [], []
    with ProcessPoolExecutor(args.jobs) as ex:
        for n, (r, q) in enumerate(ex.map(run, [(i, args.work) for i in plan]), 1):
            print(n, len(plan), flush=True)
            rows.extend(r)
            pairs.extend(q)
    write_csv(args.out/"blocks.csv", rows)
    write_csv(args.out/"pairs.csv", pairs)
    write_csv(args.out/"summary.csv", summary(rows, pairs))
    write_csv(args.out/"inputs.csv", [dict(file=f.name, sha256=sha256(f.read_bytes()).hexdigest())
              for f in sorted((args.work/"data_1447").iterdir())])
    print((args.out/"summary.csv").read_text())


if __name__ == "__main__":
    main()
