"""Exploratory extrapolation from original 128³ seeds to new outer probes."""
import argparse
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from sheetcut.extend import extend
from sheetcut.forest import FULL
from .halo import assemble, chunks, retrieve
from .score import get_mesh, probe_sets, write_csv


def outside(cache, case, fg):
    result = {}
    for w in case["group"]:
        p = get_mesh(cache, w) - np.array(case["index"])*128 + 32
        q = np.rint(p[((p >= 2) & (p < 190)).all(-1)]).astype(int)
        q = q[((q < 32) | (q >= 160)).any(-1)]
        indices = np.unique(np.ravel_multi_index(q.T, fg.shape))
        result[w] = indices[fg.ravel()[indices]]
    return {w: np.setdiff1d(q, np.concatenate([t for k, t in result.items() if k != w]))
            for w, q in result.items()}


def propagate_scores(ids, seeds, targets, core):
    """Inner seeds and outer targets have no coordinates in common."""
    src, dst = ids[core].ravel(), ids.ravel()
    windings = [w for w in seeds if len(targets[w]) >= 5]
    if len(windings) < 2:
        return dict(f1=None, recall=None, wrong=None, probes=0)
    score = []
    for w in windings:
        a = src[seeds[w]][:, None]
        own = dst[targets[w]]
        other = dst[np.concatenate([targets[v] for v in windings if v != w])]
        tp = ((a == own) & (a != 0)).sum(1)
        fp = ((a == other) & (a != 0)).sum(1)
        f1 = 2*tp/(len(own)+tp+fp)
        score.append([f1.mean(), tp.mean()/len(own), fp.mean()/len(other)])
    return dict(zip(("f1", "recall", "wrong"), np.mean(score, axis=0).tolist()),
                probes=sum(len(targets[w]) for w in windings))


def run(args):
    work, case = args
    name = "-".join(map(str, case["index"]))
    original = assemble(work, case["index"])
    core = (slice(32, 160),)*3
    seeds = probe_sets(work/"data", case, original[core])
    targets = outside(work/"data", case, original)
    with np.load(work/name/"ours.npz") as f:
        cut = f["cut"]
    rows = []
    for label, change in (("original", np.zeros_like(cut)), ("cut", cut)):
        binary = original.copy()
        binary[core][change] = False
        for compete in (False, True):
            if compete:
                ids, support = extend(original.astype(np.uint8), core, change)
                assert np.array_equal(ids[core], ndi.label(binary[core], FULL)[0])
            else:
                ids = ndi.label(binary, FULL)[0]
            key = ("compete_" if compete else "flood_") + label
            rows.append(dict(block=name, method=key,
                             **propagate_scores(ids, seeds, targets, core)))
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    plan = json.loads((args.work/"plan.json").read_text())
    keys = sorted({k for row in plan for k in chunks(row["index"])})
    with ThreadPoolExecutor(3) as ex:
        paths = list(ex.map(lambda k: retrieve(args.work, k), keys))
    write_csv(args.out/"extension_inputs.csv",
              [dict(file=p.name, sha256=sha256(p.read_bytes()).hexdigest()) for p in paths])
    with ProcessPoolExecutor(args.jobs) as pool:
        rows = []
        for i, batch in enumerate(pool.map(run, [(args.work, case) for case in plan]), 1):
            rows.extend(batch)
            if i % 10 == 0:
                print(i, flush=True)
    write_csv(args.out/"extension.csv", rows)
    for method in sorted({r["method"] for r in rows}):
        valid = [r for r in rows if r["method"] == method and r["f1"] is not None]
        print(method, len(valid), sum(r["probes"] for r in valid),
              np.mean([[r[k] for k in ("f1", "recall", "wrong")] for r in valid], axis=0))


if __name__ == "__main__":
    main()
