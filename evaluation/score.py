"""Compare single-seed propagation on withheld winding probes."""
import argparse
import csv
from functools import lru_cache
from hashlib import sha256
from itertools import combinations
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi

from .data import mesh, block
from .predict import digest
from sheetcut.forest import FULL

get_mesh = lru_cache(None)(mesh)


def probe_sets(cache, case, foreground, reader=get_mesh, counts=None):
    hits = []
    for winding in case["group"]:
        points = reader(cache, winding) - 128*np.array(case["index"])
        rounded = np.rint(points[((points >= 2) & (points < 126)).all(-1)]).astype(int)
        idx = np.unique(np.ravel_multi_index(rounded.T, foreground.shape))
        hits.append(idx[foreground.ravel()[idx]])
        if counts is not None:
            counts["nodes"] += len(idx)
            counts["on_mask"] += len(hits[-1])
    probes = {}
    for i, w in enumerate(case["group"]):
        other = np.concatenate(hits[:i]+hits[i+1:])
        unique = np.setdiff1d(hits[i], other)
        if len(unique) >= 5:
            probes[w] = unique
    return probes


def _votes(flat, probes):
    return {w: flat[p] for w, p in probes.items()}


def outcomes(votes):
    dominant = {}
    for w, labels in votes.items():
        counts = np.bincount(labels)
        counts[0] = 0  # absent probes are never a winning layer
        if counts.max() >= .8*len(labels):
            dominant[w] = counts.argmax()
    result = {}
    for pair in combinations(sorted(votes), 2):
        a, b = pair
        if a in dominant and b in dominant:
            result[pair] = "merged" if dominant[a] == dominant[b] else "separate"
        else:
            result[pair] = "uncertain"
    return result


def retrieval(votes):
    if len(votes) < 2:
        return dict(f1=None, recall=None, separation=None, retained=None)
    rows = []
    for w, pos in votes.items():
        neg = np.concatenate([p for k, p in votes.items() if k != w])
        same = (pos[:, None] == pos) & (pos[:, None] > 0)
        np.fill_diagonal(same, False)
        tp = same.sum(1)
        fp = ((pos[:, None] == neg) & (pos[:, None] > 0)).sum(1)
        # Missing or deleted seeds receive zero recall and zero F1.
        f1 = (2*tp/(len(pos)-1+tp+fp)).mean()
        recall = (tp/(len(pos)-1)).mean()
        separate = ((pos[:, None] != neg) & (pos[:, None] > 0) & (neg > 0)).mean()
        rows.append([f1, recall, separate, (pos > 0).mean()])
    return dict(zip(("f1", "recall", "separation", "retained"),
                    np.mean(rows, axis=0).tolist()))


def evaluate(work, case):
    name = "-".join(map(str, case["index"]))
    folder = work / name
    ct, lab = block(work/"data", case["index"])
    fg = lab == 1
    counts = dict(nodes=0, on_mask=0)
    probes = probe_sets(work/"data", case, fg, counts=counts)
    ref = outcomes(_votes(ndi.label(fg, FULL)[0].ravel(), probes))
    base = dict(block=name, group=case["group"][0], **counts, probes=sum(map(len, probes.values())),
                windings=len(probes), foreground=int(fg.sum()))
    results, pairs = [], []
    for mode in ("ours", "upstream"):
        info = json.loads((folder/(mode+".json")).read_text())
        if info["ct"] != digest(ct) or info["labels"] != digest(lab):
            raise ValueError(f"Changed inputs at {name}")
        with np.load(folder/(mode+".npz")) as archive:
            for key in archive.files:
                x = archive[key]
                if digest(x) != info["output_hashes"][key]:
                    raise ValueError(f"Changed output {key}: {name}")
                if x.dtype == bool:
                    if (x & ~fg).any():
                        raise ValueError("Edit outside the foreground")
                    removed = int(x.sum())
                    x = ndi.label(fg & ~x, FULL)[0]
                else:
                    if not np.array_equal(x > 0, fg):
                        raise ValueError("Changed support in assignment")
                    removed = 0
                votes = _votes(x.ravel(), probes)
                results.append(dict(**base, method=key, removed=removed, **retrieval(votes)))
                for (u, v), verdict in outcomes(votes).items():
                    pairs.append(dict(block=name, group=case["group"][0], a=u, b=v,
                                      original=ref[u, v], method=key, outcome=verdict))
    return results, pairs


def write_csv(path, rows):
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def summary(rows, pairs):
    out = []
    raw = np.array([r["f1"] for r in rows if r["method"] == "raw" and r["f1"] is not None])
    for key in sorted({r["method"] for r in rows}):
        all_rows = [r for r in rows if r["method"] == key]
        valid = [r for r in all_rows if r["f1"] is not None]
        vals = {field: float(np.mean([r[field] for r in valid]))
                for field in ("f1", "recall", "separation", "retained")}
        subset = [p for p in pairs if p["method"] == key]
        merged = [p for p in subset if p["original"] == "merged"]
        controls = [p for p in subset if p["original"] == "separate"]
        delta = np.array([r["f1"] for r in valid])-raw
        out.append(dict(method=key, scored=len(valid), **vals,
                        merged=len(merged), recovered=sum(p["outcome"] == "separate" for p in merged),
                        controls=len(controls), damaged=sum(p["outcome"] != "separate" for p in controls),
                        better=int((delta > 1e-10).sum()), worse=int((delta < -1e-10).sum()),
                        edited=sum(r["removed"] > 0 for r in all_rows),
                        removed=sum(r["removed"] for r in all_rows),
                        fg=sum(r["foreground"] for r in all_rows)))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    plan = json.loads((args.work/"plan.json").read_text())
    if len(plan) != 60:
        raise ValueError("Incomplete test plan")
    rows, pairs = [], []
    for case in plan:
        r, q = evaluate(args.work, case)
        rows.extend(r)
        pairs.extend(q)
    write_csv(args.out/"blocks.csv", rows)
    write_csv(args.out/"pairs.csv", pairs)
    stats = summary(rows, pairs)
    write_csv(args.out/"summary.csv", stats)
    print((args.out/"summary.csv").read_text())
    paths = sorted((args.work/"data").iterdir())
    inputs = [dict(file=p.name, sha256=sha256(p.read_bytes()).hexdigest())
              for p in paths if p.is_file() and p.name.startswith(("ct.", "m7.", "PHerc0139_w"))]
    write_csv(args.out/"inputs.csv", inputs)


if __name__ == "__main__":
    main()
