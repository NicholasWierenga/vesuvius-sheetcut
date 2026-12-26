"""Aggregate the post-hoc two-point probe experiment without counting clicks as trials."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np


METHODS = ("raw", "unconstrained", "flat", "edt", "erode_keep", "cut_keep",
           "erode_flat", "cut_flat")
METRICS = ("f1", "recall", "wrong", "severe")
CONTRASTS = (("cut_flat", "flat"), ("cut_flat", "erode_flat"), ("cut_flat", "edt"),
             ("cut_keep", "erode_keep"), ("cut_keep", "raw"),
             ("cut_keep", "unconstrained"), ("unconstrained", "raw"))


def read(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def save(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def partition(rows, key):
    grouped = defaultdict(list)
    for row in rows:
        grouped[row[key]].append(row)
    return grouped


def blocks(rows, subset):
    result = []
    columns = [m + "_" + k for m in METHODS for k in METRICS]
    for name, queries in partition(rows, "block").items():
        by_winding = partition(queries, "winding")
        accepted = [r for r in queries if r["cut_status"] == "cut"]
        avg = np.mean([np.mean([[float(r[c]) for c in columns] for r in qs], axis=0)
                       for qs in by_winding.values()], axis=0)
        result.append(dict(scroll=queries[0]["scroll"], subset=subset, block=name,
                           group=queries[0]["group"], windings=len(by_winding),
                           queries=len(queries), joined=sum(int(r["joined"]) for r in queries),
                           accepted=len(accepted),
                           accepted_severe=sum(int(r["cut_keep_severe"]) for r in accepted),
                           accepted_leak=sum(float(r["cut_keep_wrong"]) > 0 for r in accepted),
                           accepted_loss=sum(float(r["cut_keep_f1"]) + 1e-10 < float(r["raw_f1"])
                                             for r in accepted),
                           erosion_accepted=sum(r["erode_status"] == "cut" for r in queries),
                           either_removed=sum(int(r["either_removed"]) for r in queries),
                           **dict(zip(columns, avg))))
    return result


def comparisons(rows, a, b):
    data = np.array([[float(r[a+"_"+k])-float(r[b+"_"+k]) for k in METRICS] for r in rows])
    groups = np.array([int(r["group"]) for r in rows])
    delta = data[:, 0]
    rng = np.random.default_rng(128)
    draws = rng.choice(len(rows), (20000, len(rows)))
    base = dict(scroll=rows[0]["scroll"], subset=rows[0]["subset"], a=a, b=b,
                blocks=len(rows), wins=int((delta > 1e-10).sum()),
                losses=int((delta < -1e-10).sum()), tied=int((abs(delta) <= 1e-10).sum()),
                drop_best=float(np.sort(delta)[:-1].mean()) if len(delta) > 1 else "")
    for i, field in enumerate(METRICS):
        lo, hi = np.percentile(data[:, i][draws].mean(axis=1), [2.5, 97.5])
        base.update({field: data[:, i].mean(), field+"_lo": lo, field+"_hi": hi})
    detail = []
    for g in sorted(set(groups)):
        choose = groups == g
        detail.append(dict(scroll=base["scroll"], subset=base["subset"], a=a, b=b, group=g,
                           blocks=int(choose.sum()), delta=float(delta[choose].mean()),
                           without=float(delta[~choose].mean()) if (~choose).any() else ""))
    return base, detail


def summarize(table):
    reports, stats, detail = [], [], []
    for subset, rows in partition(table, "subset").items():
        keys = ("queries", "joined", "accepted", "accepted_severe", "accepted_leak",
                "accepted_loss", "erosion_accepted", "either_removed")
        counts = {k: sum(int(r[k]) for r in rows) for k in keys if k in rows[0]}
        for key in METHODS:
            avg = {k: np.mean([float(r[key+"_"+k]) for r in rows]) for k in METRICS}
            reports.append(dict(scroll=rows[0]["scroll"], subset=subset, method=key,
                                blocks=len(rows), **counts, **avg))
        for a, b in CONTRASTS:
            row, groups = comparisons(rows, a, b)
            stats.append(row)
            detail.extend(groups)
    return reports, stats, detail


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("output", type=Path, help="Fresh table directory")
    p.add_argument("--blocks", action="store_true", help="Recount from released block means")
    args = p.parse_args()
    rows = read(args.source)
    if not rows or len({r["scroll"] for r in rows}) != 1:
        raise ValueError("Specify one dataset per file")
    if args.blocks:
        table = rows
    else:
        if len(set((r["block"], r["seed"]) for r in rows)) != len(rows):
            raise ValueError("Duplicate query")
        table = blocks(rows, "all") + blocks([r for r in rows if int(r["joined"])], "joined")
    reports, stats, detail = summarize(table)
    args.output.mkdir(parents=True, exist_ok=False)
    save(args.output/"block_means.csv", table)
    save(args.output/"summary.csv", reports)
    save(args.output/"differences.csv", stats)
    save(args.output/"groups.csv", detail)
    print((args.output/"summary.csv").read_text())
    for r in stats:
        print(r["subset"], r["a"], "-", r["b"], "wins/losses", r["wins"], r["losses"],
              f'F1 {r["f1"]:+.4f} [{r["f1_lo"]:+.4f}, {r["f1_hi"]:+.4f}]')


if __name__ == "__main__":
    main()
