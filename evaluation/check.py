"""Recount the distributed tables without network access or source data."""
import argparse
import csv
from pathlib import Path

import numpy as np
from .score import summary


def read(path):
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def verify(path, prefix=""):
    blocks = read(path/(prefix+"blocks.csv"))
    for r in blocks:
        for key in ("f1", "recall", "separation", "retained"):
            r[key] = float(r[key]) if r[key] else None
        for key in ("removed", "foreground", "probes"):
            r[key] = int(r[key])
    pairs = read(path/(prefix+"pairs.csv"))
    reference = read(path/(prefix+"summary.csv"))
    obtained = summary(blocks, pairs)
    if len(reference) != len(obtained):
        raise AssertionError("Missing methods")
    for record, expected in zip(obtained, reference):
        if prefix == "snap_":
            cases = [b for b in blocks if b["method"] == record["method"]]
            record["edited"] = sum(b["removed"] + int(b["added"]) > 0 for b in cases)
            for field in ("added", "phantoms", "bridge_step"):
                record[field] = sum(int(b[field]) for b in cases)
        for k, value in record.items():
            if k == "method":
                assert value == expected[k]
            elif not np.isclose(float(expected[k]), value, rtol=0, atol=1e-12):
                raise AssertionError(f"Mismatch in {k}")
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path, nargs="?", default=Path("evidence"))
    root = parser.parse_args().path
    rows = verify(root)
    second = verify(root/"second")
    if (root/"snap_summary.csv").exists():
        verify(root, "snap_")
        verify(root/"second", "snap_")
        print("Native comparison tables match.")
    if (root/"followup"/"summary.csv").exists():
        verify(root/"followup")
        print("Follow-up local scores match.")
    print("Both main summary tables match block and pair records.")
    keyed = {(r["block"], r["method"]): r for r in rows}
    selected = [r for r in rows if r["method"] == "cut" and r["f1"] is not None]
    print("Total nodes and on-mask hits",
          [sum(int(r[k]) for r in rows if r["method"] == "raw") for k in ("nodes", "on_mask")])
    print("Scored blocks", len(selected), "probes", sum(r["probes"] for r in selected))
    for method in ("raw", "erosion", "unit_cut", "geometry"):
        diffs = np.array([r["f1"]-keyed[r["block"], method]["f1"] for r in selected])
        simulations = np.random.default_rng(128).choice(diffs, (20000, len(diffs))).mean(1)
        print("F1 change against", method, diffs.mean(), "block interval",
              np.percentile(simulations, [2.5, 97.5]))
    for group in sorted({r["group"] for r in selected}):
        diff = [r["f1"]-keyed[r["block"], "raw"]["f1"] for r in selected if r["group"] == group]
        print("Winding group starting at", group, "change", np.mean(diff))
    halo = read(root/"halo.csv")
    print("Separate with 0, 8, 16, 32 voxels added",
          [sum(r[f"margin{w}"] == "separate" for r in halo) for w in (0, 8, 16, 32)])
    extended = read(root/"extension.csv")
    for dataset in (rows, second):
        originals = {r["block"]: r["f1"] for r in dataset if r["method"] == "raw"}
        burden = [r for r in dataset if r["method"] == "cut" and r["f1"] is not None]
        for lower, upper in ((0., .01), (.01, 1.)):
            subset = [r for r in burden if lower < r["removed"]/r["foreground"] <= upper]
            losses = sum(r["f1"] < originals[r["block"]]-1e-10 for r in subset)
            print("Deletion fraction", lower, upper, "F1 losses/edited", losses, len(subset))
        raw = {r["block"]: r["f1"] for r in dataset if r["method"] == "raw" and r["f1"] is not None}
        cut = [r for r in dataset if r["method"] == "cut" and r["f1"] is not None]
        x = np.array([raw[r["block"]] for r in cut])
        y = np.array([r["f1"] for r in cut])
        wt = np.array([r["probes"] for r in cut])
        boot = np.random.default_rng(128).choice(y-x, (20000, len(x))).mean(1)
        print("Scored, probes, weighted before/after", len(x), wt.sum(),
              np.average(x, weights=wt), np.average(y, weights=wt),
              "drop largest one/two gains", np.sort(y-x)[:-1].mean(), np.sort(y-x)[:-2].mean(),
              "interval", np.percentile(boot, [2.5, 97.5]))
    by_key = {(r["block"], r["method"]): float(r["f1"]) for r in extended if r["f1"]}
    for control in ("compete_original", "flood_cut", "flood_original"):
        diff = np.array([by_key[b, "compete_cut"]-score for (b, m), score in by_key.items()
                         if m == control])
        boot = np.random.default_rng(128).choice(diff, (20000, len(diff))).mean(1)
        print("Competing growth after cuts vs", control, "wins/losses", (diff > 1e-10).sum(),
              (diff < -1e-10).sum(), "interval", np.percentile(boot, [2.5, 97.5]))
    for method in sorted({r["method"] for r in extended}):
        good = [r for r in extended if r["method"] == method and r["f1"]]
        print(method, len(good), sum(int(r["probes"]) for r in good), "F1 recall wrong",
              np.mean([[float(r[k]) for k in ("f1", "recall", "wrong")] for r in good], 0))


if __name__ == "__main__":
    main()
