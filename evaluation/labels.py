"""Secondary test on user-supplied surface-label TIFF pairs. Exports counts only."""
import argparse
import csv
from hashlib import sha256
from itertools import groupby
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import tifffile

from sheetcut.cut import propose
from sheetcut.forest import FULL
from .baselines import erosion, seam
from .score import write_csv

ERRATA = "3e969737e4c352ec85ae5321f9b3948fd8363af852a5d7d8e2ed4c5a3a2119de"


def box(shape, center):
    corner = np.maximum(0, np.minimum(center-32, np.asarray(shape)-64))
    return tuple(slice(a, a+64) for a in corner), center-corner


def planted(labels, avoid):
    """Find one large, already separate component pair per crop. No CT test."""
    raw = ndi.label(labels == 1, FULL)[0]
    sizes = np.bincount(raw.ravel())
    if (sizes[1:] >= 2000).sum() < 2:
        return
    for k in (2, 1, 0):
        # Rays at a fixed stride; require a gap in known background.
        pos = raw.swapaxes(k, 2)
        sub = pos[32:-32:8, 32:-32:8, :]
        ends = (sub[:, :, :-1] != 0) & (sub[:, :, 1:] == 0)
        a, b, c = np.where(ends)
        for i, j, start in zip(32+a*8, 32+b*8, c):
            if start < 36 or start > pos.shape[-1]-40:
                continue
            u = pos[i, j, start]
            rest = np.flatnonzero(pos[i, j, start+1:start+10])
            if not len(rest) or rest[0] < 2:
                continue
            end = start+1+rest[0]
            v = pos[i, j, end]
            if v == u or min(sizes[u], sizes[v]) < 2000:
                continue
            p = np.array([i, j, start])
            p[[k, 2]] = p[[2, k]]
            q = p.copy()
            q[k] = end
            center = (p+q)//2
            if np.any(np.max(abs(avoid-center), axis=1) <= 64):
                continue
            sl, _ = box(labels.shape, center)
            p, q = p-center+32, q-center+32
            lab = labels[sl]
            components = ndi.label(lab == 1, FULL)[0]
            x, y = components[tuple(p)], components[tuple(q)]
            original = (components == x, components == y)
            if min(z.sum() for z in original) < 2000:
                continue
            grid = np.indices(lab.shape)
            tube = ((grid[k] >= p[k]) & (grid[k] <= q[k])
                    & (sum((grid[d]-32)**2 for d in range(3) if d != k) <= 16))
            if (tube & ((lab == 2) | ((lab == 1) & ~original[0] & ~original[1]))).any():
                continue
            added = tube & (lab == 0)
            noisy = lab.copy()
            noisy[added] = 1
            joined = ndi.label(noisy == 1, FULL)[0]
            assert joined[tuple(p)] == joined[tuple(q)]
            return sl, original, noisy, added


def integrity(binary, targets):
    connected = ndi.label(binary, FULL)[0]
    winners, keep = [], []
    for obj in targets:
        counts = np.bincount(connected[obj])
        counts[0] = 0
        winners.append(counts.argmax())
        keep.append(counts.max()/obj.sum())
    # Stronger than merely deleting the seed voxel.
    return int(min(keep) >= .95 and winners[0] != winners[1]), float(min(keep))


def injection(ct, lab, points, crop):
    example = planted(lab, points)
    if example is None:
        return []
    sl, targets, noisy, added = example
    _, clean_changes, _ = propose(ct[sl], lab[sl])
    _, edits, _ = propose(ct[sl], noisy)
    _, geom, _ = propose(ct[sl], noisy, geometry_only=True)
    _, unit, _ = propose(ct[sl], noisy, cost="unit")
    eroded = erosion(noisy)
    fg = noisy == 1
    methods = {"clean": clean_changes, "raw": np.zeros_like(fg), "cut": edits,
               "unit": unit, "geometry": geom, "erosion": seam(ct[sl], eroded)}
    low = np.flatnonzero(fg)
    lowest = low[np.argsort(ct[sl].ravel()[low], kind="stable")[:edits.sum()]]
    methods["dark"] = np.zeros_like(fg)
    methods["dark"].flat[lowest] = True
    out = []
    for key, removed in methods.items():
        data = lab[sl] if key == "clean" else noisy
        assert not (removed & (data != 1)).any()
        success, keep = integrity((data == 1) & ~removed, targets)
        out.append(dict(crop=crop, method=key, success=success, retention=keep,
                        planted=0 if key == "clean" else int(added.sum()),
                        recovered=int((added & removed).sum()),
                        collateral=int((~added & removed).sum())))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    path = args.data/"errata.csv"
    if sha256(path.read_bytes()).hexdigest() != ERRATA:
        raise ValueError("Expected pinned errata.csv")
    with path.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 33
    assert not set(r["crop"] for r in rows[:15]) & set(r["crop"] for r in rows[15:])
    proposals, controls, sources = [], [], []
    for crop, entries in groupby(rows[15:], lambda x: x["crop"]):
        entries = list(entries)
        points = np.array([json.loads(r["center_zyx"]) for r in entries])
        files = [args.data/k/(crop+".tif") for k in ("images", "labels")]
        ct, lab = [tifffile.imread(f, maxworkers=1) for f in files]
        assert ct.shape == lab.shape and min(ct.shape) >= 64
        sources.extend(dict(file=f.relative_to(args.data).as_posix(),
                            sha256=sha256(f.read_bytes()).hexdigest()) for f in files)
        for r, ctr in zip(entries, points):
            sl, q = box(ct.shape, ctr)
            _, mask, _ = propose(ct[sl], lab[sl])
            assert not (mask & (lab[sl] != 1)).any()
            close = np.linalg.norm(np.argwhere(mask)-q, axis=1) <= 16
            proposals.append(dict(event=r["id"], crop=crop, removed=int(mask.sum()),
                                  nearby=int(close.sum())))
        controls.extend(injection(ct, lab, points, crop))
    truth = {r["id"]: r["human_verdict"] for r in rows}
    for row in proposals:
        row["review"] = truth[row["event"]]
    args.out.mkdir(parents=True, exist_ok=True)
    write_csv(args.out/"errata.csv", proposals)
    stats = {}
    for verdict in ("CUT", "FILL", "UNCLEAR"):
        subset = [r for r in proposals if r["review"] == verdict]
        stats[verdict] = dict(events=len(subset), near=sum(r["nearby"] > 0 for r in subset),
                              changed_voxels=sum(r["removed"] for r in subset))
    (args.out/"review_counts.json").write_text(json.dumps(stats, indent=2))
    write_csv(args.out/"planted.csv", controls)
    write_csv(args.out/"label_sources.csv", sources)


if __name__ == "__main__":
    main()

