"""Post-hoc test of known-different point selection on published winding probes."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from numcodecs import blosc
from scipy import ndimage as ndi

from evaluation import data, second
from evaluation.baselines import erosion
from evaluation.predict import digest
from evaluation.score import probe_sets, retrieval, write_csv
from sheetcut.cut import propose
from sheetcut.forest import FULL

from sheetcut.exclusion import route, compete

blosc.set_nthreads(1)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def check_cache(cache, evidence):
    for row in read_rows(evidence/"inputs.csv"):
        path = cache/row["file"]
        if sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Local input hash mismatch at {path}")


def load(config):
    work, evidence, s, case = config
    idx = case["index"]
    block = "-".join(map(str, idx))
    if s == "139":
        cache = work/"data"
        ct, lab = data.block(cache, idx)
        probes = probe_sets(cache, case, lab == 1)
        folder = work/block
        manifest = json.loads((folder/"ours.json").read_text())
        if manifest["ct"] != digest(ct) or manifest["labels"] != digest(lab):
            raise ValueError("Mismatched inputs")
        with np.load(folder/"ours.npz", allow_pickle=False) as predictions:
            edits, eroded = predictions["cut"], predictions["erosion"]
        for key, obj in [("cut", edits), ("erosion", eroded)]:
            if digest(obj) != manifest["output_hashes"][key]:
                raise ValueError(f"Unexpected {key} hash")
    elif s in ("1447", "139extra"):
        if s == "1447":
            cache = work/"data_1447"
            ct, lab = data.block(cache, idx, second.CT, second.M7)
            probes = probe_sets(cache, case, lab == 1, reader=second.vertices)
        else:
            cache = work/"data"
            data.SEGMENTS.update({
                46: "20260325000000-w046_20260325", 47: "20260206000001-w047_2026020613",
                48: "20260219000001-w048_2026021912", 49: "20260318000000-w049_20260318",
                50: "20260302000001-w050_2026030220", 51: "20260306000001-w051_2026030600",
            })
            ct, lab = data.block(cache, idx)
            probes = probe_sets(cache, case, lab == 1)
        edits = propose(ct, lab)[1]
        eroded = erosion(lab)
    else:
        raise ValueError(s)
    fg = lab == 1
    if edits.dtype != bool or np.any(edits & ~fg) or not np.array_equal(eroded > 0, fg):
        raise ValueError("Invalid candidate support")
    raw = ndi.label(fg, FULL)[0]
    cut = ndi.label(fg & ~edits, FULL)[0]
    ref = {r["method"]: r for r in read_rows(evidence/"blocks.csv") if r["block"] == block}
    for key, field in [("raw", raw), ("erosion", eroded), ("cut", cut)]:
        if key == "erosion" and s == "139extra":
            continue  # Additional experiment measured only raw and binary cut.
        scores = retrieval({w: field.ravel()[p] for w, p in probes.items()})
        for metric in ("f1", "recall", "separation", "retained"):
            a, b = scores[metric], ref[key][metric]
            if not (a is None and not b or
                    a is not None and b and abs(a - float(b)) < 1e-11):
                raise ValueError(f"Reference mismatch for {block} {key} {metric}")
        if key == "cut" and int(edits.sum()) != int(ref[key]["removed"]):
            raise ValueError("Wrong deletion count")
    return block, probes, raw, eroded, cut


def leave_two_out(points, winding, shape):
    """Map each seed to the nearest distinct-winding point, ignoring solver results."""
    zyx = np.stack(np.unravel_index(points, shape), axis=1)
    dsq = np.sum((zyx[:, None] - zyx[None, :])**2, axis=-1)
    same = winding[:, None] == winding[None, :]
    dsq[same] = np.iinfo(dsq.dtype).max
    # points is sorted by flat index, so argmin implements the fixed tie-break.
    return zyx, np.argmin(dsq, axis=1)


def watershed_votes(raw, zyx, a, b, box, elevations):
    offset = np.array([s.start for s in box])
    where = zyx - offset
    keep, reject = tuple(where[a]), tuple(where[b])
    region = raw[box] == raw[tuple(zyx[a])]
    valid = np.all((where >= 0) & (where < region.shape), axis=1)
    coord = tuple(where[valid].T)
    results = []
    for signal in (None, elevations[box]):
        selected = compete(region, keep, reject, signal)
        hits = np.zeros(len(zyx), bool)
        hits[valid] = selected[coord]
        if not hits[a] or hits[b]:
            raise ValueError("Watershed failed to respect the anchors")
        results.append(hits)
    return results


def metrics(hits, truth, raw_tp):
    tp = int(np.count_nonzero(hits & truth[0]))
    fp = int(np.count_nonzero(hits & truth[1]))
    n, m = int(truth[0].sum()), int(truth[1].sum())
    return 2*tp/(n + tp + fp), tp/n, fp/m, int(5*(raw_tp - tp) >= n)


def run(config):
    work, evidence, s, case = config
    name, probes, raw, eroded, cut = load(config)
    if len(probes) < 2:
        return name, []
    mapping = sorted((int(p), int(w)) for w, pp in probes.items() for p in pp)
    points, winding = np.array(mapping).T
    if len(np.unique(points)) != len(points):
        raise ValueError("Duplicate references")
    zyx, reject = leave_two_out(points, winding, raw.shape)
    r, e, c = (x.ravel()[points] for x in (raw, eroded, cut))
    boxes = ndi.find_objects(raw)
    elev = -ndi.distance_transform_edt(raw > 0) if np.any(r == r[reject]) else None
    rows, cache = [], {}
    for a, b in enumerate(reject):
        pair = [a, b]
        raw_hit = r == r[a]
        cut_hit = (c[a] > 0) & (c == c[a])
        erode_hit = e == e[a]
        joined = bool(raw_hit[b])
        decision = route(r[pair], c[pair])
        erosion_action = route(r[pair], e[pair])
        if joined:
            key = tuple(sorted(pair))
            if key not in cache:
                cache[key] = watershed_votes(raw, zyx, a, b, boxes[r[a] - 1], elev)
            flat, edt = cache[key]
            if not flat[a]:
                flat, edt = raw_hit & ~flat, raw_hit & ~edt
            if not (flat[a] and edt[a] and not flat[b] and not edt[b]):
                raise ValueError("Bad watershed marker orientation")
        else:
            flat = edt = raw_hit
        choices = dict(raw=raw_hit, unconstrained=cut_hit, flat=flat, edt=edt,
                       erode_keep=erode_hit if erosion_action == "cut" else raw_hit,
                       cut_keep=cut_hit if decision == "cut" else raw_hit,
                       erode_flat=erode_hit if erosion_action == "cut" else flat,
                       cut_flat=cut_hit if decision == "cut" else flat)
        truth = np.array([winding == winding[a], winding != winding[a]])
        truth[:, pair] = False
        raw_tp = int(np.count_nonzero(raw_hit & truth[0]))
        row = dict(scroll=s, group=case["group"][0], block=name,
                   winding=int(winding[a]), seed=int(points[a]), exclude=int(points[b]),
                   joined=int(joined), cut_status=decision, erode_status=erosion_action,
                   either_removed=int(min(c[pair]) == 0), own=int(truth[0].sum()),
                   other=int(truth[1].sum()))
        for key, hits in choices.items():
            if key in ("cut_flat", "erode_flat", "flat", "edt"):
                if not hits[a] or hits[b] or (hits & ~raw_hit).any():
                    raise ValueError("Unintended assignment outside original selection")
            values = metrics(hits, truth, raw_tp)
            for metric, val in zip(("f1", "recall", "wrong", "severe"), values):
                row[f"{key}_{metric}"] = val
        rows.append(row)
    return name, rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("scroll", choices=("139", "1447", "139extra"))
    p.add_argument("work", type=Path, help="Existing batch or second input cache")
    p.add_argument("evidence", type=Path, help="Matching plan, blocks and inputs directory")
    p.add_argument("out", type=Path, help="Private per-query CSV")
    p.add_argument("--jobs", type=int, default=1, choices=(1, 2))
    args = p.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    plan = json.loads((args.evidence/"plan.json").read_text())
    if args.scroll == "1447":
        plan = [dict(index=idx, group=list(second.MESH)) for idx in plan]
    if args.scroll == "139extra":
        expected = "35226a729c156f1307a450174ee3ac51adc367ff255b81a65c4a24245bb5f9ad"
        normalized = json.dumps(plan, indent=2).encode()
        if sha256(normalized).hexdigest() != expected:
            raise ValueError("Changed supplemental plan")
    cache = {"139": args.work/"data", "1447": args.work/"data_1447",
             "139extra": args.work}[args.scroll]
    check_cache(cache, args.evidence)
    tasks = [(args.work, args.evidence, args.scroll, case) for case in plan]
    rows = []
    with ProcessPoolExecutor(args.jobs) as pool:
        for count, (name, batch) in enumerate(pool.map(run, tasks), 1):
            rows += batch
            print(count, "/", len(tasks), name, len(batch), "anchors,", len(rows),
                  "total", flush=True)
    write_csv(args.out, rows)


if __name__ == "__main__":
    main()
