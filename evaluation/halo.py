"""Post-hoc bypass check on every local binary recovery, using unedited margins."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
from itertools import product
import json
from pathlib import Path

import numpy as np
from numcodecs import Blosc
from scipy import ndimage as ndi

from .data import block, M7, fetch
from .score import probe_sets, outcomes, write_csv
from sheetcut.forest import FULL


def chunks(idx):
    origin = np.array(idx)*128
    return list(product(*(range(a, b+1) for a, b in
                          zip((origin-32)//192, (origin+159)//192))))


def retrieve(work, key):
    name = "/".join(map(str, key))
    file = "m7."+name.replace("/", "_")
    path = work/"data"/file
    return fetch(path if path.exists() else work/"halo"/file, M7+name)


def assemble(work, idx):
    corner = np.array(idx)*128-32
    out = np.zeros((192,)*3, bool)
    for key in chunks(idx):
        rel = np.array(key)*192 - corner
        area = tuple(slice(max(0, d), min(192, d+192)) for d in rel)
        src = tuple(slice(max(0, -d), min(192, 192-d)) for d in rel)
        data = Blosc().decode(retrieve(work, key).read_bytes())
        out[area] = np.frombuffer(data, np.uint8).reshape((192,)*3)[src] > 0
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    plan = json.loads((args.work/"plan.json").read_text())
    with (args.out/"pairs.csv").open() as f:
        pairs = [r for r in csv.DictReader(f) if r["method"] == "cut"
                 and r["original"] == "merged" and r["outcome"] == "separate"]
    chosen = {r["block"] for r in pairs}
    plan = {"-".join(map(str, r["index"])): r for r in plan}
    keys = sorted({k for name in chosen for k in chunks(plan[name]["index"])})
    with ThreadPoolExecutor(3) as ex:
        paths = list(ex.map(lambda k: retrieve(args.work, k), keys))
    write_csv(args.out/"halo_inputs.csv",
              [dict(file=p.name, sha256=sha256(p.read_bytes()).hexdigest()) for p in paths])
    rows = []
    for name in sorted(chosen):
        case = plan[name]
        _, lab = block(args.work/"data", case["index"])
        fg = assemble(args.work, case["index"])
        core = (slice(32, 160),)*3
        assert np.array_equal(fg[core], lab)
        probes = probe_sets(args.work/"data", case, lab == 1)
        with np.load(args.work/name/"ours.npz") as f:
            fg[core][f["cut"]] = False
        by_width = {}
        for margin in (0, 8, 16, 32):
            sl = (slice(32-margin, 160+margin),)*3
            mid = (slice(margin, margin+128),)*3
            cc = ndi.label(fg[sl], FULL)[0][mid].ravel()
            by_width[margin] = outcomes({w: cc[v] for w, v in probes.items()})
        for row in pairs:
            if row["block"] == name:
                a, b = int(row["a"]), int(row["b"])
                assert by_width[0][a, b] == "separate"
                rows.append(dict(block=name, a=a, b=b,
                                 **{f"margin{k}": v[a, b] for k, v in by_width.items()}))
    write_csv(args.out/"halo.csv", rows)


if __name__ == "__main__":
    main()
