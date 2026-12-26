"""Post-hoc, native comparison with a locally supplied vesuvius-snap checkout."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy import ndimage as ndi

from . import data, second
from .score import outcomes, probe_sets, retrieval, summary, write_csv
from sheetcut.forest import FULL

REV = "48a5eb032a7fd4e847b49d449e13e906918995c6"
SOURCES = {
    "math.rs": "652837d22d5cd1b19e54e45447054fc2d4a74d788c4908025fc216a8df4d4b99",
    "topology.rs": "107f4557cf985cc65453d4e628e755c2c5794a03888a2c05b70a8837489453a7",
    "snap_zarr.rs": "c286365b78a332662ff746c58fb001cb35e274aea2d6c8434b6c2b45df4462b5",
}


def compile_adapter(src, build, rustc, change_order=False):
    """Only the dependency-free part of the pinned source is compiled."""
    build.mkdir(parents=True, exist_ok=True)
    for name, expected in SOURCES.items():
        content = (src/name).read_bytes().replace(b"\r\n", b"\n")
        if sha256(content).hexdigest() != expected:
            raise ValueError(f"Need {name} at vesuvius-snap {REV}")
        if name == "snap_zarr.rs":
            # Drop the streaming CLI, not the core tile implementation.
            content = content.split(b"/// Stream an entire OME-Zarr")[0]
            content = b"\n".join(line for line in content.splitlines()
                                 if not line.startswith((b"use rayon::", b"use crate::zarr::")))
            if change_order:
                original = b"neighborhood_mask_26(mask, z, y, x, ny, nx)"
                if content.count(original) != 1:
                    raise ValueError("Unexpected bridge gate")
                content = content.replace(original, b"neighborhood_mask_26(mask, ny, nx, z, y, x)")
            name = "tile.rs"
        (build/name).write_bytes(content)
    (build/"adapter.rs").write_bytes(Path(__file__).with_name("snap_bridge.rs").read_bytes())
    exe = build/("adapter.exe" if sys.platform == "win32" else "adapter")
    subprocess.run([rustc, "--edition=2024", "-C", "opt-level=3", "adapter.rs", "-o", exe.name],
                   cwd=build, check=True)
    return exe.resolve()


def native(exe, ct, fg, modes):
    buf = ct.tobytes() + (fg.astype(np.uint8)*255).tobytes()
    proc = subprocess.run([exe, *modes], input=buf, capture_output=True, timeout=60)
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode(errors="replace"))
    output = np.frombuffer(proc.stdout, np.uint8).reshape((len(modes),)+ct.shape)
    stats = proc.stderr.decode().splitlines()
    if len(stats) != len(modes):
        raise RuntimeError(proc.stderr.decode(errors="replace"))
    for mode, array, row in zip(modes, output, stats):
        name, *counts = row.split()
        if name != mode or not np.isin(array, [0, 255]).all():
            raise ValueError("Bad adapter output")
        yield mode, array > 0, list(map(int, counts))


def run(task):
    case, work, native_exe, variant_exe, extra = task
    idx = case["index"]
    name = "-".join(map(str, idx))
    if extra:
        cache = work/"data_1447"
        ct, lab = data.block(cache, idx, second.CT, second.M7)
        probes = probe_sets(cache, case, lab == 1, reader=second.vertices)
    else:
        cache = work/"data"
        ct, lab = data.block(cache, idx)
        probes = probe_sets(cache, case, lab == 1)
    fg = lab == 1
    common = dict(block=name, foreground=int(fg.sum()), probes=sum(map(len, probes.values())))
    rows, pairs = [], []

    def assess(method, mask, counts):
        phantom, bridge, plus, minus = counts
        if int(fg.sum())-phantom-bridge+plus-minus != int(mask.sum()):
            raise AssertionError(f"Mask accounting differs in {method}")
        labels = ndi.label(mask, FULL)[0].ravel()
        votes = {w: labels[p] for w, p in probes.items()}
        result = outcomes(votes)
        rows.append(dict(**common, method=method, removed=int((fg & ~mask).sum()),
                         added=int((~fg & mask).sum()), phantoms=phantom, bridge_step=bridge,
                         simple_adds=plus, simple_erodes=minus, **retrieval(votes),
                         sha256=sha256(mask.tobytes()).hexdigest()))
        return result

    ref = assess("raw", fg, (0, 0, 0, 0))
    for exe, prefix, modes in (
        (native_exe, "", ["bridge", "prune_bridge", "snap", "snap_bridge"]),
        (variant_exe, "order_", ["bridge", "snap_bridge"]),
    ):
        for mode, mask, counts in native(exe, ct, fg, modes):
            method = prefix+mode
            measured = assess(method, mask, counts)
            for (u, v), value in measured.items():
                pairs.append(dict(block=name, a=u, b=v, method=method,
                                  original=ref[u, v], outcome=value))
    for (u, v), verdict in ref.items():
        pairs.append(dict(block=name, a=u, b=v, method="raw", original=verdict, outcome=verdict))
    return rows, pairs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("src", type=Path, help="Pinned upstream src directory")
    p.add_argument("work", type=Path, help="Prior primary or secondary working directory")
    p.add_argument("reports", type=Path, help="Existing score directory with blocks.csv")
    p.add_argument("--second", action="store_true")
    p.add_argument("--rustc", default="rustc")
    p.add_argument("--jobs", type=int, default=1)
    args = p.parse_args()
    cache = args.work/("data_1447" if args.second else "data")
    with (args.reports/"inputs.csv").open(newline="") as f:
        for ref in csv.DictReader(f):
            if sha256((cache/ref["file"]).read_bytes()).hexdigest() != ref["sha256"]:
                raise ValueError(f"Input differs from recorded file: {ref['file']}")
    normal = compile_adapter(args.src, args.work/"snap-original", args.rustc)
    variant = compile_adapter(args.src, args.work/"snap-sensitivity", args.rustc, True)
    if args.second:
        plan = [dict(index=i, group=list(second.MESH))
                for i in second.select(args.work/"data_1447")]
    else:
        plan = json.loads((args.work/"plan.json").read_text())
    with (args.reports/"blocks.csv").open() as f:
        reference = {r["block"]: r for r in csv.DictReader(f) if r["method"] == "raw"}
    if len(plan) != len(reference):
        raise ValueError("Reference plan differs")
    rows, pairs = [], []
    with ThreadPoolExecutor(args.jobs) as pool:
        tasks = [(case, args.work, normal, variant, args.second) for case in plan]
        for k, (r, q) in enumerate(pool.map(run, tasks), 1):
            current = r[0]
            raw = reference[current["block"]]
            for field in ("foreground", "probes", "f1", "recall", "separation", "retained"):
                if str(current[field] if current[field] is not None else "") != raw[field]:
                    raise ValueError(f"Reference mismatch {field}")
            rows.extend(r)
            pairs.extend(q)
            if k % 10 == 0:
                print(k, len(plan), flush=True)
    stats = summary(rows, pairs)
    for row in stats:
        subset = [r for r in rows if r["method"] == row["method"]]
        row["edited"] = sum(r["added"] + r["removed"] > 0 for r in subset)
        for field in ("added", "phantoms", "bridge_step"):
            row[field] = sum(r[field] for r in subset)
    write_csv(args.reports/"snap_blocks.csv", rows)
    write_csv(args.reports/"snap_pairs.csv", pairs)
    write_csv(args.reports/"snap_summary.csv", stats)
    print((args.reports/"snap_summary.csv").read_text())


if __name__ == "__main__":
    main()
