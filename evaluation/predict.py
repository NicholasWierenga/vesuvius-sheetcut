"""Forward-only batch job. Writes no evaluation scores."""
import argparse
import concurrent.futures
from hashlib import sha256
import json
from pathlib import Path
import time

import numpy as np
from scipy import ndimage as ndi

from sheetcut.cut import propose
from sheetcut.forest import FULL
from .data import block, draw
from .baselines import upstream, erosion, seam


def digest(a):
    return sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def run(task):
    case, work, scripts, mode = task
    idx = case["index"]
    name = "-".join(map(str, idx))
    folder = work / name
    folder.mkdir(exist_ok=True, parents=True)
    ct, lab = block(work/"data", idx)
    info = dict(index=idx, ct=digest(ct), labels=digest(lab))
    start = time.perf_counter()
    if mode == "upstream":
        results = upstream(ct, lab, scripts, folder)
        info["seconds"] = time.perf_counter()-start
        # A binary seam is a local adaptation, not part of upstream output.
        for key in ("off", "on"):
            results[key+"_cut"] = seam(ct, results[key])
    elif mode == "ours":
        ids, mask, log = propose(ct, lab)
        info["seconds"] = time.perf_counter()-start
        info["report"] = log
        results = dict(instances=ids, cut=mask,
                       geometry=propose(ct, lab, geometry_only=True)[0],
                       unit_cut=propose(ct, lab, cost="unit")[1],
                       erosion=erosion(lab))
        results["erosion_cut"] = seam(ct, results["erosion"])
        results["raw"] = ndi.label(lab, FULL)[0]
        results["six"] = ndi.label(lab)[0]
        # Equal deletion budget, sorted by raw CT, stable ties.
        dark = np.zeros_like(mask)
        fg = np.flatnonzero(lab == 1)
        dark.flat[fg[np.argsort(ct.ravel()[fg], kind="stable")[:mask.sum()]]] = True
        results["dark_cut"] = dark
    else:
        raise ValueError(mode)
    info["output_hashes"] = {k: digest(a) for k, a in results.items()}
    np.savez_compressed(folder/(mode+".npz"), **results)
    (folder/(mode+".json")).write_text(json.dumps(info, indent=2))
    return name


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("work", type=Path)
    parser.add_argument("mode", choices=("ours", "upstream"))
    parser.add_argument("--scripts", type=Path)
    parser.add_argument("--jobs", type=int, default=1)
    args = parser.parse_args()
    if args.mode == "upstream" and not args.scripts:
        parser.error("provide --scripts path to the pinned comparator scripts")
    cases = draw(args.work / "data")
    plan = json.dumps(cases, indent=2)
    path = args.work / "plan.json"
    if path.exists() and path.read_text() != plan:
        raise ValueError("Plan differs")
    path.write_text(plan)
    tasks = [(case, args.work, args.scripts, args.mode) for case in cases]
    with concurrent.futures.ProcessPoolExecutor(args.jobs) as pool:
        for done, name in enumerate(pool.map(run, tasks), 1):
            print(f"{name} {done}/{len(tasks)}", flush=True)


if __name__ == "__main__":
    main()
