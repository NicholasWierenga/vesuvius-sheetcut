"""Time five fixed PHerc. 139 blocks offline. Requires the cached ours and
extension runs. The optional benchmark uses psutil on Windows."""
import argparse
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
from time import perf_counter as clock, process_time

METHODS = ("raw", "erosion", "cut", "flood_cut", "compete_cut")
CORE = (slice(32, 160),) * 3
EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"


def cached(path, *args, **kwargs):
    if not path.is_file():
        raise FileNotFoundError(f"Missing cache file {path}. Run predict and extension first.")
    return path


def memory():
    """Return resident and high-water bytes. No sampling thread."""
    try:
        import psutil
        proc = psutil.Process()
    except ImportError:
        if sys.platform == "win32":
            raise SystemExit("This optional benchmark needs psutil on Windows.")
        proc = None
    if sys.platform == "win32":
        return lambda: (proc.memory_info().rss, proc.memory_info().peak_wset)
    import resource
    scale = 1 if sys.platform == "darwin" else 1024
    return lambda: (proc.memory_info().rss if proc else None,
                    resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * scale)


def measure(work, case, method):
    # All methods load the same libraries in a fresh interpreter.
    start = clock()
    import numpy as np
    import numcodecs
    from scipy import ndimage as ndi
    from sheetcut.cut import propose
    from sheetcut.extend import extend
    from sheetcut.forest import FULL
    from . import data, halo
    from .baselines import erosion
    from .extension import outside, propagate_scores
    from .predict import digest
    from .score import probe_sets
    meter = memory()
    imports = clock() - start
    data.fetch = halo.fetch = cached
    numcodecs.blosc.set_nthreads(1)
    idx = case["index"]
    name = "-".join(map(str, idx))
    outputs = work/name/"ours.npz"
    context = method in ("flood_cut", "compete_cut")
    start = clock()
    if context:
        larger = halo.assemble(work, idx).astype(np.uint8)
        with np.load(outputs) as archive:
            cut = archive["cut"]
    else:
        ct, lab = data.block(work/"data", idx)
    read = clock() - start

    rss, before = meter()
    proposal = None
    start_cpu = process_time()
    start = clock()
    if method == "raw":
        ids = ndi.label(lab, FULL)[0]
    elif method == "erosion":
        ids = erosion(lab)
    elif method == "cut":
        instances, cut, report = propose(ct, lab)
        proposal = clock() - start
        ids = ndi.label((lab == 1) & ~cut, FULL)[0]
    elif method == "flood_cut":
        fg = larger == 1
        fg[CORE][cut] = False
        ids = ndi.label(fg, FULL)[0]
    elif method == "compete_cut":
        ids, support = extend(larger, CORE, cut)
    else:
        raise ValueError(method)
    compute = clock() - start
    cpu = process_time() - start_cpu
    _, highest = meter()

    # Verify only after both the compute interval and peak measurement.
    info = json.loads((work/name/"ours.json").read_text())
    if context:
        ct, lab = data.block(work/"data", idx)
        assert np.array_equal(larger[CORE], lab)
        seeds = probe_sets(work/"data", case, lab == 1)
        targets = outside(work/"data", case, larger == 1)
        scores = propagate_scores(ids, seeds, targets, CORE)
        with (EVIDENCE/"extension.csv").open() as f:
            ref = next(r for r in csv.DictReader(f)
                       if r["method"] == method and r["block"] == name)
        assert all(abs(float(ref[k]) - v) <= 1e-12 for k, v in scores.items())
        if method == "compete_cut":
            assert np.array_equal(ids[CORE], ndi.label((lab == 1) & ~cut, FULL)[0])
            assert np.array_equal(ids > 0, support > 0)
    assert digest(ct) == info["ct"] and digest(lab) == info["labels"]
    check = {"cut": cut} if context else {method: ids}
    if method == "cut":
        check = dict(instances=instances, cut=cut)
        assert report == info["report"]
    with np.load(outputs) as archive:
        for key, actual in check.items():
            assert np.array_equal(actual, archive[key]), (name, key)
            assert digest(actual) == info["output_hashes"][key], (name, key)
        if method == "cut":
            edited = lab.copy()
            edited[archive["cut"]] = 0
            assert np.array_equal(ids, ndi.label(edited, FULL)[0])
    mib = 2**20
    return dict(block=name, method=method, import_s=imports, read_decode_s=read,
                compute_s=compute, cpu_s=cpu, propose_s=proposal,
                pre_rss_mib=rss/mib if rss is not None else None,
                pre_peak_mib=before/mib, peak_mib=highest/mib,
                peak_rise_mib=(highest-before)/mib, verified=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("--worker", nargs=2, help=argparse.SUPPRESS)
    args = p.parse_args()
    if not __debug__:
        p.error("Verification requires assertions. Remove -O.")
    plan = json.loads((args.work/"plan.json").read_text())
    if plan != json.loads((EVIDENCE/"plan.json").read_text()):
        p.error("Expected the primary PHerc. 139 plan")
    if args.worker:
        i, method = args.worker
        print(json.dumps(measure(args.work, plan[int(i)], method)))
        return
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OMP_NUM_THREADS="1", BLOSC_NTHREADS="1")
    writer = None
    for i in range(5):
        for method in METHODS[i:] + METHODS[:i]:
            cmd = [sys.executable, "-B", "-m", "evaluation.profile",
                   str(args.work), "--worker", str(i), method]
            row = json.loads(subprocess.check_output(cmd, env=env))
            if writer is None:
                writer = csv.DictWriter(sys.stdout, fieldnames=row, lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            sys.stdout.flush()


if __name__ == "__main__":
    main()
