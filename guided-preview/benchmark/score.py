"""Offline replication of the fixed two- and three-mark study, including controls."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
import os
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from numcodecs import blosc
from scipy import ndimage as ndi
from skimage.segmentation import watershed

from sheetcut.cut import propose
from sheetcut.forest import FULL
from .controls import WatershedBox
from .inputs import read_box
from .prompts import prompts, name
from .replay import manifest, retrieve

blosc.set_nthreads(1)
HERE = Path(__file__).resolve().parent
PLAN = "6bb83e2534af94f9ecf35877bedf6aca4b7da27da473c93448293d91a58ff11d"
MEASURES = ["f1", "recall", "wrong", "severe", "gain", "leak", "accepted"]


def erosion(labels):
    """Threshold a one-voxel eroded foreground and regrow entire mask."""
    fg = labels == 1
    cores = ndi.label(ndi.binary_erosion(fg), FULL)[0]
    sizes = np.bincount(cores.ravel())
    cores[sizes[cores] < 64] = 0
    grown = watershed(-ndi.distance_transform_edt(fg), cores,
                      mask=fg, connectivity=3)
    rest = fg & (grown == 0)
    grown[rest] = ndi.label(rest, FULL)[0][rest] + grown.max()
    return grown


def act(cc,k,p,x,protect=True):
    return bool(cc[k] and cc[x] and cc[k]!=cc[x] and (not protect or cc[k]==cc[p]))


def metrics(k,p,x,probes,winding,raw,methods):
    pos=probes[winding]
    pos=pos[(pos!=k)&(pos!=p)]
    neg=np.concatenate([t for w,t in probes.items() if w!=winding])
    neg=neg[neg!=x]
    assert k not in neg and p not in neg and len(pos)>0 and len(neg)>0
    initial=raw[pos]==raw[k]
    total=len(pos)
    rawtp=int(initial.sum())
    rawfp=int((raw[neg]==raw[k]).sum())
    for method,(do,cc) in methods.items():
        field=cc if do else raw
        assert field[k]>0 and (not do or field[k]!=field[x])
        if method!='two':
            assert field[p]==field[k]
        tp=int((field[pos]==field[k]).sum())
        fp=int((field[neg]==field[k]).sum())
        den=total+tp+fp
        rawden=total+rawtp+rawfp
        yield dict(method=method,accepted=int(do),tp=tp,fp=fp,own=total,other=len(neg),
                   f1=2*tp/den,recall=tp/total,wrong=fp/len(neg),leak=int(fp>0),
                   severe=int(5*(rawtp-tp)>=total),
                   gain=int(20*(tp*rawden-rawtp*den)>=den*rawden))


def evaluate(task):
    cache, case = task
    ct, lab, context = read_box(cache, case)
    # The algorithm and erosion baseline receive no reference data or clicks.
    _, mask, _ = propose(ct, lab)
    eroded = erosion(lab).ravel()
    qs, counts, probes, original = prompts(cache, case, lab)
    if not qs:
        return counts, [], []
    if (mask & (lab != 1)).any():
        raise ValueError("Protected label affected")
    middle = (slice(32, 160),)*3
    if not np.array_equal(context[middle], lab):
        raise ValueError("Context mismatch")
    raw = original.ravel()
    inner = ndi.label((lab == 1) & ~mask, FULL)[0].ravel()
    outer = ndi.label(context == 1, FULL)[0][middle].copy().ravel()
    wider = {}
    records, matched = [], []
    for pad, base, volume in [(0, raw, lab), (32, outer, context)]:
        box = WatershedBox(volume)
        for q in qs:
            k, p, x = [q[f] for f in ("keep", "protect", "exclude")]
            owner = raw[k]
            assert owner and raw[p] == raw[x] == owner
            if pad:
                # Change only this local parent. Leave the exterior untouched.
                if owner not in wider:
                    fg = context == 1
                    fg[middle][mask & (original == owner)] = False
                    wider[owner] = ndi.label(fg, FULL)[0][middle].copy().ravel()
                cc = wider[owner]
            else:
                cc = inner
            check = act(cc, k, p, x)
            methods = {"raw": (False, base), "two": (act(cc, k, p, x, False), cc),
                       "three": (check, cc)}
            if not pad:
                methods["erosion"] = (act(eroded, k, p, x), eroded)
            args = (k, p, x, probes, q["winding"], base)
            rows = [dict(**q, margin=pad, **m) for m in metrics(*args, methods)]
            records.extend(rows)
            if q["sampled"]:
                matched.extend(rows)
                marks = [tuple(np.asarray(np.unravel_index(i, lab.shape))+pad) for i in (k,p,x)]
                for mode in ("flat", "edt"):
                    pick, acted = box.select(*marks, mode)
                    field = (pick[middle] if pad else pick).ravel()
                    if acted:
                        assert field[k] and field[p] and not field[x]
                    extra = {mode: (acted, field)}
                    if mode == "flat":
                        extra["three_flat"] = methods["three"] if check else extra[mode]
                    matched.extend(dict(**q, margin=pad, **m) for m in metrics(*args, extra))
        del box
    return counts, records, matched


def summarize(table, stem, output):
    import pandas as pd

    groups=['scroll','margin','method']
    block=table.groupby(groups+['block','winding'])[MEASURES].mean().groupby(groups+['block']).mean()
    count=table.groupby(groups).agg(total=('keep','size'),acted=('accepted','sum'),
                severe_count=('severe','sum'),gain_count=('gain','sum'),leak_count=('leak','sum'))
    conditional=table.loc[table.accepted==1].groupby(groups).agg(
        active_severe=('severe','sum'),active_leak=('leak','sum'))
    overall=count.join(conditional).join(block.groupby(groups).mean()).join(
        block.groupby(groups).size().rename("blocks"))
    overall.to_csv(output/(stem+"_summary.csv"))
    block.to_csv(output/(stem+"_blocks.csv"))
    d=[]
    for (scroll,margin),sub in block.groupby(level=[0,1]):
        scores=sub.reset_index().pivot(index='block',columns='method',values='f1')
        for a,b in [('three','raw'),('three','two'),('three','erosion'),('three','flat'),
                    ('three','edt'),('three_flat','flat')]:
            if b not in scores.columns or a not in scores.columns:continue
            vals=(scores[a]-scores[b]).to_numpy()
            sim=np.random.default_rng(128).choice(vals,size=(20000,len(vals))).mean(1)
            lower,upper=np.percentile(sim,[2.5,97.5])
            d.append(dict(scroll=scroll,margin=margin,a=a,b=b,n=len(vals),delta=vals.mean(),
                          lo=lower,hi=upper,wins=int(sum(vals>1e-10)),losses=int(sum(vals< -1e-10))))
    pd.DataFrame(d).to_csv(output/(stem+"_diff.csv"),index=False)
    print(overall[['total','acted','severe_count','gain_count','active_severe','active_leak','f1','recall','wrong']].round(4).to_string())




def verify(output):
    """Require every integer count and check decimal scores within roundoff."""
    import pandas as pd
    for stem in ("all", "matched"):
        for kind in ("summary", "blocks", "diff"):
            compare(output, f"{stem}_{kind}.csv", pd)
    compare(output, "availability.csv", pd)


def compare(output, filename, pd):
    new = pd.read_csv(output/filename)
    reference = pd.read_csv(HERE.parent/"results"/filename)
    pd.testing.assert_frame_equal(new, reference, check_dtype=False, check_exact=False,
                                  rtol=0, atol=1e-12)
    print("Verified", filename, len(new), "rows")


def main():
    import pandas as pd
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path, help="Directory populated by benchmark/replay.py")
    parser.add_argument("output", type=Path, help="Fresh private directory outside the kit")
    parser.add_argument("--jobs", type=int, default=1, choices=(1, 2))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run without -O so all validation checks execute")
    if args.output.resolve().is_relative_to(HERE.parent):
        raise ValueError("Use an external output directory")
    plan = (HERE/"plan.json").read_bytes().replace(b"\r\n", b"\n")
    if sha256(plan).hexdigest() != PLAN:
        raise ValueError("Plan differs")
    for row in manifest(HERE/"inputs.csv"):
        retrieve(args.cache, row, True)
    cases = json.loads(plan)
    args.output.mkdir(parents=True, exist_ok=False)
    counts, records, matched = [], [], []
    with ProcessPoolExecutor(max_workers=args.jobs) as pool:
        tasks = [(args.cache, case) for case in cases]
        for i, (count, rows, subset) in enumerate(pool.map(evaluate, tasks), 1):
            counts.append(count)
            records.extend(rows)
            matched.extend(subset)
            print(i, len(tasks), name(cases[i-1]), count["eligible"], flush=True)
    pd.DataFrame(counts).to_csv(args.output/"availability.csv", index=False)
    for stem, series in (("all", records), ("matched", matched)):
        frame = pd.DataFrame(series)
        if frame.duplicated(["scroll","block","winding","keep","margin","method"]).any():
            raise ValueError("Duplicate query")
        summarize(frame, stem, args.output)
    verify(args.output)


if __name__ == "__main__":
    main()
