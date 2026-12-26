"""Local follow-up on a single erratum. No pixel or coordinate export."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import tifffile
from scipy import ndimage as ndi

from .labels import box, propose, erosion, seam


def inspect(ct, lab, center):
    sl, _ = box(ct.shape, center)
    ids, edits, report = propose(ct[sl], lab[sl])
    if not edits.any():
        return report
    axis = report["axis"]
    lines = edits.swapaxes(axis, 2)
    values = ct[sl].swapaxes(axis, 2).astype(int)
    known = lab[sl].swapaxes(axis, 2) != 2
    depths = []
    for a, b in np.argwhere(lines.any(-1)):
        x = np.flatnonzero(lines[a, b])
        indices = np.arange(values.shape[2])
        # Post-hoc check. Do both flanks in the edited column rise above
        # the removed trough within six known samples on either side?
        left = (indices >= x.min()-6) & (indices < x.min()) & known[a, b]
        right = (indices <= x.max()+6) & (indices > x.max()) & known[a, b]
        if left.any() and right.any():
            row = values[a, b]
            depths.append(int(min(row[left].max(), row[right].max()) - row[x].min()))
    report["contact_profiles"] = dict(n=len(depths), rise10=sum(v >= 10 for v in depths),
                                      rise20=sum(v >= 20 for v in depths))
    unit = propose(ct[sl], lab[sl], cost="unit")[1]
    markers = erosion(lab[sl])
    for name, mask in (("original", np.zeros_like(edits)), ("proposal", edits),
                       ("unit", unit), ("erosion", seam(ct[sl], markers))):
        fg = lab == 1
        fg[sl][mask] = False
        data = dict(removed=int(mask.sum()), common=int((mask & edits).sum()))
        for k, n in ((1, 6), (3, 26)):
            components = ndi.label(fg, ndi.generate_binary_structure(3, k))[0]
            sizes = np.bincount(components.ravel())[1:]
            data[str(n)] = dict(components=len(sizes), largest=sorted(map(int, sizes))[-10:])
        report[name] = data
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("data", type=Path)
    p.add_argument("event")
    args = p.parse_args()
    with (args.data/"errata.csv").open(newline="") as f:
        r = next(row for row in csv.DictReader(f) if row["id"] == args.event)
    ct, labels = [tifffile.imread(args.data/k/(r["crop"]+".tif"), maxworkers=1)
                  for k in ("images", "labels")]
    print(json.dumps(inspect(ct, labels, np.array(json.loads(r["center_zyx"]))), indent=2))


if __name__ == "__main__":
    main()

