"""Extend a local selection into surrounding foreground by competing growth."""
import argparse
import json
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed
import tifffile

from .__main__ import patch, save
from .forest import FULL


def bounds(shape, origin, size):
    if not (len(shape) == len(origin) == len(size) == 3) or any(
            x < 0 or n < 1 or x+n > s for x, n, s in zip(origin, size, shape)):
        raise ValueError("Core outside supplied context")
    return tuple(slice(x, x+n) for x, n in zip(origin, size))


def extend(context, core, changes):
    """Propagate every connected core ID, never joining competing identities.

    Return a disjoint instance partition and a support map. A 1 means
    provisional outside the core, a 2 means directly assigned in the core.
    These are provenance values, not confidence scores or training labels.
    """
    if context.ndim != 3 or context.dtype != np.uint8 or context.max() > 2:
        raise ValueError("Expected uint8 0/1/2 context")
    fg = context == 1
    if changes.dtype != bool or changes.shape != fg[core].shape:
        raise ValueError("Boolean mask must match core")
    if np.any(changes & ~fg[core]):
        raise ValueError("Change outside foreground")
    fg[core][changes] = False
    markers = np.zeros_like(context, np.int32)
    markers[core] = ndi.label(fg[core], FULL)[0]
    if markers.any():
        ids = watershed(np.zeros_like(context), markers, mask=fg, connectivity=3)
    else:
        ids = markers
    support = (ids > 0).astype(np.uint8)
    support[core] *= 2
    return ids, support


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("context", type=Path, help="Original larger label box in 0/1/2")
    p.add_argument("proposal", type=Path, help="Core proposal directory")
    p.add_argument("out", type=Path)
    p.add_argument("--origin", type=int, nargs=3, required=True, help="ZYX offset of core")
    args = p.parse_args()
    original = tifffile.imread(args.context, maxworkers=1)
    report = json.loads((args.proposal/"report.json").read_text())
    core = bounds(original.shape, args.origin, report["shape"])
    with np.load(args.proposal/"changes.npz", allow_pickle=False) as delta:
        updated = patch(original[core], delta)
    ids, support = extend(original, core, updated != original[core])
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out/"instances.tif", ids)
    save(args.out/"support.tif", support)
    print("Exterior IDs are provisional. Use --instances for seed selection.")


if __name__ == "__main__":
    main()
