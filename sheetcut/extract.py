"""Select a local connected component from a single ZYX voxel."""
import argparse
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import tifffile

from .__main__ import save
from .forest import FULL


def select(labels, point, instances=False):
    if labels.ndim != 3 or len(point) != 3 or any(x < 0 or x >= n
                                                  for x, n in zip(point, labels.shape)):
        raise ValueError("Point outside input grid")
    if not instances and (labels.dtype != np.uint8 or labels.max() > 2):
        raise ValueError("Use uint8 0/1/2 or pass --instances for an ID map")
    value = int(labels[tuple(point)])
    if value < 1 or (not instances and value != 1):
        raise ValueError("Seed must be on the requested foreground")
    cc = ndi.label(labels == value, FULL)[0]
    return cc == cc[tuple(point)]


def main():
    p = argparse.ArgumentParser(description="Extract the connected foreground at a seed.")
    p.add_argument("labels", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("seed", metavar="ZYX", type=int, nargs=3)
    p.add_argument("--instances", action="store_true",
                   help="Read nonzero instance IDs instead of 0/1/2 surface labels")
    args = p.parse_args()
    labels = tifffile.imread(args.labels, maxworkers=1)
    region = select(labels, args.seed, args.instances)
    save(args.out, region.astype(np.uint8))
    print(f"{region.sum()} local voxels selected")


if __name__ == "__main__":
    main()
