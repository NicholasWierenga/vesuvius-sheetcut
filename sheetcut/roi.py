"""Read colocated 3-D uint8 CT and labels from local level-0 (OME-)Zarr."""
import argparse
import json
from pathlib import Path

import numpy as np
import zarr

from .__main__ import save
from .extend import bounds


def level_zero(path):
    source = zarr.open(str(path), mode="r")
    if isinstance(source, zarr.Array):
        array = source
    else:
        attrs = dict(source.attrs)
        multiscales = attrs.get("multiscales", attrs.get("ome", {}).get("multiscales", []))
        key = "0"
        if multiscales:
            if len(multiscales) != 1:
                raise ValueError("Expected a single image")
            scale = multiscales[0]
            axes = [item["name"] if isinstance(item, dict) else item
                    for item in scale.get("axes", [])]
            if axes and axes != list("zyx"):
                raise ValueError("Expected ZYX metadata")
            key = scale["datasets"][0]["path"]
        array = source[key]
    axes = array.attrs.get("_ARRAY_DIMENSIONS") or array.metadata.to_dict().get("dimension_names")
    if axes and list(axes) != list("zyx"):
        raise ValueError("Expected ZYX axes")
    if array.ndim != 3 or array.dtype != np.uint8:
        raise ValueError("Requires 3D uint8 arrays")
    return array


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ct", type=Path)
    p.add_argument("labels", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--origin", type=int, nargs=3, required=True)
    p.add_argument("--size", type=int, nargs=3, default=(128, 128, 128))
    args = p.parse_args()
    if max(args.size) > 192 or min(args.size) < 8:
        p.error("Each dimension must be 8 to 192 voxels")
    ct, lab = level_zero(args.ct), level_zero(args.labels)
    if ct.shape != lab.shape:
        raise ValueError("Shapes differ. Check registration and scale.")
    sl = bounds(ct.shape, args.origin, args.size)
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out/"ct.tif", ct[sl])
    save(args.out/"labels.tif", lab[sl])
    (args.out/"origin.json").write_text(json.dumps(
        dict(origin_zyx=args.origin, size=args.size, original_shape=ct.shape), indent=2))


if __name__ == "__main__":
    main()

