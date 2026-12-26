"""Export one local seeded pick and its status to a fresh OME-Zarr 0.4 image."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import tifffile
import zarr

from .__main__ import digest
from .extend import bounds
from .extract import select
from .roi import level_zero


STATUS = ("unselected", "selected exterior (provisional)", "selected local", "unknown")


def pick(labels, seed, grown=None, validity=None):
    """Clip before flooding. Unknown includes foreground with no grown assignment."""
    if labels.ndim != 3 or labels.dtype != np.uint8 or labels.max() > 2:
        raise ValueError("Expected 3D uint8 0/1/2 labels")
    sources = {"labels": digest(labels)}
    unknown = labels == 2
    if validity is not None:
        if validity.shape != labels.shape or validity.dtype != np.uint8 or validity.max() > 1:
            raise ValueError("Validity must be matching uint8 0/1")
        sources["validity"] = digest(validity)
        unknown |= validity == 0
    if grown is None:
        ids = labels.copy()
    else:
        instances, support = grown
        if (instances.shape != labels.shape or instances.dtype.kind not in "ui"
                or instances.min() < 0 or support.shape != labels.shape
                or support.dtype != np.uint8 or support.max() > 2
                or not np.array_equal(instances > 0, support > 0)
                or np.any((support > 0) & (labels != 1))):
            raise ValueError("Inconsistent grown IDs, support or context")
        sources.update(instances=digest(instances), support=digest(support))
        unknown |= (labels == 1) & (support == 0)
        ids = instances.copy()
    ids[unknown] = 0
    chosen = select(ids, seed, instances=grown is not None)
    status = np.zeros_like(labels)
    status[unknown] = 3
    status[chosen] = 2 if grown is None else support[chosen]
    return chosen.astype(np.uint8), status, sources


def write_roi(out, selected, status, provenance, scale, offset):
    origin = provenance["origin_zyx"]
    translation = [x*s + b for x, s, b in zip(origin, scale, offset)]
    if min(scale) <= 0 or not all(map(math.isfinite, [*scale, *translation])):
        raise ValueError("Require positive finite voxel size and finite translation")
    transforms = [dict(type="scale", scale=scale),
                  dict(type="translation", translation=translation)]
    axes = [dict(name=a, type="space", unit="micrometer") for a in "zyx"]

    def image(group, name, voxels, fill):
        group.create_array("0", data=voxels, fill_value=fill, compressors=None,
                           chunks=tuple(min(s, 64) for s in voxels.shape),
                           chunk_key_encoding=dict(name="v2", separator="/"))
        group.attrs["multiscales"] = [dict(
            version="0.4", name=name, axes=axes,
            datasets=[dict(path="0", coordinateTransformations=transforms)])]

    if any((parent / key).exists() for parent in out.resolve().parents
           for key in (".zgroup", ".zarray", "zarr.json")):
        raise ValueError("Choose an output outside existing Zarr stores")
    out.mkdir(parents=True, exist_ok=False)
    root = zarr.open_group(str(out), mode="w-", zarr_format=2)
    image(root, "selection", selected, 0)
    labels = root.create_group("labels")
    labels.attrs["labels"] = ["status"]
    layer = labels.create_group("status")
    image(layer, "status", status, 3)
    layer.attrs["image-label"] = {
        "version": "0.4", "source": {"image": "../../"},
        "colors": [{"label-value": k, "rgba": color} for k, color in enumerate(
            [[0, 0, 0, 0], [255, 170, 0, 200], [0, 190, 255, 200], [140, 140, 140, 100]])],
        "properties": [{"label-value": k, "class": name} for k, name in enumerate(STATUS)]}
    for path, data in ((out, selected), (out/"labels/status", status)):
        if not np.array_equal(level_zero(path)[:], data):
            raise IOError("Failed OME-Zarr readback")
    # This attribute is written last. Its absence identifies an incomplete export.
    root.attrs["sheetcut"] = dict(provenance, schema=1, connectivity=26,
                                  volume_offset_um_zyx=offset, shape_zyx=list(selected.shape),
                                  selection_digest=digest(selected), status_digest=digest(status))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("labels", type=Path, help="Candidate TIFF, or context TIFF for --grown")
    p.add_argument("out", type=Path)
    p.add_argument("seed", type=int, nargs=3, help="Local voxel ZYX")
    p.add_argument("--grown", type=Path, help="Directory from sheetcut.extend")
    p.add_argument("--validity", type=Path, help="Optional uint8 TIFF with 1 for usable voxels")
    g = p.add_mutually_exclusive_group(required=True)
    g.add_argument("--origin", type=int, nargs=3, help="ROI start in source ZYX voxels")
    g.add_argument("--origin-json", type=Path, help="Matching origin.json from sheetcut.roi")
    p.add_argument("--voxel-um", type=float, nargs=3, required=True, help="ZYX voxel pitch")
    p.add_argument("--offset-um", type=float, nargs=3, default=[0., 0., 0.],
                   help="Physical position of source voxel (0,0,0) in micrometers ZYX")
    args = p.parse_args()

    def read(path):
        return tifffile.imread(path, maxworkers=1)

    labels = read(args.labels)
    origin = args.origin
    if args.origin_json:
        info = json.loads(args.origin_json.read_text())
        origin = info["origin_zyx"]
        if info["size"] != list(labels.shape):
            p.error("ROI shape differs from origin.json")
        bounds(info["original_shape"], origin, labels.shape)
    if len(origin) != 3 or any(type(x) is not int or x < 0 for x in origin):
        p.error("Expected nonnegative integer ZYX origin")
    grown = None
    if args.grown:
        if args.grown.resolve() in args.out.resolve().parents:
            p.error("Choose an output outside the growth directory")
        grown = read(args.grown/"instances.tif"), read(args.grown/"support.tif")
    validity = read(args.validity) if args.validity else None
    chosen, status, sources = pick(labels, args.seed, grown, validity)
    meta = dict(origin_zyx=origin, seed_local_zyx=args.seed,
                seed_global_zyx=[a+b for a, b in zip(origin, args.seed)],
                mode="grown" if grown is not None else "foreground", input_digests=sources)
    write_roi(args.out, chosen, status, meta, args.voxel_um, args.offset_um)
    print(f"{chosen.sum()} selected voxels. Keep labels/status for unknowns and provenance.")


if __name__ == "__main__":
    main()
