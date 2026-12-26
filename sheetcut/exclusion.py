"""Preview the local foreground at a kept point, excluding a second point."""

import argparse
from hashlib import sha256
import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed
import tifffile

from sheetcut.__main__ import digest, patch, save
from sheetcut.forest import FULL


def _integer_triplet(value):
    return isinstance(value, list) and len(value) == 3 and all(
        type(x) is int and x >= 0 for x in value)


def _number(value):
    return type(value) in (int, float) and math.isfinite(value)


def marked_voxels(document, group, wanted_id, other_id, roi, shape):
    """Read two differently numbered points on the very same voxel grid.

    This accepts only a pair in one version-1 collection and a matching
    sheetcut.roi origin file. No inference of scan identity or grid scale.
    """
    if not isinstance(document, dict) or document.get("vc_pointcollections_json_version") != "1":
        raise ValueError("Expected a version-1 VC point collection")
    try:
        collection = document["collections"][group]
        pair = [collection["points"][i] for i in (wanted_id, other_id)]
        xyz = [p["p"] for p in pair]
        numbers = [p["wind_a"] for p in pair]
        origin, size, extent = (roi[k] for k in ("origin_zyx", "size", "original_shape"))
    except (KeyError, TypeError) as exc:
        raise ValueError("Missing collection, marked points, wind_a or ROI origin") from exc
    if not all(_integer_triplet(t) for t in (origin, size, extent)) or tuple(size) != tuple(shape):
        raise ValueError("Origin metadata does not match the label array")
    if any(n <= 0 or o + n > m for o, n, m in zip(origin, size, extent)):
        raise ValueError("ROI outside source grid")
    if not all(_number(v) and float(v).is_integer() for v in numbers) or numbers[0] == numbers[1]:
        raise ValueError("Require two distinct integer wind_a annotations in one collection")
    if not all(isinstance(t, list) and len(t) == 3 and all(_number(x) for x in t) for t in xyz):
        raise ValueError("Expected two finite XYZ triples")
    local = []
    for point in xyz:
        voxel = [round(c) - o for c, o in zip(reversed(point), origin)]
        if any(i < 0 or i >= n for i, n in zip(voxel, size)):
            raise ValueError("Rounded point outside the original ROI")
        local.append(voxel)
    if local[0] == local[1]:
        raise ValueError("Both points round to the same voxel")
    return local


def route(raw_pair, cut_pair):
    """Return a decision from component values at two marked voxels."""
    if min(raw_pair) < 1:
        raise ValueError("Both marked points must be foreground")
    if raw_pair[0] != raw_pair[1]:
        return "already_separate"
    if min(cut_pair) > 0 and cut_pair[0] != cut_pair[1]:
        return "cut"
    return "unresolved"


def compete(region, keep, exclude, elevation=None):
    """Two-marker watershed on the original selection, in local ZYX order."""
    if not region[keep] or not region[exclude] or keep == exclude:
        raise ValueError("Mark two distinct points inside the original selection")
    markers = np.zeros(region.shape, np.int32)
    markers[keep], markers[exclude] = 1, 2
    if elevation is None:
        elevation = np.zeros(region.shape, np.uint8)
    return watershed(elevation, markers, mask=region, connectivity=3) == 1


def preview(labels, delta, keep, exclude, fallback=False):
    """Return (status, selection) without changing the source or proposal.

    An unresolved proposal returns None unless a provisional partition was
    explicitly requested. The optional watershed uses the original mask.
    """
    if labels.ndim != 3 or labels.dtype != np.uint8 or not labels.size or labels.max() > 2:
        raise ValueError("Expected a nonempty ZYX uint8 label volume with values 0/1/2")
    keep, exclude = tuple(keep), tuple(exclude)
    for point in (keep, exclude):
        if len(point) != 3 or any(isinstance(i, (bool, np.bool_)) or
                                  not isinstance(i, (int, np.integer)) or i < 0 or i >= n
                                  for i, n in zip(point, labels.shape)):
            raise ValueError("Expected three integer ZYX coordinates inside the box")
        if labels[point] != 1:
            raise ValueError("Both marked points must be foreground")
    if keep == exclude:
        raise ValueError("Marked points must be distinct")
    candidate = patch(labels, delta)
    raw = ndi.label(labels == 1, FULL)[0]
    cut = ndi.label(candidate == 1, FULL)[0]
    status = route((raw[keep], raw[exclude]), (cut[keep], cut[exclude]))
    if status == "unresolved" and not fallback:
        return status, None
    if status == "already_separate":
        selected = raw == raw[keep]
    elif status == "cut":
        selected = cut == cut[keep]
    else:
        selected = compete(raw == raw[keep], keep, exclude)
        status = "provisional_watershed"
    if not selected[keep] or selected[exclude] or np.any(selected & (labels != 1)):
        raise RuntimeError("Invalid local selection")
    return status, selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("labels", type=Path)
    parser.add_argument("delta", type=Path, help="Verified proposal changes.npz")
    parser.add_argument("out", type=Path, help="New directory")
    parser.add_argument("--keep", type=int, nargs=3, metavar="ZYX")
    parser.add_argument("--exclude", type=int, nargs=3, metavar="ZYX")
    parser.add_argument("--from-vc", nargs=4, metavar=("FILE", "GROUP", "KEEP_ID", "EXCLUDE_ID"),
                        help="Read two numbered points from one collection on the same voxel grid")
    parser.add_argument("--origin-json", type=Path,
                        help="Matching sheetcut.roi origin.json, required for --from-vc")
    parser.add_argument("--watershed", action="store_true",
                        help="Allow provisional two-point watershed on unresolved queries")
    args = parser.parse_args()
    labels = tifffile.imread(args.labels, maxworkers=1)
    provenance = None
    if args.from_vc:
        if args.keep or args.exclude or not args.origin_json:
            parser.error("--from-vc requires --origin-json in place of local points")
        filename, group, a, b = args.from_vc
        content, metadata = Path(filename).read_bytes(), args.origin_json.read_bytes()
        args.keep, args.exclude = marked_voxels(json.loads(content), group, a, b,
                                               json.loads(metadata), labels.shape)
        provenance = dict(collection=group, point_ids=[a, b], file_sha256=sha256(content).hexdigest(),
                          roi_sha256=sha256(metadata).hexdigest(), rounding="nearest, ties to even",
                          assumption="Same voxel frame as source, no scale or rotation applied")
    elif not args.keep or not args.exclude or args.origin_json:
        parser.error("Provide --keep and --exclude or --from-vc and --origin-json")
    with np.load(args.delta, allow_pickle=False) as delta:
        status, selected = preview(labels, delta, args.keep, args.exclude, args.watershed)
        report = dict(schema=1, order="ZYX", shape=labels.shape, source=digest(labels),
                      proposed_result=str(delta["result"]), keep=args.keep, exclude=args.exclude,
                      status=status, allowed_watershed=args.watershed, selection=None,
                      point_source=provenance,
                      scope="Local review only. Both points must be on different windings.")
    args.out.mkdir(parents=True, exist_ok=False)
    if selected is not None:
        mask = selected.astype(np.uint8)
        save(args.out/"selection.tif", mask)
        report.update(selection=digest(mask), voxels=int(mask.sum()))
    (args.out/"decision.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"{status}. " + ("Inspect selection.tif" if selected is not None
                            else "Neither point was discarded. No selection was written."))


if __name__ == "__main__":
    main()
