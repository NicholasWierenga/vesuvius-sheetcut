"""Crop registered local level-0 CT and labels for a guided preview.

All coordinates are ZYX. Missing axes are assumed ZYX. Supply the physical
frame explicitly: no registration, resampling or transform inference is done.
Declared OME scale and translation are checked against the supplied frame.
Transform values without axis units are compared as micrometers.
"""
import argparse
import math
from pathlib import Path

from numcodecs import blosc
import numpy as np
import zarr

from sheetcut.__main__ import digest, save
from sheetcut.extend import bounds
from viewer.polish import review


def _triple(values, name):
    if (not isinstance(values, (tuple, list)) or len(values) != 3 or
            any(type(x) not in (float, int) or not math.isfinite(x) for x in values)):
        raise ValueError(f"Expected three finite values for {name}")
    return np.asarray(values, dtype=float)


def _check_transform(image, dataset, pitch, offset):
    axes = image.get("axes", list("zyx"))
    axes = [dict(name=a) if isinstance(a, str) else a for a in axes]
    if (any(not isinstance(a, dict) or a.get("type", "space") != "space" for a in axes)
            or [a.get("name") for a in axes] != list("zyx")):
        raise ValueError("Expected three spatial ZYX axes")
    units = {None: 1., "micrometer": 1., "um": 1., "millimeter": 1000.,
             "nanometer": .001, "meter": 1e6}
    try:
        factor = np.array([units[a.get("unit")] for a in axes])
    except KeyError as exc:
        raise ValueError("Unsupported OME spatial unit") from exc

    # OME applies dataset transforms first, then the shared image transforms.
    scale = np.ones(3)
    shift = np.zeros(3)
    seen = set()
    for item in (dataset, image):
        for transform in item.get("coordinateTransformations", []):
            kind = transform.get("type")
            if kind == "identity":
                continue
            if kind not in ("scale", "translation"):
                raise ValueError("Only axis-aligned OME scale and translation are supported")
            value = _triple(transform.get(kind), kind)
            if kind == "scale":
                if np.any(value <= 0):
                    raise ValueError("Expected positive OME scale")
                scale *= value
                shift *= value
            else:
                shift += value
            seen.add(kind)
    for name, actual, expected in (("scale", scale, pitch), ("translation", shift, offset)):
        if name in seen and not np.allclose(actual*factor, expected, rtol=1e-9, atol=1e-9):
            raise ValueError(f"OME {name} conflicts with supplied voxel pitch or offset")


def _level_zero(path, pitch, offset):
    if not path.is_dir():
        raise ValueError(f"Expected a local Zarr directory at {path}")
    root = zarr.open(path, mode="r")
    array = root
    if not isinstance(root, zarr.Array):
        attrs = dict(root.attrs)
        images = attrs.get("multiscales", attrs.get("ome", {}).get("multiscales"))
        key = "0"
        if images is not None:
            if len(images) != 1 or not images[0].get("datasets"):
                raise ValueError("Expected a single multiscale image with a level-0 dataset")
            image = images[0]
            first = image["datasets"][0]
            key = first.get("path")
            if (not isinstance(key, str) or ":" in key or "\\" in key
                    or any(part in ("", ".", "..") for part in key.split("/"))):
                raise ValueError("Expected a relative level-0 dataset path")
            _check_transform(image, first, pitch, offset)
        try:
            array = root[key]
        except KeyError as exc:
            raise ValueError(f"Missing level-0 dataset {key}") from exc
    if not isinstance(array, zarr.Array) or array.ndim != 3 or array.dtype != np.uint8:
        raise ValueError("Expected a 3D uint8 array")
    for axes in (array.attrs.get("_ARRAY_DIMENSIONS"), getattr(array.metadata, "dimension_names", None)):
        if axes is not None and list(axes) != list("zyx"):
            raise ValueError("Expected ZYX axes")
    return array


def prepare(ct_path, labels_path, out, origin, voxel_um, volume, size=(128, 128, 128),
            offset_um=(0., 0., 0.), margin=32, foreground=1):
    """Read a CT core and full label context. Write a new directory and return its frame."""
    ct_path, labels_path, out = map(Path, (ct_path, labels_path, out))
    review.guard(out, ct_path, labels_path)
    if not review.checked_point(origin):
        raise ValueError("Expected a nonnegative integer ZYX origin")
    if not review.checked_point(size) or min(size) < 8 or max(size) > 192:
        raise ValueError("Each core size must be 8 to 192 voxels")
    if type(margin) is not int or not 1 <= margin <= 64:
        raise ValueError("Margin must be an integer from 1 to 64")
    if type(foreground) is not int or foreground not in (1, 255):
        raise ValueError("Foreground must be 1 or 255")
    if not isinstance(volume, str) or not volume.strip():
        raise ValueError("Supply a nonempty source volume ID")
    pitch = _triple(voxel_um, "voxel size")
    offset = _triple(offset_um, "offset")
    if np.any(pitch <= 0):
        raise ValueError("Voxel sizes must be positive")

    blosc.set_nthreads(1)
    with zarr.config.set({"async.concurrency": 1, "threading.max_workers": 1}):
        source = _level_zero(ct_path, pitch, offset)
        labels = _level_zero(labels_path, pitch, offset)
        if source.shape != labels.shape:
            raise ValueError("CT and label shapes differ. Check registration.")
        original_shape = list(source.shape)
        core = bounds(source.shape, origin, size)
        start = [x - margin for x in origin]
        outer_size = [n + 2*margin for n in size]
        if any(i < 0 or i+n > s for i, n, s in zip(start, outer_size, labels.shape)):
            raise ValueError("The full label margin must fit on all six faces")
        outer = bounds(labels.shape, start, outer_size)
        ct = source[core]
        context = labels[outer]

    if foreground == 255:
        if not np.all((context == 0) | (context == 255)):
            raise ValueError("Expected binary 0/255 labels throughout the context")
        context = (context == 255).astype(np.uint8)
    elif context.max() > 2:
        raise ValueError("Expected labels 0/1/2 throughout the context, or use --foreground 255")
    lab = context[bounds(context.shape, (margin,)*3, size)].copy()
    frame = dict(schema=1, origin_zyx=list(origin), voxel_um_zyx=pitch.tolist(),
                 offset_um_zyx=offset.tolist(), volume=volume, ct=digest(ct),
                 normalized=digest(lab), shape=list(size))
    out.mkdir(parents=True, exist_ok=False)
    for name, array in (("ct", ct), ("labels", lab), ("context", context)):
        save(out/(name+".tif"), array)
    review.write_json(out/"origin.json", dict(original_shape=original_shape,
                                             origin_zyx=list(origin), size=list(size)))
    review.write_json(out/"frame.json", frame)
    return frame


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("ct_path", type=Path, metavar="CT_ZARR")
    p.add_argument("labels_path", type=Path, metavar="LAB_ZARR")
    p.add_argument("out", type=Path, metavar="NEWDIR")
    for flag, kind, default in (("origin", int, None), ("size", int, (128,)*3),
                                ("voxel-um", float, None), ("offset-um", float, (0.,)*3)):
        p.add_argument("--"+flag, type=kind, nargs=3, metavar=("Z", "Y", "X"),
                       default=default, required=default is None)
    p.add_argument("--volume", required=True, help="Source volume ID for the local frame")
    p.add_argument("--margin", type=int, default=32, help="Label margin on every side, 1 to 64")
    p.add_argument("--foreground", type=int, choices=(1, 255), default=1)
    args = p.parse_args(argv)
    prepare(**vars(args))
    print(f"Prepared {args.out}. Use --core-start {args.margin} {args.margin} {args.margin} with context.tif.")


if __name__ == "__main__":
    main()
