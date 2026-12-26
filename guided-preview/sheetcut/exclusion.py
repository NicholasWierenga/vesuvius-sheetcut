"""Convert same-grid VC point pairs from global XYZ to local ZYX."""

import math


def _integer_triplet(value):
    return isinstance(value, list) and len(value) == 3 and all(
        type(x) is int and x >= 0 for x in value)


def _number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def marked_voxels(document, group, wanted_id, other_id, roi, shape):
    """Read two distinct wind_a marks from one version-1 VC collection.

    Round each global coordinate to the nearest integer, breaking ties to
    even, then subtract the ROI origin. These checks cannot establish that
    two otherwise identical grids describe the same scan or physical scale.
    """
    if not isinstance(document, dict) or document.get("vc_pointcollections_json_version") != "1":
        raise ValueError("Expected a version-1 VC point collection")
    try:
        points = document["collections"][group]["points"]
        pair = [points[i] for i in (wanted_id, other_id)]
        xyz = [p["p"] for p in pair]
        numbers = [p["wind_a"] for p in pair]
        origin, size, extent = (roi[k] for k in ("origin_zyx", "size", "original_shape"))
    except (KeyError, TypeError, IndexError) as exc:
        raise ValueError("Missing collection, marked points, wind_a or ROI origin") from exc
    if not all(_integer_triplet(t) for t in (origin, size, extent)) or tuple(size) != tuple(shape):
        raise ValueError("Origin metadata does not match the label array")
    if any(n <= 0 or o + n > m for o, n, m in zip(origin, size, extent)):
        raise ValueError("ROI outside source grid")
    if not all(_number(v) and (type(v) is int or v.is_integer()) for v in numbers) or numbers[0] == numbers[1]:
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

