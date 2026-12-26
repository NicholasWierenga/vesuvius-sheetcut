"""Read a wanted pair and an exclusion from one VC point collection."""

from sheetcut.exclusion import marked_voxels as _read_pair


def marked_voxels(document, group, keep_id, protect_id, exclude_id, roi, shape):
    """Return local ZYX voxels in keep, protect, exclude order.

    The two wanted marks must have the same integer wind_a annotation.
    The excluded mark must have a different integer annotation. Both pairs
    use the same collection, voxel grid, origin and rounding convention.
    """
    keep, exclude = _read_pair(document, group, keep_id, exclude_id, roi, shape)
    protect, _ = _read_pair(document, group, protect_id, exclude_id, roi, shape)
    points = document["collections"][group]["points"]
    if points[keep_id]["wind_a"] != points[protect_id]["wind_a"]:
        raise ValueError("Both wanted marks must have the same wind_a")
    if keep == protect:
        raise ValueError("Wanted marks round to the same voxel")
    return keep, protect, exclude

