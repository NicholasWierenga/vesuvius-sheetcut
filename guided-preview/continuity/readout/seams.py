"""Describe raw CT around proposed seams. This module never changes the decision."""
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial import cKDTree

_FULL = np.ones((3, 3, 3), bool)


def _nearest_other(coords, patch_id, count):
    """Exact voxel distances between separate patches, with one witness per patch.

    Any two different patch numbers differ in at least one bit. Searching across
    the two bit values for each position therefore covers every eligible pair.
    Never allocate a quadratic matrix over seam voxels.
    """
    nearest = np.zeros(count + 1, dtype=int)
    distance = np.full(count + 1, np.inf)
    for bit in range((int(count) - 1).bit_length()):
        side = ((patch_id - 1) & (1 << bit)) != 0
        for src, dst in ((side, ~side), (~side, side)):
            d, j = cKDTree(coords[dst]).query(coords[src], workers=1)
            a, b = patch_id[src], patch_id[dst][j]
            order = np.lexsort((b, d, a))
            first = order[np.r_[True, np.diff(a[order]) != 0]]
            use = first[d[first] < distance[a[first]]]
            nearest[a[use]] = b[use]
            distance[a[use]] = d[use]
    return nearest, distance


def seam_readout(ct, labels, deleted, *, seed=None):
    """Return a list of JSON-safe per-patch measurements in local ZYX coordinates.

    CT and labels are matched uint8 arrays. Labels are 0 background, 1 foreground,
    2 ignored. Deleted is a boolean subset of class 1. If supplied, seed is a
    local in-box point to use for ordering and focus. No seed label is required.

    Retained neighbors are unique immediate 26-neighbors of the entire patch,
    after all deletions, restricted to its original connected component.
    A missing comparison produces None, including for the warning. Distances
    use voxel centers and an isotropic voxel grid. Ties can pick any nearest
    patch. Coordinates, patch IDs and parent IDs are local to this input.
    """
    ct, labels, deleted = map(np.asarray, (ct, labels, deleted))
    if (ct.ndim != 3 or not ct.size or labels.shape != ct.shape or deleted.shape != ct.shape
            or ct.dtype != np.uint8 or labels.dtype != np.uint8 or labels.max() > 2
            or deleted.dtype != bool or np.any(deleted & (labels != 1))):
        raise ValueError("Expected ZYX uint8 CT, uint8 labels 0/1/2 and boolean class-1 deletions")
    if seed is not None:
        seed = np.asarray(seed, dtype=float)
        if (seed.shape != (3,) or not np.isfinite(seed).all()
                or np.any(seed < 0) or np.any(seed > np.array(ct.shape)-1)):
            raise ValueError("Expected an in-box ZYX seed")
    if not deleted.any():
        return []

    source = ndi.label(labels == 1, _FULL)[0]
    patches, count = ndi.label(deleted, _FULL)
    coords = np.argwhere(deleted)
    nearest, distances = _nearest_other(coords, patches[deleted], count)
    shape = np.array(ct.shape)
    rows = []
    for key, box in enumerate(ndi.find_objects(patches), 1):
        start = np.array([s.start for s in box])
        stop = np.array([s.stop for s in box])
        points = np.argwhere(patches[box] == key) + start
        parent = int(source[tuple(points[0])])
        region = tuple(slice(max(0, a-1), min(n, b+1)) for a, b, n in zip(start, stop, shape))
        local = patches[region] == key
        adjacent = ndi.binary_dilation(local, structure=_FULL, border_value=0) & ~local
        kept = adjacent & (source[region] == parent) & ~deleted[region]
        unknown = adjacent & (labels[region] == 2)
        inside, around = ct[region][local], ct[region][kept]
        a = float(np.median(inside))
        b = float(np.median(around)) if around.size else None
        reference = points.mean(0) if seed is None else seed
        d2 = np.sum((points - reference)**2, axis=1)
        i = int(np.argmin(d2))
        rows.append(dict(
            patch=key, parent=parent, focus_zyx=points[i].tolist(),
            seed_distance=None if seed is None else float(np.sqrt(d2[i])),
            nearest_patch=int(nearest[key]) or None,
            nearest_distance=float(distances[key]) if nearest[key] else None,
            n_deleted=int(inside.size), n_retained=int(around.size),
            n_ignored=int(unknown.sum()), at_boundary=bool((start == 0).any() or (stop == shape).any()),
            median_deleted=a, median_retained=b,
            delta_ct=None if b is None else a - b,
            warning=None if b is None else a >= b,
        ))
    if seed is not None:
        rows.sort(key=lambda row: (row["seed_distance"], row["patch"]))
    return rows
