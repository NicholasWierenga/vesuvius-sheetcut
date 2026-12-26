"""Reproduce the three-mark benchmark prompts from original foreground only.

The mesh supplies evaluation points. No proposed edit or method score is used
to select queries. All flat indices refer to the original ZYX box in C order.
"""
from functools import lru_cache
from hashlib import sha256
from pathlib import Path

import numpy as np
from scipy import ndimage as ndi
import tifffile


def name(case):
    """Return the block key used in the sampling hash."""
    return case["scroll"] + "-" + "-".join(map(str, case["index"]))


@lru_cache(maxsize=6)
def _mesh(root, scroll, winding):
    """Read level-zero vertex coordinates, keyed by cache, scroll and winding."""
    folder = root / scroll / "data"
    components = [
        tifffile.imread(folder / f"{scroll}_w{winding:03d}.{axis}.tif", maxworkers=1)
        for axis in "zyx"
    ]
    return np.stack(components, axis=-1)


def probe_sets(cache, case, foreground):
    """Map eligible windings to unique, unambiguous original foreground hits."""
    if foreground.shape != (128, 128, 128) or foreground.dtype != bool:
        raise ValueError("Expected a 128-cubed boolean foreground")
    root = Path(cache).resolve()
    origin = 128 * np.asarray(case["index"], dtype=np.int64)
    hits = {}
    for w in case["group"]:
        local = _mesh(root, case["scroll"], w) - origin
        # The two-voxel interior test precedes nearest-even rounding.
        interior = ((local >= 2) & (local < 126)).all(axis=-1)
        coords = np.rint(local[interior]).astype(np.intp)
        flat = np.unique(np.ravel_multi_index(coords.T, foreground.shape))
        hits[w] = flat[foreground.ravel()[flat]]

    # Exclude shared coordinates before the minimum-count test, including
    # collisions with a winding that later fails the eligibility threshold.
    probes = {}
    for w, current in hits.items():
        others = np.concatenate([pts for v, pts in hits.items() if v != w])
        unshared = np.setdiff1d(current, others)
        if unshared.size >= 5:
            probes[w] = unshared
    return probes


def _distance_squared(points, seed, shape):
    coords = np.stack(np.unravel_index(points, shape), axis=1)
    offset = coords - np.unravel_index(seed, shape)
    return (offset * offset).sum(axis=1)


def rows(case, probes, raw):
    """Return all eligible keep/protect/exclude queries and availability counts."""
    key = name(case)
    common = dict(scroll=case["scroll"], block=key)
    stats = dict(**common, probes=0, joined=0, eligible=0, sampled=0)
    queries = []
    if len(probes) < 2:
        return queries, stats

    components = raw.ravel()
    for w, own in probes.items():
        foreign = np.sort(np.concatenate([p for v, p in probes.items() if v != w]))
        available = []
        for keep in own:
            stats["probes"] += 1
            # Find the nearest foreign probe first. Do not substitute a
            # different one if the nearest lies in another component.
            exclude = foreign[np.argmin(_distance_squared(foreign, keep, raw.shape))]
            component = components[keep]
            if components[exclude] != component:
                continue
            stats["joined"] += 1
            joined = np.sort(own[components[own] == component])
            dist2 = _distance_squared(joined, keep, raw.shape)
            far = dist2 >= 32**2
            if not far.any():
                continue
            # Sorted flat indices give the lower C-order index on both ties.
            protect = joined[far][np.argmin(np.abs(np.sqrt(dist2[far]) - 64))]
            stats["eligible"] += 1
            available.append(dict(**common, winding=w, keep=int(keep),
                                  protect=int(protect), exclude=int(exclude), sampled=0))

        if available:
            def rank(query):
                text = f"{key},{query['keep']}"
                return sha256(text.encode("ascii")).digest()

            min(available, key=rank)["sampled"] = 1
            stats["sampled"] += 1
        queries.extend(available)
    return queries, stats


def prompts(cache, case, labels):
    """Return (queries, stats, probes, raw) for one original 128-cubed label box.

    cache contains a directory per scroll, each with a data subdirectory.
    labels uses foreground 1. probes contains sorted C-order integer indices.
    raw contains the original 26-connected component IDs in the 3D grid.
    """
    foreground = labels == 1
    probes = probe_sets(cache, case, foreground)
    raw = ndi.label(foreground, structure=np.ones((3, 3, 3), bool))[0]
    queries, stats = rows(case, probes, raw)
    return queries, stats, probes, raw
