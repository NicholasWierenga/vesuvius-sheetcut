"""Split a local foreground into non-overlapping stacks of ray intervals."""
from dataclasses import dataclass

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed

FULL = np.ones((3, 3, 3), bool)


def _tensor(data):
    # Average gradient outer products at the scale of one sheet pitch.
    g = np.gradient(ndi.gaussian_filter(data.astype(np.float32), 1.0))
    m = np.stack([ndi.gaussian_filter(g[i] * g[j], 4)[::3, ::3, ::3]
                  for i in range(3) for j in range(i+1)], axis=-1)
    m /= m[..., [0, 2, 5]].sum(-1, keepdims=True) + 1e-6
    return m[..., [[0, 1, 3], [1, 2, 4], [3, 4, 5]]]


def _directions(foreground):
    tensor = _tensor(foreground)
    # The sign convention avoids antipodal cancellation in interpolation.
    avg = np.linalg.eigh(tensor.mean((0, 1, 2)))[1][:, -1]
    axis = int(np.argmax(abs(avg)))
    n = np.linalg.eigh(tensor)[1][..., -1]
    n *= np.where(n[..., axis:axis+1] >= 0, 1, -1)
    return axis, n


@dataclass
class Runs:
    axis: int
    columns: np.ndarray
    start: np.ndarray
    end: np.ndarray
    xyz: np.ndarray  # array coordinates, i.e. ZYX
    normals: np.ndarray
    index: np.ndarray  # run index + 1, zero in background, ray axis last

    @property
    def cosine(self):
        return self.normals[:, self.axis]

    def links(self):
        # Enumerate 8-neighbour ray pairs whose intervals overlap in depth.
        a = self.index
        h, w, _ = a.shape
        for dx, dy in ((1, 0), (0, 1), (1, 1), (1, -1)):
            first = a[:h-dx, max(-dy, 0):min(w-dy, w)]
            second = a[dx:, max(0, dy):min(w+dy, w)]
            active = (first > 0) & (second > 0)
            src, dst = first[active], second[active]
            if src.size:
                distinct = np.r_[True, (src[1:] != src[:-1]) | (dst[1:] != dst[:-1])]
                yield src[distinct] - 1, dst[distinct] - 1


def intervals(labels):
    fg = labels == 1
    axis, field = _directions(fg)
    b = fg.swapaxes(axis, 2)
    first, last = b.copy(), b.copy()
    first[..., 1:] &= ~b[..., :-1]
    last[..., :-1] &= ~b[..., 1:]
    x, y, start = np.where(first)
    end = np.where(last)[2]
    runs = np.cumsum(first, dtype=np.int32).reshape(b.shape) * b
    points = np.column_stack((x, y, (start + end) * 0.5))
    points[:, [axis, 2]] = points[:, [2, axis]]
    n = np.stack([ndi.map_coordinates(f, points.T/3, order=1, mode="nearest")
                  for f in np.moveaxis(field, -1, 0)], axis=1)
    n /= np.linalg.norm(n, axis=1, keepdims=True).clip(.001)
    return Runs(axis, x*b.shape[1] + y, start, end, points, n, runs)


def forest(runs, min_columns):
    """Kruskal-like marker construction with a hard one-run-per-ray invariant."""
    thick = (runs.end - runs.start + 1) * runs.cosine
    trusted = (runs.cosine >= 0.4) & (thick <= 4.5)
    edges = list(runs.links())
    if not edges:
        return np.zeros_like(runs.index).swapaxes(2, runs.axis)
    i, j = (np.concatenate(pairs) for pairs in zip(*edges))
    delta = runs.xyz[i] - runs.xyz[j]
    mid = .5 * (runs.normals[i] + runs.normals[j])
    error = abs(np.einsum("ij,ij->i", delta, mid))
    allow = np.flatnonzero(trusted[i] & trusted[j] & (error < 1.4))
    cost = error + .3 * abs(thick[i]-thick[j]) + .3 * np.maximum(thick[i], thick[j])
    order = allow[np.argsort(cost[allow], kind="stable")]

    parent = list(range(len(thick)))
    columns = [{int(c)} for c in runs.columns]

    def find(x):
        while x != parent[x]:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in zip(i[order].tolist(), j[order].tolist()):
        x, y = find(a), find(b)
        if x == y:
            continue
        if len(columns[x]) < len(columns[y]):
            x, y = y, x
        if columns[x].isdisjoint(columns[y]):
            columns[x].update(columns[y])
            columns[y] = None
            parent[y] = x

    # Grow from the reliable, wide-area intervals into contact zones.
    lookup = np.zeros(len(parent)+1, np.int32)
    for a in range(len(parent)):
        root = find(a)
        if len(columns[root]) >= min_columns:
            lookup[a+1] = root+1
    return lookup[runs.index].swapaxes(2, runs.axis)


def grow(labels, seeds):
    fg = labels == 1
    if not seeds.any():
        return ndi.label(fg, FULL)[0]
    # Compress to dense IDs before growing. No cost difference within a basin.
    ids = np.unique(seeds)
    seeds = np.searchsorted(ids, seeds).astype(np.int32) + int(ids[0] != 0)
    assigned = watershed(np.zeros_like(labels), seeds, mask=fg, connectivity=3)
    rest = fg & (assigned == 0)
    if rest.any():
        assigned[rest] = ndi.label(rest, FULL)[0][rest] + assigned.max()
    return assigned.astype(np.int32)

