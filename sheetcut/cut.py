"""Verify the proposed boundaries and make 26-connected foreground cuts."""
from itertools import product

import numpy as np
from scipy import ndimage as ndi, sparse

from .forest import FULL, forest, grow, intervals


def contacts(ids):
    """Return foreground edges crossing instance boundaries, low ID first."""
    indices = np.arange(ids.size, dtype=np.int32).reshape(ids.shape)
    edges = []
    for step in list(product((-1, 0, 1), repeat=3))[14:]:
        a = tuple(slice(max(-d, 0), min(n-d, n)) for n, d in zip(ids.shape, step))
        b = tuple(slice(max(d, 0), min(n+d, n)) for n, d in zip(ids.shape, step))
        x, y = ids[a], ids[b]
        use = (x != y) & (x > 0) & (y > 0)
        if use.any():
            ends = np.stack([indices[a][use], indices[b][use]])
            flip = x[use] > y[use]
            ends[:, flip] = ends[::-1, flip]
            edges.append(ends)
    if not edges:
        return
    i, j = np.concatenate(edges, axis=1)
    key = ids.ravel()[i].astype(np.int64)*(int(ids.max())+1) + ids.ravel()[j]
    order = np.argsort(key, kind="stable")
    key = key[order]
    for sub in np.split(order, 1+np.flatnonzero(key[:-1] != key[1:])):
        yield int(ids.flat[i[sub[0]]]), int(ids.flat[j[sub[0]]]), i[sub], j[sub]


def evidence(ct, labels, runs, ids):
    """Count co-visible layer pairs with a CT trough on the intervening ray."""
    rays = runs.columns
    a = np.flatnonzero(rays[1:] == rays[:-1])
    b = a+1
    coords = tuple(np.rint(runs.xyz.T).astype(np.intp))
    center = ids[coords]
    low, high = np.minimum(center[a], center[b]), np.maximum(center[a], center[b])
    start, end = runs.end[a], runs.start[b]
    dist = ((runs.xyz[b, runs.axis] - runs.xyz[a, runs.axis]) *
            np.minimum(runs.cosine[a], runs.cosine[b]))
    ok = (low != high) & (dist >= 4) & (dist <= 24) & (end-start <= 30)
    # Reject rays crossing an unknown interval. Check every gap voxel.
    unknown = (labels == 2).swapaxes(runs.axis, 2)
    shape = (-1, unknown.shape[2])
    prefix = np.cumsum(unknown.reshape(shape), axis=1, dtype=np.int32)
    ok &= prefix[rays[a], start] == prefix[rays[a], end]
    if not ok.any():
        return {}
    ia, ib, r = a[ok], b[ok], rays[a[ok]]
    # Use a small buffer around the two foreground runs, since recto targets
    # can be offset from CT peaks. Require an intervening intensity dip.
    near = np.maximum(runs.start[ia]-2, runs.end[ia]-6)
    far = np.minimum(runs.end[ib]+2, runs.start[ib]+6)
    ct_rows = ndi.gaussian_filter(ct.astype(np.float32), .8).swapaxes(
        runs.axis, 2).reshape(shape)
    valley = np.full(len(ia), np.inf)
    p, q = np.zeros(len(ia)), np.zeros(len(ia))
    for k in range(1, int(np.max(end[ok]-start[ok]))):
        pos = start[ok]+k
        valley = np.minimum(valley, np.where(pos < end[ok],
                            ct_rows[r, pos.clip(max=ct_rows.shape[1]-1)], np.inf))
    for k in range(7):
        l, h = start[ok]-k, end[ok]+k
        p = np.maximum(p, np.where(l >= near, ct_rows[r, l.clip(min=0)], 0))
        q = np.maximum(q, np.where(h <= far, ct_rows[r, h.clip(max=ct_rows.shape[1]-1)], 0))
    contrast = np.diff(np.percentile(ct, [10, 90]))[0]
    vote = (np.minimum(p, q) - valley >= max(10, .15 * contrast))
    base = int(ids.max())+1
    key = low[ok].astype(np.int64)*base+high[ok]
    keys, ix, counts = np.unique(key, return_inverse=True, return_counts=True)
    counts_ok = np.bincount(ix, weights=vote)
    return {divmod(int(k), base): (int(n), int(v))
            for k, n, v in zip(keys, counts, counts_ok)}


def cover(i, j, price):
    """Exact minimum-weight bipartite vertex cover for one instance pair."""
    a, x = np.unique(i, return_inverse=True)
    b, y = np.unique(j, return_inverse=True)
    n = len(a) + len(b)
    source, sink = n, n+1
    left, right = price[a], price[b]
    inf = 1 + int(left.sum() + right.sum())
    if inf >= 2**31:
        raise ValueError("Interface too large for int32 capacities")
    rows = np.r_[np.full(len(a), source), len(a)+np.arange(len(b)), x]
    cols = np.r_[np.arange(len(a)), np.full(len(b), sink), len(a)+y]
    capacity = np.r_[left, right, np.full(len(x), inf)].astype(np.int32)
    graph = sparse.csr_matrix((capacity, (rows, cols)), shape=(n+2, n+2))
    residual = graph - sparse.csgraph.maximum_flow(graph, source, sink).flow
    residual.eliminate_zeros()
    reachable = np.zeros(n+2, bool)
    reachable[sparse.csgraph.breadth_first_order(
        residual, source, directed=True, return_predecessors=False)] = True
    return np.r_[a[~reachable[:len(a)]], b[reachable[len(a):n]]]


def _accept(ids, pairs, votes, bypass_ct):
    # Refusing a cut unites the corresponding regions. Recompute contacts
    # after all unions, so a refused boundary cannot leak through a third ID.
    parent = np.arange(int(ids.max())+1)
    log = []
    for a, b, i, j in pairs:
        n, v = votes.get((a, b), (0, 0))
        accept = n >= 40 and (bypass_ct or (v >= 20 and v >= .20*n))
        if not accept:
            parent[parent == parent[b]] = parent[a]
        log.append(dict(pair=[a, b], edges=len(i), rays=n, troughs=v,
                        passed=bool(accept)))
    for row in log:
        a, b = row["pair"]
        row["kept"] = bool(parent[a] != parent[b])
    return parent[ids].astype(np.int32), log


def propose(ct, labels, *, geometry_only=False, cost="ct"):
    """Return (instance IDs, proposed 1→0 boolean mask, diagnostic report).

    Inputs are same-grid uint8 arrays in ZYX, intended for 48–128 voxel
    local boxes. All comparisons are local. No changes to either input.
    """
    if ct.ndim != 3 or ct.shape != labels.shape or min(ct.shape) < 8:
        raise ValueError("Expected matched 3-D arrays, axes >=8")
    if max(ct.shape) > 192:
        raise ValueError("Use a local box at most 192 voxels on each axis")
    if ct.dtype != np.uint8 or labels.dtype != np.uint8 or labels.max() > 2:
        raise ValueError("Expected uint8 CT and uint8 labels in {0,1,2}")
    if cost not in ("unit", "ct"):
        raise ValueError("cost must be unit or ct")
    fg = labels == 1
    if not fg.any():
        return np.zeros_like(ct, np.int32), fg, dict(axis=None, pairs=[], removed=0, rolled_back=0)
    runs = intervals(labels)
    min_columns = max(64, round(.035 * np.prod(runs.index.shape[:2])))
    ids = grow(labels, forest(runs, min_columns))
    pairs = list(contacts(ids))
    votes = evidence(ct, labels, runs, ids) if pairs else {}
    ids, log = _accept(ids, pairs, votes, geometry_only)
    mask = np.zeros_like(fg)
    price = np.ones(ct.size, np.int32)
    if cost == "ct" and not geometry_only:
        price += np.maximum(0, ct.ravel().astype(np.int32) - 75)//8
    for a, b, i, j in contacts(ids):
        mask.flat[cover(i, j, price)] = True
    # Roll back the entire original component if the proposed binary seam
    # would remove or detach over 8% of any of its resulting instances.
    rollback = []
    if mask.any():
        raw = ndi.label(fg, FULL)[0]
        binary, count = ndi.label(fg & ~mask, FULL)
        if count == 0:
            rollback = np.unique(raw[fg])
        else:
            sizes = np.bincount(ids[fg])
            keep = np.zeros_like(sizes)
            remaining = np.bincount(binary.ravel())
            owner = np.zeros(count+1, np.int32)
            owner[binary[fg]] = ids[fg]
            np.maximum.at(keep, owner[1:], remaining[1:])
            weak = keep < .92 * sizes
            rollback = np.unique(raw[weak[ids]])
        if len(rollback):
            mask[np.isin(raw, rollback)] = False
    if (mask & ~fg).any() or not np.array_equal(ids > 0, fg):
        raise RuntimeError("Foreground invariant failed")
    return ids, mask, dict(axis=runs.axis, pairs=log, removed=int(mask.sum()),
                          rolled_back=len(rollback))

