"""Read one cached PHerc. 139 or 1447 benchmark box in ZYX order, offline."""
from itertools import product
from pathlib import Path

import numpy as np
from numcodecs import Blosc, blosc


def _key(prefix, index):
    return prefix + "." + "_".join(map(str, index))


def read_box(cache, case):
    """Return uint8 CT, binary core labels and binary labels with a 32-voxel rim.

    The plan indexes 128-cube raw CT chunks. The 192-cube M7 chunks are
    Blosc-compressed and store 0/255. Both returned masks use 0/1. The core
    is an independent copy of context[32:160, 32:160, 32:160].
    """
    scroll, index = case["scroll"], case["index"]
    if scroll not in ("PHerc0139", "PHerc1447"):
        raise ValueError("Unexpected benchmark scroll")
    if len(index) != 3 or any(type(i) is not int or i < 0 for i in index):
        raise ValueError("Expected three nonnegative CT chunk indices")

    root = Path(cache) / scroll
    core = tuple(128 * i for i in index)
    center = tuple(i // 192 for i in core)
    if any(i // 192 != (i + 127) // 192 for i in core):
        raise ValueError("Benchmark cores must fit in a single M7 chunk")
    ct = np.fromfile(root / "data" / _key("ct", index), dtype=np.uint8).reshape((128,) * 3)

    origin = tuple(i - 32 for i in core)
    context = np.empty((192,) * 3, dtype=np.uint8)
    blosc.set_nthreads(1)
    codec = Blosc()
    for tile in product(*(range(o // 192, (o + 191) // 192 + 1) for o in origin)):
        folder = "data" if tile == center else "halo"
        path = root / folder / _key("m7", tile)
        chunk = np.frombuffer(codec.decode(path.read_bytes()), np.uint8).reshape((192,) * 3)

        # Intersect the chunk and the requested window in global coordinates.
        start = tuple(192 * k for k in tile)
        lo = tuple(map(max, origin, start))
        hi = tuple(min(o, s) + 192 for o, s in zip(origin, start))
        src = tuple(slice(a - s, b - s) for a, b, s in zip(lo, hi, start))
        dst = tuple(slice(a - o, b - o) for a, b, o in zip(lo, hi, origin))
        patch = chunk[src]
        if not np.all((patch == 0) | (patch == 255)):
            raise ValueError(f"Expected 0/255 M7 values in {path.name}")
        context[dst] = patch == 255
    return ct, context[(slice(32, 160),) * 3].copy(), context
