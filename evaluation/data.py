"""Minimum public PHerc. 139 inputs. No credentials, models, or full volumes."""
from collections import Counter
from hashlib import sha256
from pathlib import Path
import time

from numcodecs import Blosc
import numpy as np
import requests
import tifffile

BASE = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0139/"
CT = BASE + "volumes/20250728140407-9.362um-1.2m-113keV-masked.zarr/0/"
M7 = BASE + ("representations/predictions/surfaces/"
             "20250728140407-surface-20260413222639-surface-m7-L0-th0.2.zarr/0/")
GROUPS = ((25, 26, 27), (28, 29, 30), (40, 41, 42), (43, 44, 45),
          (54, 55, 56), (57, 58, 59))
SEGMENTS = {int(s[16:19]): s for s in """
20250108000000-w025_2025010863
20250108000001-w026_2025010854
20250108000002-w027_2025010845
20250108000003-w028_2025010836
20250108000004-w029_2025010827
20250108000005-w030_2025010818
20260317000000-w035_2026031718
20260316000000-w036_2026031607
20260310000000-w037_2026031015
20250831000000-w040_2025083102
20260108000000-w041_2026010816
20260206000000-w042_2026020613
20260112000000-w043_2026011217
20260115000000-w044_2026011522
20260126000000-w045_2026012619
20260206000002-w054_2026020617
20251226000000-w055_2025122611
20260115000001-w056_2026011514
20260127000000-w057_2026012713
20260210000000-w058_2026021020
20250223000000-w059_2025022312
""".split()}


def fetch(path, url, max_bytes=8_000_000, checksum=None):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(exist_ok=True, parents=True)
        for attempt in range(4):
            try:
                with requests.get(url, timeout=60, stream=True) as r:
                    r.raise_for_status()
                    content = r.raw.read(max_bytes+1)
                    if len(content) > max_bytes:
                        raise IOError(f"Oversized input {path.name}")
                    if checksum and sha256(content).hexdigest() != checksum:
                        raise IOError(f"Input changed {path.name}")
                    tmp = path.with_suffix(path.suffix+".part")
                    tmp.write_bytes(content)
                    tmp.replace(path)
                break
            except (requests.RequestException, IOError):
                if attempt == 3:
                    raise
                time.sleep(2**attempt)
    if checksum and sha256(path.read_bytes()).hexdigest() != checksum:
        raise IOError(f"Input hash mismatch {path.name}")
    return path


def mesh(cache, winding):
    seg = SEGMENTS[winding]
    prefix = BASE + f"segments/{seg}/mesh/{seg[:14]}-on-20250728140407-9.362um.tifxyz/"
    return np.stack([tifffile.imread(fetch(cache / f"PHerc0139_w{winding:03}.{k}.tif",
                                          prefix+k+".tif"), maxworkers=1)
                     for k in "zyx"], -1)


def block(cache, idx, ct_url=CT, pred_url=M7):
    off = np.array(idx)*128
    if not np.all(off//192 == (off+127)//192):
        raise ValueError("Block spans prediction chunks")

    def read(prefix, name, pos):
        key = "/".join(map(str, pos))
        return fetch(cache / (name+"."+key.replace("/", "_")), prefix+key).read_bytes()

    ct = np.frombuffer(read(ct_url, "ct", idx), np.uint8).reshape((128,)*3)
    data = Blosc().decode(read(pred_url, "m7", off//192))
    pred = np.frombuffer(data, np.uint8).reshape((192,)*3)[
        tuple(slice(k, k+128) for k in off % 192)]
    if not ((pred == 0) | (pred == 255)).all():
        raise ValueError("Unexpected prediction encoding")
    return ct, (pred == 255).astype(np.uint8)


def _covered(mesh, z_range=(14, 31)):
    pts = mesh.reshape(-1, 3)
    cells = (pts//128).astype(int)
    local = pts % 128
    select = ((cells[:, 0] >= z_range[0]) & (cells[:, 0] <= z_range[1])
              & (cells % 3 != 1).all(1) & (local >= 2).all(1)
              & (local < 126).all(1))
    counts = Counter(map(tuple, cells[select].tolist()))
    return {cell for cell, count in counts.items() if count >= 20}


def draw(cache):
    # No predicted mask, intensities, or probe hits consulted when drawing.
    queues = []
    for group in GROUPS:
        q = sorted(set.intersection(*(_covered(mesh(cache, w)) for w in group)))
        np.random.default_rng(49000 + group[0]).shuffle(q)
        queues.append(q)
    chosen = []
    for _ in range(10):
        for group, q in zip(GROUPS, queues):
            while q:
                idx = q.pop()
                if all(max(abs(a-b) for a, b in zip(idx, row["index"])) >= 2
                       for row in chosen):
                    chosen.append(dict(index=idx, group=group))
                    break
    return chosen

