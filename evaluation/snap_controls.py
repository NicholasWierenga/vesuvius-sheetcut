"""Synthetic end-to-end controls for the vesuvius-snap tile adapter.

python snap_controls.py /absolute/path/to/original/adapter[.exe] [--order /path/to/order/adapter]
Needs NumPy and SciPy, no CT files. Each invocation uses one CPU worker.
"""
import argparse
from pathlib import Path
import subprocess

import numpy as np
from scipy.ndimage import label

N = 128
FULL = np.ones((3, 3, 3), bool)


def require(ok, message):
    if not ok:
        raise AssertionError(message)


def components(mask):
    return int(label(mask > 0, FULL)[1])


def native(exe, ct, mask, *modes):
    require(ct.shape == mask.shape == (N, N, N), "bad input dimensions")
    require(ct.dtype == mask.dtype == np.uint8, "bad input dtype")
    raw = subprocess.run([str(exe), *modes], input=ct.tobytes()+mask.tobytes(),
                         timeout=90, capture_output=True, check=True)
    stats = raw.stderr.decode().splitlines()
    arrays = np.frombuffer(raw.stdout, np.uint8).reshape(len(modes), N, N, N)
    results = {}
    for mode, row, a in zip(modes, stats, arrays, strict=True):
        used, *numbers = row.split()
        p, b, add, erode = map(int, numbers)
        require(used == mode and ((a == 0) | (a == 255)).all(), "bad response")
        require(np.count_nonzero(mask >= 128) - p - b + add - erode ==
                np.count_nonzero(a), f"accounting failed for {mode}")
        results[mode] = (a, (p, b, add, erode))
    return results


def pillar(z0=55, first=225):
    # ZYX. Unrelated axis lengths/locations expose transpositions and shifts.
    ct = np.full((N, N, N), 15, np.uint8)
    ct[z0] = first
    ct[z0+4] = 225
    mask = np.zeros_like(ct)
    mask[[z0, z0+4], 30:60, 61:96] = 255
    mask[z0+1:z0+4, 42:45, 77:80] = 255
    return ct, mask


def controls(exe, order=False):
    ct, mask = pillar()
    expected = mask.copy()
    expected[57, 42:45, 77:80] = 0
    require(components(mask) == 1 and components(expected) == 2, "bad fixture")
    results = native(exe, ct, mask, "bridge", "prune_bridge", "snap", "snap_bridge")
    for mode in ["bridge", "prune_bridge", "snap_bridge"]:
        a, counts = results[mode]
        require(counts == (0, 9, 0, 0) and np.array_equal(a, expected),
                f"pillar {mode} {counts} CC={components(a)}")
    a, counts = results["snap"]
    require(counts[1] == 0 and components(a) == 1, "snapping alone split pillar")
    print("positive pillar: bridge-only and snap+bridge each delete the nine central voxels; 26CC 1 -> 2")

    # The same foreground with uniform bright CT must never be cut.
    ct.fill(225)
    a, counts = native(exe, ct, mask, "bridge")["bridge"]
    require(not any(counts) and np.array_equal(a, mask), "flat CT veto failed")
    print("uniform bright CT: bridge-only stays unchanged")

    # This tests label conversion and the phantom switch independently of the bridge.
    ct[74, 80, 42] = 0
    mask[74, 80, 42] = 255
    mask[80, 80, 42] = 127
    mask[80, 80, 47] = 128
    expected = np.where(mask >= 128, 255, 0)
    for mode, (a, counts) in native(exe, ct, mask, "bridge", "prune_bridge").items():
        p = int(mode == "prune_bridge")
        expected[74, 80, 42] = 0 if p else 255
        require(counts == (p, 0, 0, 0) and np.array_equal(a, expected), "threshold or phantom")
    print("marker controls: 127 dropped, 128 retained, single CT=0 phantom removed only when enabled")

    # Replication on the low-z edge raises the weaker opposing peak.
    # A zero-filled CT halo fails Gate B for z=2, leaving the center intact.
    ct, mask = pillar(0, first=125)
    a, counts = native(exe, ct, mask, "bridge")["bridge"]
    require(not a[2,42:45,77:80].any() and np.array_equal(a[[0,4]],mask[[0,4]])
            and components(a) == 2, f"edge CT failed {counts} cc={components(a)}")
    print(f"low-z edge: center removed, both faces intact, bridge voxel count {counts[1]}")

    # Only the midpoint has two tangential air hits at distance <= 3.
    # At that voxel the local 6-connected background has two components.
    # The pinned Gate E order reads a different, empty neighborhood.
    ct, mask = pillar()
    mask.fill(0)
    mask[57] = 255
    mask[57, 43, [75, 81]] = 0
    expected = mask.copy()
    if not order:
        expected[57, 43, 78] = 0
    a, counts = native(exe, ct, mask, "bridge")["bridge"]
    require(counts == (0, int(not order), 0, 0) and np.array_equal(a, expected),
            f"Gate E diagnostic failed {counts}, order={order}")
    print(f"Gate E {'reordered' if order else 'pinned'}: new holes = {counts[1]}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("original", type=Path)
    parser.add_argument("--order", type=Path)
    args = parser.parse_args()
    controls(args.original.resolve())
    if args.order:
        controls(args.order.resolve(), order=True)
