"""Local, non-destructive TIFF proposals. All indices are array-order ZYX."""
import argparse
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import tifffile

from .cut import propose


def digest(a):
    h = sha256(f"{a.shape}:{a.dtype}:".encode())
    h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


def patch(original, delta, reverse=False):
    """Apply or reverse a packed mask only against the exact matching array."""
    before, after = ("result", "source") if reverse else ("source", "result")
    if digest(original) != str(delta[before]):
        raise ValueError("Input differs from the expected array")
    indices = delta["indices"]
    if indices.dtype != np.int64 or indices.ndim != 1:
        raise ValueError("Malformed change list")
    if np.any(indices >= original.size) or np.any(indices < 0) or np.any(np.diff(indices) <= 0):
        raise ValueError("Invalid index")
    if not (original.ravel()[indices] == int(not reverse)).all():
        raise ValueError("Attempt to change a protected voxel")
    updated = original.copy()
    updated.flat[indices] = int(reverse)
    if digest(updated) != str(delta[after]):
        raise ValueError("Change list differs from the expected edit")
    return updated


def save(path, volume):
    if path.exists():
        raise FileExistsError(path)
    tifffile.imwrite(path, volume, photometric="minisblack", metadata={"axes": "ZYX"},
                     compression="deflate", maxworkers=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    cmd = p.add_subparsers(dest="action", required=True)
    make = cmd.add_parser("propose", help="Write proposal files to a fresh directory")
    make.add_argument("ct", type=Path)
    make.add_argument("labels", type=Path)
    make.add_argument("out", type=Path)
    make.add_argument("--foreground", type=int, choices=(1, 255), default=1)
    for action in ("apply", "undo"):
        sub = cmd.add_parser(action, help=f"{action} a checked 1→0 proposal")
        sub.add_argument("labels", type=Path)
        sub.add_argument("delta", type=Path)
        sub.add_argument("out", type=Path)
    args = p.parse_args()
    source = tifffile.imread(args.labels, maxworkers=1)
    if args.action != "propose":
        with np.load(args.delta, allow_pickle=False) as delta:
            output = patch(source, delta, reverse=args.action == "undo")
        save(args.out, output)
        return

    ct = tifffile.imread(args.ct, maxworkers=1)
    labels = source
    if args.foreground == 255:
        if source.dtype != np.uint8 or not ((source == 0) | (source == 255)).all():
            raise ValueError("Expected a binary 0/255 mask")
        labels = (source == 255).astype(np.uint8)
    ids, mask, report = propose(ct, labels)
    corrected = labels.copy()
    corrected[mask] = 0
    delta = dict(indices=np.flatnonzero(mask).astype(np.int64), source=digest(labels),
                 result=digest(corrected))
    if not np.array_equal(patch(corrected, delta, reverse=True), labels):
        raise RuntimeError("Proposal failed to round-trip")
    args.out.mkdir(parents=True, exist_ok=False)
    if args.foreground == 255:
        save(args.out/"normalized.tif", labels)
    save(args.out/"instances.tif", ids)
    save(args.out/"remove.tif", mask.astype(np.uint8))
    np.savez_compressed(args.out/"changes.npz", **delta)
    report.update(schema=1, shape=list(source.shape), order="ZYX",
                  binary_input_255=args.foreground == 255, ct=digest(ct),
                  original=digest(source), normalized=digest(labels),
                  result=digest(corrected), scope="local box only")
    (args.out/"report.json").write_text(json.dumps(report, indent=2))
    print(f"Review {int(mask.sum())} proposed removals in {args.out}")


if __name__ == "__main__":
    main()
