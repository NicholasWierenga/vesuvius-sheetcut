"""Download one PHerc. 139 public block for local TIFF use."""
import argparse
from pathlib import Path

from sheetcut.__main__ import save
from .data import block


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--index", type=int, nargs=3, default=[17, 24, 27])
    parser.add_argument("--context", action="store_true", help="Also save a 32-voxel M7 margin")
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    ct, labels = block(args.directory/"data", args.index)
    save(args.directory/"ct.tif", ct)
    save(args.directory/"labels.tif", labels)
    if args.context:
        from .halo import assemble
        save(args.directory/"context.tif", assemble(args.directory, args.index).astype("u1"))


if __name__ == "__main__":
    main()
