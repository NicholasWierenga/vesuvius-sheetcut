"""Pinned upstream instance baselines plus an erosion-marker watershed."""
from hashlib import sha256
import subprocess
import sys

import numpy as np
from scipy import ndimage as ndi
from skimage.segmentation import watershed
import tifffile

from sheetcut.forest import FULL
from sheetcut.cut import contacts, cover

REVISION = "cc1fb1429d62670f7dc00943932e90d0e6d31c8a"
HASHES = {
    "clean_surface_prediction": "63624ed7761e8507537c7a0e581f36a92bc12334e3fbf123bad67b9599c569a1",
    "separate_sheets": "f8084a6be7b0bf7787242ed1c8ad0fd61e437437aeb0f814f042911e38e6bec1",
    "split_patch": "ef5a745ecd83eea624245f56937095a74567cfc2112bc8c1585c07f80776413e",
    "split_stacked": "4aeb9b165b74db0df1685d5a9f64c67b060e6cbf31683d61a5e84398d78d2965",
}


def verify(directory):
    for name, digest in HASHES.items():
        path = directory / (name+".py")
        if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != digest:
            raise ValueError(f"Expected {path} from vesuvius-sheet-tools {REVISION}")


def upstream(ct, labels, directory, output):
    """Run the user's local checkout with its original OFF/ON parameters."""
    verify(directory)
    output.mkdir(exist_ok=True, parents=True)
    ct_path, mask_path = output / "ct.tif", output / "surface.tif"
    tifffile.imwrite(ct_path, ct)
    tifffile.imwrite(mask_path, labels)
    with (output / "upstream.log").open("w") as log:
        subprocess.run([sys.executable, str(directory / "split_patch.py"),
                        str(ct_path), str(mask_path), str(output)],
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    results = {}
    for name in ("off", "on"):
        with np.load(output / ("surface_"+name+".npz")) as f:
            ids = f["labels"]
        if not np.array_equal(ids > 0, labels == 1):
            raise ValueError("Foreground differs in comparator")
        results[name] = ids
    return results


def erosion(labels):
    """Threshold a one-voxel eroded foreground and regrow entire mask."""
    fg = labels == 1
    cores = ndi.label(ndi.binary_erosion(fg), FULL)[0]
    sizes = np.bincount(cores.ravel())
    cores[sizes[cores] < 64] = 0
    grown = watershed(-ndi.distance_transform_edt(fg), cores,
                      mask=fg, connectivity=3)
    rest = fg & (grown == 0)
    grown[rest] = ndi.label(rest, FULL)[0][rest] + grown.max()
    return grown


def seam(ct, ids, unit=False):
    """Same cover for other instance methods, no refusal or rollback."""
    price = np.ones(ct.size, np.int32)
    if not unit:
        price += np.maximum(0, ct.ravel().astype(np.int32)-75)//8
    mask = np.zeros_like(ct, bool)
    for _, _, x, y in contacts(ids):
        mask.flat[cover(x, y, price)] = True
    return mask

