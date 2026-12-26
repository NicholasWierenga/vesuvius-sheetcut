"""Cross sections of the same 3D seeded selections on the public ESRF stack."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch
import numpy as np
from scipy import ndimage as ndi

from sheetcut.forest import FULL
from .data import block
from .score import probe_sets

# Two blocks with persistent recoveries plus a no-change control and the largest F1 loss.
EXAMPLES = [("17-24-27", 25), ("20-23-15", 57), ("14-14-27", 54), ("24-29-23", 26)]


def gallery(work, output):
    plan = json.loads((work/"plan.json").read_text())
    by_name = {"-".join(map(str, p["index"])): p for p in plan}
    ink = "#132838"
    plt.rcParams["font.family"] = "DejaVu Sans"
    fig, axes = plt.subplots(4, 4, figsize=(13.5, 14.5))
    fig.subplots_adjust(left=.16, right=.985, top=.88, bottom=.066, hspace=.09, wspace=.03)
    fig.text(.016, .967, "Which winding does a seed reach?", fontsize=24,
             color=ink, weight="bold")
    fig.text(.016, .942, "PHerc. 139    /    XY sections through 128³ blocks    /    "
             "One seed per row, same for all three methods", fontsize=13, color=ink)
    titles = ["CT", "Original M7", "Erosion + regrow", "SheetCut"]
    for ax, label in zip(axes[0], titles):
        ax.set_title(label, color=ink, fontsize=13, pad=10, weight="bold")
    for row, (name, w) in enumerate(EXAMPLES):
        case = by_name[name]
        ct, lab = block(work/"data", case["index"])
        probes = probe_sets(work/"data", case, lab == 1)
        with np.load(work/name/"ours.npz") as f:
            raw, erosion, removed = f["raw"], f["erosion"], f["cut"]
        after = ndi.label((lab == 1) & ~removed, FULL)[0]
        seeds = np.stack(np.unravel_index(probes[w], ct.shape), 1)
        q = tuple(seeds[np.argmin(np.linalg.norm(seeds-64, axis=1))])
        parent = raw == raw[q]
        z = (removed & parent).sum((1, 2)).argmax() if (removed & parent).any() else q[0]
        ax = axes[row, 0]
        ax.text(-.535, .78, ["Largest gain", "Local recovery", "No change", "Largest loss"][row],
                fontsize=11, weight="bold", color="#007367" if row < 3 else "#b53816",
                transform=ax.transAxes)
        ax.text(-.535, .69, f"{name}\nz = {z}\n\nSeed on w{w:03}\n"
                + ", ".join(map(str, q)), fontsize=11, color=ink, va="top",
                linespacing=1.45, transform=ax.transAxes)
        for col, ids in enumerate((None, raw, erosion, after)):
            ax = axes[row, col]
            ax.imshow(ct[z], cmap="gray", vmin=18, vmax=200, interpolation="nearest")
            ax.set_axis_off()
            if ids is None:
                continue
            selection = (ids == ids[q]) & (ids[q] != 0)
            rgba = np.zeros((128, 128, 4))
            rgba[selection[z]] = [0, .91, .8, .8]
            if col == 3:
                rgba[removed[z] & parent[z]] = [1, .35, .07, 1]
            ax.imshow(rgba, interpolation="nearest")
            own = int(selection.ravel()[probes[w]].sum())
            other = sum(int(selection.ravel()[pts].sum()) for k, pts in probes.items() if k != w)
            ax.text(.025, .025, f"{own}/{len(probes[w])} own   +{other} other", color="white",
                    fontsize=10, transform=ax.transAxes, va="bottom",
                    bbox=dict(facecolor=ink, edgecolor="none", alpha=.92, pad=4))
    handles = [Patch(facecolor="#00baa4", label="Reached by 3D selection"),
               Patch(facecolor="#ff5911", label="Proposed removal on original component")]
    fig.legend(handles=handles, loc="lower left", bbox_to_anchor=(.01, .024), ncol=2,
               frameon=False, fontsize=11)
    fig.text(.016, .009, "Counts include the seed and use all on-mask probes in the 3D block.   "
             "Vesuvius Challenge / ESRF / BNN, CC BY-NC 4.0. See DATA.md.", fontsize=9, color=ink)
    fig.savefig(output, dpi=137)
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    gallery(a.work, a.output)

