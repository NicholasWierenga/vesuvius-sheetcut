# SheetCut · Review one winding

A local CPU tool for inspecting a proposed split in a fused papyrus mask. Start with one point on the sheet you want. Add another point on its continuation and one point on the neighboring winding. The viewer shows the original connected selection, the proposed selection and every cut against CT in three planes. Export requires an explicit choice.

**Keep the selection inside its crop.** A path outside the crop can join the fragments again. Even with three correct marks, a fold can be cut and a neighboring sheet can remain attached. On PHerc. 1447, 21 of 89 offered selections lost at least 20 percentage points of same-winding recall. [Study and negative results](EVIDENCE.md) · [Sources and licenses](DATA.md)

![Three-plane selection review with a warning about 6,376 rejoined voxels](results/review.png)

Adapted from PHerc. 139, Vesuvius Challenge, Biblioteca Nazionale di Napoli and ESRF Grenoble. [CC BY-NC 4.0 and credits](DATA.md). This example was selected for a large local gain in earlier work. It is outside the 74-region study.

## Try the example

Run commands from this folder in an activated Python 3.12 environment. Use fresh output folders outside the source. The example fetches nine small, checksum-verified public objects and needs no account. The generated page works offline and contains the actual CT and selection arrays. Keep it private.

```sh
python -m pip install -r requirements.txt
python -m guided_demo ../../demo
```

Open `../../demo/review/view/index.html` locally. To use a preexisting demo cache instead, append `--cache PATH`. The folder must contain the nine files in [demo_inputs.json](demo_inputs.json), directly or in `data` and `halo`. A supplied cache disables fetching.

1. Check the volume, source ZYX position and spacing. Jump to **Keep** (72, 77, 75), **Protect** (82, 14, 81) and **Exclude** (90, 79, 84). All three are local ZYX voxels. Reversing the intended keep and exclude roles changes the task.
2. The initial cursor is a cut voxel at (68, 73, 82), CT value 81. Use **Next island** and **Previous island** to visit all nine disconnected removal regions. **Nearest seam** may return to the same point. Inspect the CT in all planes, both sheet continuations, thin limbs, folds and crop edges.
3. The unedited selection contains 147,219 voxels. The proposed local pick contains 59,751. Of 1,510 removals proposed across the crop, only 1,244 are in this component and enter this preview. Another 86,224 remain in the mask but are detached. Two islands have median CT at least as high as nearby surviving foreground. The 32-voxel margin reconnects **6,376** detached voxels. This is an example of why pasting a cut into a bigger volume can fail.
4. If satisfied with the **clipped selection** only, choose **Accept**. **Reject** keeps the original pick. **Undo** resets the choice in this tab. Earlier downloads remain valid. **Download choice** saves a small JSON record, with no write to the scan. Supply its actual path in place of `CHOICE.json`.

```sh
python -m guided consume ../../demo/ct.tif ../../demo/labels.tif ../../demo/review CHOICE.json ../../result
```

The output includes binary `selection.tif`, the original **seed component** in `undo.tif` and the separate ignored-voxel mask `unknown.tif`. `receipt.json` and `placement.json` record the local scope, source grid, cursor, marks, warning counts and input bindings. Accept exports the proposed pick. Reject and undo export the original pick. Neither source volume is overwritten. Keep all three masks and the metadata together. These are inspection outputs. A zero in the selection can still be another sheet.

## Use your own registered region

Use 3-D uint8 arrays in **Z, Y, X** order. CT and the surface mask must be on the same voxel grid. Labels are background 0, foreground 1 and ignored 2. Only class 1 is traversable and removable. Coordinates are zero-based. The solver was evaluated at the native intensity range and near-isotropic voxel pitch of the listed ESRF sources. Other contrast, spacing or tracing conventions need separate checks.

For local Zarr or OME-Zarr level zero, supply a volume ID and pitch in micrometers from the source metadata. Confirm registration independently. Substitute coordinates and marks appropriate to your data. The example numbers below correspond to the demonstration volume.

```sh
python -m prepare CT.zarr SURFACE.zarr ../../crop --origin 2176 3072 3456 --voxel-um 9.362 9.362 9.362 --volume PHerc0139/20250728140407 --foreground 255
python -m sheetcut propose ../../crop/ct.tif ../../crop/labels.tif ../../proposal
python -m guided build ../../crop/ct.tif ../../crop/labels.tif ../../proposal ../../review --keep 72 77 75 --protect 82 14 81 --exclude 90 79 84 --origin 2176 3072 3456 --voxel-um 9.362 9.362 9.362 --frame ../../crop/frame.json --context ../../crop/context.tif --core-start 32 32 32
```

Open `../../review/view/index.html`. For export use the `consume` command above with the crop files and the new review folder. The default crop is 128³ plus an unmodified 32-voxel label margin on all six faces. Change `--size Z Y X` or `--margin N` when preparing, and set `--core-start N N N` accordingly. Omit `--foreground 255` for normalized input. There is no pyramid writeback. The display uses (source voxel × pitch + offset) / 1000 in mm, without axis rotations. Supply `--offset-um Z Y X` to prepare if applicable. The reader checks declared OME scale and translation when present. Missing axes are assumed ZYX, and unitless transforms are compared in micrometers. A match to the local frame checks internal consistency only. It cannot authenticate the operator's metadata.

For **existing TIFF crops**, skip preparation and supply matching files to `propose` and `guided build`. For strict binary 0/255 TIFFs, pass `--foreground 255` to `propose` and use its `normalized.tif` for both guided commands. Normalize the context identically. Multiplying the exported uint8 selection by 255 restores the binary 0/255 convention. Do not apply that conversion to 0/1/2 labels. The optional `--frame` uses the [demo schema](guided_demo.py). Without it placement is marked unverified. Omit both `--context` and `--core-start` to mark outside paths unchecked. Supplying a context requires exact agreement with the core and a positive margin on every face.

The keep point alone enables inspection. For an offer, **all three distinct points must start in one original 26-connected foreground component and survive the cut**. Keep and protect must remain connected and exclude must be separate. A refusal leaves the original available and disables choice export. The temporary `attempt` folder can contain a refused candidate. Do not use it as an approved edit. The proposal's `instances.tif` precedes binary rollback. Only the checked binary change list drives this review.

To read an existing version-1 point collection, replace the four options `--keep`, `--protect`, `--exclude` and `--origin` with `--from-vc points.json GROUP KEEP_ID PROTECT_ID EXCLUDE_ID --origin-json ../../crop/origin.json`. Keep `--frame` and pitch. Point fields `p` are global XYZ, rounded to nearest even and reordered to ZYX. The two wanted points need the same integer `wind_a` and the excluded one a different value in the same collection. Verify they describe this exact volume and level. This is a narrow reader. No native application session has been tested.

## Check the implementation

```sh
python -m pytest -q
node viewer/polish/test_logic.js
```

The Node check is optional. For simulated clicks and UI state checks on the real demo, follow the [headless browser instructions](tests/DOM.md). The [benchmark](EVIDENCE.md) can be replayed from a separate public cache. This software was developed and evaluated by AI coding agents. Neither expert acceptance, verified anatomy nor improved model training has been established.
