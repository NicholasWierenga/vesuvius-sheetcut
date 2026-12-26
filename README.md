# SheetCut

**Pick a winding from a fused papyrus mask on a CPU.** SheetCut follows sheet surfaces across a small 3D region, proposes a reversible cut between competing layers, and extracts the component reached from one seed. It also supports provisional growth into a larger mask. It needs aligned 8-bit CT and surface labels. No trained model, GPU, manual axis selection or mesh enters the solver.

On 55 scorable blocks of **PHerc. 139**, applying the proposed edits raised single-seed winding retrieval F1 from **0.820 to 0.866**. Of 36 merged reference pairs, 15 separated while both kept at least 80% of their probes together. Four of 101 already separated controls lost that concentration. **Use locally and inspect the result.** Transfer to PHerc. 1447 was weak. In 11 of 15 recoveries another connection was reachable with 32 voxels of surrounding mask. No model-training benefit or anatomical correction is established.

A later same-scroll test with 24 more locations gave smaller, inconclusive gains. The method has a real cost in lost same-winding coverage. [Follow-up](RESULTS.md#new-locations-on-the-same-scroll)

[Measurement and limitations](RESULTS.md) · [Native bridge cutter comparison](COMPARISON.md) · [Method](METHOD.md) · [Reproduce](REPRODUCE.md) · [Sources and licenses](DATA.md)

![The original seed selection, erosion and proposed binary cut on four PHerc. 139 CT sections. The bottom example loses seven same-winding probes.](evidence/selection.png)

Each row selects a 3D component from the same seed across methods. Counts include that seed here. The formal metric excludes it. The demo in row one is the largest gain, chosen for illustration. The next three show another recovery, an unchanged control and the largest loss. Orange pixels mark proposed removals within the original selected component. Sections maximize visible removals or use the seed plane if there are none. [PHerc. 139, Vesuvius Challenge, ESRF, Biblioteca Nazionale di Napoli, CC BY-NC 4.0](DATA.md).

**Avoid hairpin folds and returning sheets.** Two sides of one continuous sheet can look like two competing layers. In a separate synthetic stress check, both U-shaped sheets were incorrectly split. Nearby CT troughs can also coexist with a bright contact. Inspect the actual contact and the sheet's continuation before using a proposal.

## Review three marked points

For a visual workflow, use the [guided preview](guided-preview/README.md). Mark the layer to keep, a second point that must stay connected and a point on a neighboring layer. Step through each proposed cut in the local CT and inspect any return path through the larger mask. The viewer exports a decision you can apply to a separate local selection. The original labels remain untouched.

In [74 additional regions](guided-preview/EVIDENCE.md), a correctly marked continuation reduced severe losses among simulated queries. Of 89 previews offered by the algorithm on PHerc. 1447, 21 still lost substantial same-layer coverage and 35 still reached a neighboring layer. Use the result only in the displayed crop. The three-point study and the earlier two-point results below have different query sets.

The preview is self-contained under `guided-preview/` and has its own CPU environment, original study inputs and test instructions. Run its commands from that folder.

## Try it on one block

Run from this checkout with Python 3.12 in a fresh environment. The demo downloads a small CT block and corresponding public M7 mask chunks, including a margin for the optional extension. Keep generated files outside the checkout.

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m evaluation.demo ../example --context
python -m sheetcut propose ../example/ct.tif ../example/labels.tif ../example/proposal
python -m sheetcut.extract ../example/labels.tif ../example/before.tif 72 77 75
```

Review `proposal/remove.tif` over CT at native resolution. Check both flanking sheets, the seam itself and the edges of the box. A vote on nearby rays can pass even if the contact is indistinct. For a candidate on a separate copy, run the following.

```sh
python -m sheetcut apply ../example/labels.tif ../example/proposal/changes.npz ../example/candidate.tif
python -m sheetcut.extract ../example/candidate.tif ../example/after.tif 72 77 75
python -m sheetcut undo ../example/candidate.tif ../example/proposal/changes.npz ../example/restored.tif
```

For this seed, selection shrank from 147,219 to 59,751 voxels. It retained all 36 w025 probes while visits to probes from w026 and w027 fell from 48 to zero. The proposed cut removes 1,510 foreground voxels across the box. These numbers describe a favorable example.

**To reproduce the scored binary method, apply the change list and select 26-connected foreground on the result.** The separate `proposal/instances.tif` covers the original foreground before the binary cut and rollback. To inspect those IDs instead, run `python -m sheetcut.extract ../example/proposal/instances.tif ../example/id-selection.tif 72 77 75 --instances`.

## Optional second point for one reviewed site

If a selection leaks onto a known neighboring sheet, you can mark a second, excluded point. See [two-point preview and tradeoffs](TWO_POINTS.md). The command accepts the cut only if both markers survive on distinct components. It keeps an already separate selection and otherwise reports an unresolved case. This is an optional assisted preview. No background labels are changed.

On the extra 24-block PHerc. 139 set, just 90 of 331 initially joined queries qualified for a cut. The simulated check reduced severe recall losses at the cost of more wrong-winding hits. It assumes accurate markers and verifies only separation of those marked points. **Inspect accepted previews too.** In the main sample, 95/500 accepted queries lost at least 20 percentage points of own-winding recall. Another winding was still reached in 168/500. The corresponding counts were 3/90 and 13/90 on the extra set, 23/56 and 15/56 on PHerc. 1447. Failures can overlap. See [the full conditional counts](TWO_POINTS.md).

## Keep the selection local when adding context

Pasting a small cut into a larger connected mask can let a flood escape around the edges. The following optional step grows all remaining core components at once. They compete for the surrounding foreground. Coordinates of the same seed increase by the core offset. The resulting instance IDs stay separate even if neighboring voxels touch.

```sh
python -m sheetcut.extend ../example/context.tif ../example/proposal ../example/grown --origin 32 32 32
python -m sheetcut.extract ../example/grown/instances.tif ../example/wider.tif 104 109 107 --instances
```

This selects 123,408 voxels in the demo. Keep `grown/support.tif` with the selection. It records **0** for unassigned, **1** for provisional exterior, **2** for assigned core. This is a provenance map. Never feed it back as training labels. No outer voxels are deleted. The [outer-probe experiment](RESULTS.md#what-happens-outside-the-box) measures leakage and loss of coverage.

## Use your own masks

- Use registered, same-shape, zero-based **ZYX** arrays. The default is uint8 CT and uint8 labels with background 0, surface 1 and unknown 2. Only 1 can be removed. The input box must span 8–192 voxels per axis. Prefer 128³ and locally parallel thin bands at about 9 µm. Tiny, folded, heavily welded or differently sampled boxes can fail.
- For a binary 0/255 mask add `--foreground 255` to `propose`. Use `proposal/normalized.tif` as input to `apply` and as the original label image for comparisons. Undo restores 0/1. To recover the binary voxel values, multiply that uint8 result by 255. Normalize larger context the same way before extension. Original TIFF tags and file bytes are outside the round-trip guarantee.
- For a local 3D OME-Zarr pair, use `python -m sheetcut.roi CT.zarr labels.zarr ../roi --origin 2176 3072 3456 --size 128 128 128`. Then use `../roi/ct.tif` and `../roi/labels.tif` as above. The loader reads the first scale, or a bare 3D array. It assumes ZYX if axes are absent. Check registration and voxel spacing before use. Origin and size are recorded separately. No resampling or in-place edits occur.
- Use a fresh output directory for each proposal. `report.json` records input and output array digests, CT support votes and rollback count. Read `removed` and `remove.tif` for actual proposed edits. A zero mask can mean no contact, inadequate evidence or a safety rollback.
- For Python, `from sheetcut.cut import propose` returns `ids, remove, report = propose(ct, labels)`. The inputs are unchanged. Set `candidate = labels.copy()` then `candidate[remove] = 0` to preview the binary candidate.

### Export a local selection

After the demo's `apply` or `extend` step, choose the matching command. Both name the same PHerc. 139 source voxel, ZYX (2248, 3149, 3531). The wider crop starts 32 voxels earlier on each axis.

```sh
python -m sheetcut.export ../example/candidate.tif ../example/local.ome.zarr 72 77 75 --origin 2176 3072 3456 --voxel-um 9.362 9.362 9.362
python -m sheetcut.export ../example/context.tif ../example/wider.ome.zarr 104 109 107 --grown ../example/grown --origin 2144 3040 3424 --voxel-um 9.362 9.362 9.362
```

The seed is local ZYX. For your own data use `--origin-json ../roi/origin.json` from the matching crop or give its level-0 start with `--origin`. Supply the physical ZYX spacing in micrometers. `--offset-um Z Y X` sets the physical location of source voxel zero, default (0, 0, 0). Unlike the core-within-context offset in `extend`, the export origin is the crop start in the whole source frame. Local voxel `i` maps to `offset + (origin + i) * spacing` per axis. Check registration yourself, including the source transform. Rotation and shear are unsupported.

Keep the entire [OME-Zarr 0.4](https://ngff.openmicroscopy.org/0.4/) directory private. `0` contains the binary pick. Read `labels/status/0` alongside it. Codes are 0 unselected, 1 selected provisional exterior, 2 selected local and 3 unknown. Unknown includes input value 2, unassigned original foreground in grown mode (including the proposed removals), and any zero in an optional `--validity valid.tif` uint8 0/1 mask. Clipping precedes the 26-connected flood. Zero in the binary pick alone cannot establish background.

The exporter checks both arrays on readback and writes the root `sheetcut` attribute last. It records origin, seed, mode and array digests. Discard an interrupted export if that attribute is missing. Tested with Zarr Python and the SheetCut reader. Viewer support is unverified.

The level-zero reader returns raw local indices. A nested ROI cut from a previous export has coordinates relative to that export. Supply its cumulative source origin manually for a second export. A same-shaped TIFF cannot authenticate its own placement. Check the transform and the source frame independently. Do not treat status codes as training labels.

## Scope and provenance

This started as an attempt to repair [reported training-label bridges](https://github.com/ScrollPrize/villa/issues/2144). Coverage on real errata was low and the only reserved proposal had weak local CT evidence. The evaluated use is **assisted local selection on published surface predictions**. The project has no human anatomical sign-off. AI agents developed the code, ran the experiments and wrote and reviewed the documentation. No claim of upstream adoption, organizer endorsement or prize eligibility is made.

[MIT](LICENSE) applies to original code and documentation. [Separate terms](DATA.md) govern the illustration and source data. No Kaggle crop, overlay or reversible training-label edit is distributed.
