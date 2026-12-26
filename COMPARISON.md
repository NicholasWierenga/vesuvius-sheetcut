# A closer bridge-removal control

After the primary evaluation we ran the native Rust tile operator from [Ushioda-Riku/vesuvius-snap, revision 48a5eb0](https://github.com/Ushioda-Riku/vesuvius-snap/tree/48a5eb032a7fd4e847b49d449e13e906918995c6) on all the same PHerc. 139 and 1447 inputs. This is a post-hoc comparison. The original solver and scores are unchanged. The tools make different tradeoffs.

## Fixed-seed retrieval on PHerc. 139

| Method on 128³ boxes | F1 | Own recall | Probes retained | Recovered / 36 | Damaged / 101 | Removed | Added |
|---|---:|---:|---:|---:|---:|---:|---:|
| Original M7 | .8200 | .9592 | 1 | 0 | 0 | 0 | 0 |
| vesuvius-snap bridge step alone | .8170 | .9554 | .9978 | 0 | 2 | 69,605 | 0 |
| Phantom pruning and bridge step | .8170 | .9554 | .9978 | 0 | 2 | 80,394 | 0 |
| Snapping, default | .6707 | .7449 | .8731 | 0 | 42 | 3,220,229 | 13,552,156 |
| Snapping with `--cut-bridges` | .6709 | .7453 | .8734 | 0 | 42 | 3,229,718 | 13,550,726 |
| Erosion + regrow, binary adaptation | .8339 | .9535 | 1 | 6 | 0 | 1,078 | 0 |
| SheetCut, applied binary change list | .8662 | .9175 | .9987 | 15 | 4 | 96,507 | 0 |

The **isolated bridge step** is the nearest comparison. It removed voxels in all 60 boxes, but no initially merged pair in this sparse reference met the dual 80% recovery criterion. SheetCut recovered more and had lower own-winding recall. Removal and addition counts compare final masks to M7 across 60 boxes, while metrics average over 55 scorable boxes. In the separate PHerc. 1447 test, the isolated bridge step removed 20,326 voxels, left F1 unchanged at .8147 on 18 scored boxes, and recovered 0/16 with 0/21 controls damaged. SheetCut recovered 4/16 with 2/21 controls damaged and F1 .8203. These results do not establish robust transfer.

[PHerc. 139 table](evidence/snap_summary.csv) · [PHerc. 1447 table](evidence/second/snap_summary.csv) · [Primary per-block hashes](evidence/snap_blocks.csv) · [Pair outcomes](evidence/snap_pairs.csv)

## Comparison limits

The seed and evaluation points stay on the **original** mask. A removed seed receives zero recall and F1. Newly occupied points can carry paths but do not become new probes. Snapping moves foreground, so a score decline can reflect displacement. This test does not evaluate registration to CT, geometric accuracy of snapped surfaces, global topology, streaming or runtime.

The [adapter](evaluation/snap_bridge.rs) calls the actual [tile operator](https://github.com/Ushioda-Riku/vesuvius-snap/blob/48a5eb032a7fd4e847b49d449e13e906918995c6/src/snap_zarr.rs#L334) on the same decoded 128³ grids as standalone volumes. Masks are 0/255. It uses the upstream halo radius and replicates CT edges with zero label padding, as in [read_padded_tile_ex](https://github.com/Ushioda-Riku/vesuvius-snap/blob/48a5eb032a7fd4e847b49d449e13e906918995c6/src/zarr.rs#L611). The harness bypasses Zarr I/O and the streaming scheduler. It verifies input hashes, source revision contents, voxel-count accounting and original probe statistics. Upstream code is not bundled.

| Table key | Configuration |
|---|---|
| `bridge` | `cut_bridges=true`, `topo_iters=0`, `ct_phantom_min=0` to keep the original mask intact before cutting |
| `prune_bridge` | Bridge enabled, zero iterations, default CT-zero pruning |
| `snap` | Default snapping with two iterations and CT-zero pruning |
| `snap_bridge` | Default snapping with bridge option enabled |
| `order_*` | Separate sensitivity check changing one argument order, never included as upstream results |

**Implementation sensitivity.** The pinned [Gate E call](https://github.com/Ushioda-Riku/vesuvius-snap/blob/48a5eb032a7fd4e847b49d449e13e906918995c6/src/snap_zarr.rs#L239) supplies `z, y, x, ny, nx` where the [function signature](https://github.com/Ushioda-Riku/vesuvius-snap/blob/48a5eb032a7fd4e847b49d449e13e906918995c6/src/topology.rs#L187) expects `ny, nx, z, y, x`. Testing just that argument-order change on a private build altered 58/60 isolated output masks on PHerc. 139, yet only one block F1. Mean isolated F1 was .8175 with zero dominant-pair recoveries. On PHerc. 1447 all 24 masks changed and none of the scored F1 values did. These similarities illustrate the limited sensitivity of sparse probes to voxel differences. In the original code different halo widths also change which neighborhood Gate E reads. The bridge-step deletion counts before and after enabling iterations differed on 54/60 primary blocks even with identical pruning settings. The rows describe whole configurations.

The published thin-pillar test passed. [Additional synthetic controls](evaluation/snap_controls.py) confirmed the same nine-voxel central cut in the isolated and full modes, no cuts on the uniformly bright sham, the threshold and phantom switch, and edge padding. A diagnostic thin plate with two small holes gained a center pinhole in the original but not the argument-order variant. That example exercises the implementation difference. It is not a scroll result.

## Other relevant work

- [Walksuvius](https://github.com/tesinclair/Walksuvius/tree/c257ca06096b3761205d84c1010d0bb21723920a#cutting) locates cycles in skeletonized slices and offers an experimental cut using the shortest of several spans. Its roadmap explicitly discusses weighted 3D minimum cuts. SheetCut constructs competing 3D regions from ray intervals first, then covers each fixed interface. No head-to-head test with Walksuvius was run.
- [layercount](https://github.com/arandomhooman/layercount/tree/af4a2fa1c9a3e917f70c07693c818c61d52019b0) numbers neighboring layers around a seed and exports flat TIFXYZ surfaces. SheetCut gives a local binary change list, a pick and optional provisional exterior IDs. The present metric scores the existing volumetric mask, with no mesh tracing or flattening comparison.
- [GrowPatch merger lock](https://github.com/ScrollPrize/villa/pull/2900) addresses sheet switching during growth. [Scrollphase](https://github.com/ScrollPrize/villa/pull/3136) handles reconnection across gaps. We make no priority claim for single-seed selection, using CT to cut bridges, graph cuts or winding separation.
