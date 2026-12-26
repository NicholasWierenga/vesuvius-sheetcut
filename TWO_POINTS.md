# Keep one point and exclude another

Use this optional check when a local seed selection visibly reaches a neighboring layer and you can mark a point on that layer. The points must belong to different windings. A mistaken exclusion can split the wanted layer. The command uses an existing [proposal](README.md#try-it-on-one-block) and leaves the input and proposal intact.

```sh
python -m sheetcut.exclusion ../example/labels.tif ../example/proposal/changes.npz ../example/pair --keep 72 77 75 --exclude 90 79 84
```

Local points are zero-based ZYX. Use the proposal's normalized labels for 0/255 inputs. Inspect `decision.json` and any `selection.tif` over the native image. The demonstration uses the largest original PHerc. 139 gain. The two-point preview in this case matches the single-seed result, 59,751 voxels.

| Decision | What the command does |
|---|---|
| `already_separate` | Returns the original component. The second point was already outside it. |
| `cut` | Returns the component from the checked binary proposal. Both points are still foreground and now lie in different 26-connected components. |
| `unresolved` | Writes a decision without a selection. Keep the original preview available. One point could have been deleted or the two points remained connected. |
| `provisional_watershed` | Only with explicit `--watershed`, uses two markers on the original component when the cut was unresolved. It can divide a perfectly good sheet. |

The TIFF is a binary selection. Its zero values include everything outside the selection, including unknowns. Preserve the original labels, decision and crop placement. No decision here verifies the anatomy.

## Marked points from VC3D

An alternative to typing coordinates is a [version-1 point-collection document](https://github.com/ScrollPrize/villa/tree/54e1f07ad8097953035351f4b1db834ee1d59c99) with two distinct, integer-valued `wind_a` labels in **one** collection. For example, choose collection 8, wanted point 30 and excluded point 31. Replace all three IDs with your own. Provide the original `sheetcut.roi` metadata for the matching crop.

```sh
python -m sheetcut.exclusion ../roi/labels.tif ../roi/proposal/changes.npz ../roi/pair --from-vc ../points.json 8 30 31 --origin-json ../roi/origin.json
```

Check the source scan, resolution and registration first. The reader assumes the point positions `p` and source label image use the exact same voxel grid. It reverses XYZ to ZYX, rounds to nearest with ties to even, and subtracts the crop origin. It does not change scale, transform a different reference frame, guess the volume, or snap to foreground. A coordinate outside the crop after rounding, a background or unknown click, an unnumbered pair or coincident rounded points stops the command. The [VC3D guide](https://scrollprize.org/tutorial_VC3D) explains winding annotations. The reader is a file adapter with synthetic tests. The VC3D application was not used in these tests.

## What the second point changes

These are secondary tests on existing meshes. They simulate correct clicks. They cannot show what people will mark, how long review takes or whether another layer lacking mesh coverage is still selected. The primary one-seed numbers exclude one probe. These tables exclude **two** and therefore have different denominators.

The guard trades less fragmentation for more leakage. It accepted a cut in **500 of 1,193** joined queries in the main sample, **90 of 331** at new locations and **56 of 203** on PHerc. 1447. All unresolved queries are scored using the original selection, including its mistakes. Where both points already lay in separate components the guard kept the original selection. Those easy cases account for much of the improvement in recall.

**Inspect even an accepted split.** The following counts include only the queries that actually switched to a cut. Each query counts once, and many share the same component. A severe loss is a drop of at least 20 percentage points in recall relative to the original. A leak is any remaining hit on another winding, excluding the marked point. The two failure types can coincide.

| Sample | Accepted in blocks | Severe loss | Any hidden leak | F1 worse than original |
|---|---:|---:|---:|---:|
| PHerc. 139 | 15 | 95/500 | 168/500 | 36/500 |
| PHerc. 139, new locations | 3 | 3/90 | 13/90 | 3/90 |
| PHerc. 1447 | 4 | 23/56 | 15/56 | 16/56 |

The next table covers **all** queries, including those already separate and unresolved. It weights windings equally within each block and then averages blocks. Its severe-loss rate can be much lower than the risk conditional on taking a cut.

| Sample | Selection | F1 | Own recall | Wrong hits | Severe loss |
|---|---|---:|---:|---:|---:|
| PHerc. 139, 55 blocks | Original | .8228 | .9592 | .2737 | .0000 |
| | Unguarded cut | .8681 | .9175 | .1272 | .0740 |
| | Guarded cut | .8645 | .9409 | .1697 | .0327 |
| | Guarded erosion | .8326 | .9580 | .2468 | .0013 |
| | Two-point watershed | .8239 | .8565 | .1085 | .1682 |
| PHerc. 139, 23 new blocks | Original | .8570 | .9650 | .2283 | .0000 |
| | Unguarded cut | .8728 | .9383 | .1626 | .0516 |
| | Guarded cut | .8871 | .9633 | .1695 | .0018 |
| | Guarded erosion | .8598 | .9580 | .2146 | .0132 |
| | Two-point watershed | .8637 | .8869 | .0771 | .1285 |
| PHerc. 1447, 18 blocks | Original | .8182 | .9673 | .2947 | .0000 |
| | Unguarded cut | .8223 | .8807 | .1694 | .1581 |
| | Guarded cut | .8446 | .9435 | .2184 | .0388 |
| | Guarded erosion | .8175 | .9656 | .2930 | .0017 |
| | Two-point watershed | .8502 | .8760 | .0915 | .1437 |

**The main comparison in this follow-up was inconclusive.** Trying the cut first and forcing a two-point watershed when it failed, versus using the same two-point watershed alone, changed mean F1 by +.0102 [−.0005, +.0240], +.0051 [.0000, +.0113] and +.0023 [−.0065, +.0147], respectively. The CLI defaults to leaving the decision open. Plain watershed had higher mean F1 than the abstaining guard on PHerc. 1447 and guarded erosion usually had fewer severe losses.

Against an unguarded cut, abstention changed F1 by −.0036 [−.0148, +.0080], +.0143 [−.0005, +.0340] and +.0222 [+.0068, +.0401]. On just the joined queries, the corresponding F1 changes were −.0099, +.0010 and +.0333, across 27, 9 and 6 blocks. These small samples cannot establish safe transfer. Additional points cannot detect leakage to a third layer, a bad annotation or an unobserved connection outside the box.

## Reproduction

Use the input caches from [reproduction](REPRODUCE.md). The third run uses the separate follow-up working directory, here named `../run139-fresh`. Keep per-query CSVs private. The scorer checks input hashes and matches the existing one-seed scores before comparing the new choices. It reuses saved PHerc. 139 primary predictions and recomputes the other candidates.

```sh
python -m evaluation.paired 139 ../run139 evidence ../q139.csv --jobs 2
python -m evaluation.paired 1447 ../run1447 evidence/second ../q1447.csv --jobs 2
python -m evaluation.paired 139extra ../run139-fresh evidence/followup ../q139extra.csv --jobs 2
python -m evaluation.paired_summary ../q139.csv ../paired139
python -m evaluation.paired_summary ../q1447.csv ../paired1447
python -m evaluation.paired_summary ../q139extra.csv ../paired139extra
```

To recount without source data, run the following for each of `139`, `1447` and `139extra`, choosing a fresh output directory.

```sh
python -m evaluation.paired_summary evidence/paired/139/block_means.csv ../recount-pair139 --blocks
```

Every eligible probe is the wanted point once. Choose the nearest eligible other-winding probe by Euclidean distance, breaking ties by C-order voxel index. Neither point contributes to the score. Use the original eligible probes remaining on the wanted winding for recall and those on all other eligible windings for the wrong-hit fraction. F1 uses those same remaining targets. No click can count as a hit. A deleted seed in the unconstrained comparison gets zero F1 and recall. Severe loss means that for this seed, recall fell at least 20 percentage points below the raw selection. Means average over seeds, then represented windings, then blocks. The joined subset uses only queries where raw foreground connected both marked points. Query counts are unweighted. CIs use 20,000 paired resamples of blocks, seed 128. They describe variation among these blocks. Related blocks share an acquisition and may share prediction-assisted references.

In [the tables](evidence/paired), `unconstrained` uses the original cut without consulting the second point. The two baselines `flat` and `edt` use flat and negative distance-to-background watershed priorities on the raw component. `cut_keep` and `erode_keep` keep the raw selection for scoring a refusal. The CLI writes no selection on refusal. `cut_flat` and `erode_flat` substitute a two-point flat watershed for unresolved queries. All paired methods retain original components when the points start apart. In each folder the files contain block means, summaries, paired differences and winding-group means with leave-one-group-out estimates. See [source terms](DATA.md) for the underlying scans and meshes.
