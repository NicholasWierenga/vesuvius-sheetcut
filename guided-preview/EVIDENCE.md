# What did the continuation point change?

A third, correctly placed marker prevented some costly cuts on already joined sheets. It also rejected good local selections. **Mean F1 went down on PHerc. 139 and up on PHerc. 1447 relative to the two-point rule.** Restrict use to an operator reviewing a local region. The study simulates accurate marks using sparse reference geometry. It cannot estimate whether a person will place them correctly.

## Fresh locations on two known scrolls

The locations and comparison rules were fixed locally before inspecting the new CT, mask or probe hits. This was an additional guided study after earlier single-seed and automatic filtering experiments. We reused the original binary solver unchanged. No new classifier, threshold tuning or automatic guard entered this study. The fixed [plan](benchmark/plan.json) covers 50 + 24 regions of size 128³. Each core plus 32 voxels on all sides uses separate prediction chunks, disjoint from earlier project samples. See [region selection](benchmark/INPUTS.md). These are fresh regions within two previously studied specimens, with related acquisition, predictions and reference traces.

| Scroll | Blocks with eligible queries | Joined seeds | With usable continuation | Matched subset |
|---|---:|---:|---:|---:|
| PHerc. 139 | 25 / 50 | 668 | 659 | 56 |
| PHerc. 1447 | 10 / 24 | 301 | 300 | 25 |

[Availability for all regions](results/availability.csv) includes those without a query. The experiment deliberately targets joined seeds. It does not measure prevalence, performance on every region or specificity in already separate sheets.

### Local selection, all eligible triples

An offer means the rule would show the split as a possible choice. No person accepted any of these evaluations. Refusals receive the original unedited selection in every score. Counts are pooled over queries. F1 averages equally over seeds within each winding, then windings per block, then represented blocks per scroll.

| Scroll | Rule | Offers | Severe losses | Gains ≥ .10 | Foreign hits among offers | F1 |
|---|---|---:|---:|---:|---:|---:|
| 139 | Original | 0 | 0 | 0 | — | .5496 |
| 139 | Keep and exclude | 255 | 42 | 241 | 30 / 255 | .6254 |
| 139 | Add protect | 225 | 16 | 218 | 20 / 225 | .6194 |
| 1447 | Original | 0 | 0 | 0 | — | .5147 |
| 1447 | Keep and exclude | 127 | 55 | 80 | 59 / 127 | .6259 |
| 1447 | Add protect | 89 | 21 | 69 | 35 / 89 | .6370 |

The pilot thresholds were to halve the severe count, retain at least half of the number of large gains and offer a selection for at least one quarter of **joined** queries on each scroll. Observed offer rates were 225/668 and 89/301. Both met the three count thresholds. Severe losses among offers remained 7.1% and 23.6%. On 1447, 39.3% of the offers still reached at least one unmarked foreign point. Loss, leakage and gain events can overlap. A higher F1 can hide loss of a legitimate continuation.

For the paired block-mean F1 difference, three marks minus two, the descriptive 95% bootstrap intervals were −.00596 [−.01281, −.00020] on 139 and +.01106 [+.00173, +.02235] on 1447. Only four blocks on each scroll changed mean F1. We resampled paired block differences with replacement 20,000 times, NumPy generator seed 128, percentile endpoints. The intervals do not capture between-scroll variability or annotation uncertainty. Many prompts use the same branches, shared surfaces and marks. Treat them as correlated.

[Summary](results/all_summary.csv) · [Block scores](results/all_blocks.csv) · [Paired differences](results/all_diff.csv)

### Comparison with three-mark watershed

One query per available block and wanted winding was fixed by the smallest SHA-256 of the UTF-8 block name, comma and keep index. All methods here use precisely the same remaining probes. The erosion arm is also tabulated on all eligible triples in the full summary CSV.

| Local method | 139 F1 | Offers / 56 | Severe | 1447 F1 | Offers / 25 | Severe |
|---|---:|---:|---:|---:|---:|---:|
| Original | .5502 | 0 | 0 | .5245 | 0 | 0 |
| Erode and regrow | .5532 | 1 | 1 | .5636 | 2 | 0 |
| Flat marker watershed | .5675 | 48 | 18 | .6797 | 25 | 5 |
| Negative distance watershed | .5807 | 44 | 3 | .5646 | 20 | 2 |
| Three-mark binary proposal | .6215 | 14 | 2 | .6636 | 9 | 1 |
| Proposal then flat fallback | .6032 | 48 | 19 | .7143 | 25 | 6 |

The protected proposal offered fewer selections. Its paired mean difference from flat watershed was +.0541 [−.0067, +.1118] on 139 and −.0161 [−.0785, +.0513] on 1447. The fallback arm tries a flat basin when there is no protected cut. It increased mean F1 relative to flat on both scrolls but added a severe loss in each. The hybrid is included only as a benchmark. The viewer offers only the binary proposal.

**Outside paths dominate at larger scope.** We applied each local cut only to the original component at the keep marker, left the 32-voxel border unchanged and flooded the entire 192³ volume. We scored the same core probes and used an unedited expanded flood on refusal. Protected offers fell to 58/659 and 0/300. Of the 58, 23 reached foreign probes. On the matched subset, the expanded three-mark rule offered 1/56 and 0/25 with F1 .5455 and .4922. Flat watershed recomputed over the larger region achieved .5581 and .6550. A larger margin can expose more bypasses. The viewer measures extra core voxels reached in a supplied margin and still exports only a clipped local pick.

[Matched summary](results/matched_summary.csv) · [Block scores](results/matched_blocks.csv) · [Paired differences](results/matched_diff.csv)

## Procedure and limits

1. Use original TIFXYZ winding vertices lying in the two-voxel interior before rounding. Round to nearest even. Keep unique exact original M7 foreground hits. Discard coordinates shared between windings, then require at least five probes per winding and two eligible windings. Mesh probes are sparse, may reflect prediction-assisted tracing and can miss sheet errors. PHerc. 1447's three reference traces skip intermediate turns.
2. For each keep point K, find the nearest foreign probe X in Euclidean voxel distance. Require a common initial 26-connected component. Select P on K's winding within the same component, at least 32 voxels from K and closest in distance to 64 voxels. Ties use the lower C-order ZYX index. Neither the cut nor the position of X selects P. All three supplied points are excluded from scoring every method, including two marks and unedited.
3. The original proposal estimates a sheet-normal axis from the foreground, groups overlapping intervals on neighboring rays subject to at most one interval per ray in a group, and grows those markers by watershed. It pools CT trough votes at gaps, joins unsupported contacts and solves a weighted vertex cover over 26-neighbor contacts between remaining groups. A component rolls back if any group would retain under 92% of its mass in one piece. [Forest](sheetcut/forest.py) · [CT checks and cover](sheetcut/cut.py). This geometry can split a genuine hairpin. Nearby trough votes do not establish a dark seam at the exact contact. The viewer separately flags cut islands with median CT at least the median of adjacent retained voxels from that component. These warnings do not modify the algorithm. This study does not isolate the value of intensity weighting.
4. Two marks require both K and X to survive in different components. Three additionally requires P in K's surviving component. Erosion uses a single binary erosion, retains markers of at least 64 voxels and regrows on negative Euclidean distance. The marker watersheds seed K and P with one ID and X with the other on the original component. They require a connected K-to-P basin excluding X. Failed conditions always restore the original K selection.
5. Let TP count selected remaining probes on K's winding and FP selected remaining foreign probes. With N wanted and M foreign probes, F1 = 2 TP / (N + TP + FP), recall = TP / N and wrong-hit rate = FP / M. Severe means a recall drop of at least .20 relative to the original. Gain means an F1 increase of at least .10. Leakage means any FP. These outcomes assess seeded retrieval on original hits, with no dense ground truth. They cannot demonstrate improved training labels, downstream model accuracy, an anatomically correct cut or a generally safe rule.

## Recompute from the public inputs

From the kit directory after installing [requirements](requirements.txt), use two external paths. The full [input manifest](benchmark/inputs.csv) contains 765 files totaling 412,775,808 bytes. Only the first command can download anything. A local cache can start at the second command. Run without Python optimization.

```sh
python benchmark/replay.py benchmark/inputs.csv ../../study-cache
python benchmark/replay.py benchmark/inputs.csv ../../study-cache --verify-only
python -m benchmark.score ../../study-cache ../../study-results --jobs 2
```

The scorer verifies the cache, reconstructs the prompts, reruns the proposals, controls and larger floods, and compares all seven output tables to the distributed tables at absolute tolerance 1e−12. The output folder must be new. Use `--jobs 1` for lower memory use. Later library versions can change watershed tie ordering. [Input and provenance details](benchmark/INPUTS.md) · [Scorer](benchmark/score.py) · [Controls](benchmark/controls.py) · [Prompt selection](benchmark/prompts.py)
