# How SheetCut separates local layers

## Follow intervals across the foreground

A shortest cut can trim a thin sheet instead of splitting a bridge. SheetCut first estimates which foreground belongs together. The local assumption is that, along a suitable axis, one winding intersects most rays at most once. This assumption works best for a small stack of thin, approximately parallel surfaces. A tight fold of one sheet can violate it.

1. Estimate local normals **from the original binary foreground**. Compute gradients after Gaussian smoothing at σ = 1 voxel. Average their outer products at σ = 4, normalize by trace and subsample every third voxel. Choose the coordinate axis closest to the dominant eigenvector of the mean tensor. Orient the local eigenvectors consistently relative to that axis.
2. Enumerate contiguous foreground intervals on rays parallel to the axis. At each interval midpoint interpolate the normal and estimate normal thickness as interval length times the axis cosine. Only cosines ≥0.4 and thicknesses ≤4.5 voxels seed the forest.
3. Candidate links join intervals on adjacent rays that overlap in depth. Let `d` be the absolute midpoint displacement projected onto their mean normal. Require `d < 1.4`. Visit candidates by increasing `d + 0.3 |t₁ − t₂| + 0.3 max(t₁, t₂)`, with stable tie ordering. Merge the two trees **only if their sets of ray addresses are disjoint**. This nonlocal constraint can reject a short link through a foreground weld.
4. Keep trees covering at least the greater of 64 rays and 3.5% of the projection area, rounded to nearest. Grow markers by a flat 26-neighbor watershed through the foreground. Disconnected unseeded pieces keep their own component IDs. Unknown voxels cannot be traversed. See [forest.py](sheetcut/forest.py).

## Check supporting CT and cut the boundary

For each contacting pair of provisional IDs, look along the same rays for consecutive, distinct foreground runs. Require a projected center distance of 4–24 voxels, an end-to-start offset ≤30, and no unknown voxel in the gap. On CT smoothed at σ = 0.8, compare the lowest gap intensity to the lower of the two nearby maxima. Each maximum looks up to six steps into its side, stopping two samples beyond the run. Require a drop of at least 10 gray levels and 15% of the box's 10th-to-90th percentile contrast.

Keep a boundary only with ≥40 eligible rays, ≥20 positive votes and ≥20% positive fraction. A rejected contact unites its two regions. Recompute interfaces after all unions. The evidence is pooled over a pair's entire footprint. Two peaks can come from one sheet. Votes **do not certify** the precise boundary, particularly at edges and close to unknown material. The method reads CT around unknown voxels while preserving their labels.

Each crossing of two different IDs forms an edge of a bipartite graph over touching 26-neighbors. Splitting the IDs requires deleting at least one endpoint per crossing. Solve minimum-weight vertex cover by integer maximum flow, separately per contacting pair. A source and sink connect to opposite sides with voxel capacities. Crossing capacities exceed the total endpoint capacity. Source reachability in the residual graph gives the cover. The union removes every cross-ID adjacency. This is exact per fixed pair. It gives no global optimum across multiway contacts, or guarantee the underlying partition is correct.

The default price is `1 + max(0, floor((CT − 75)/8))`, adapted from the [E06 candidate](https://github.com/NastyaVicodin/vesuvius-e06-candidate/tree/5f3503b4f04c5bf82c569999e714e05a90948fb2). That work solves a different manually constrained graph. We compare unit and intensity weights using identical proposed partitions. Roll back an entire initial component if any resulting ID would retain less than 92% of its original mass in its largest surviving 26-component. This protects component mass. Anatomy remains uncertain. The instance map precedes binary rollback. See [cut.py](sheetcut/cut.py).

## Growing beyond a fixed box

The [extension](sheetcut/extend.py) recomputes core components after applying the checked change list, then grows them simultaneously by flat watershed through 26-connected foreground in a larger context. Unreachable exterior components stay unassigned. A connected pick must follow one ID. Binarizing all IDs together defeats this step. Provisional growth can claim an unseen layer or stop early when a competing marker is nearer. The exterior test measures this explicitly.

## Development history

The first graph diffusion and periodic phase prototypes could leave a path across a single bad edge. They were discarded. On 15 scorable PHerc. 139 development blocks a hybrid CT and label tensor gave preliminary in-sample F1 .908 for the binary variant, while labeling geometry alone gave .919 for instances. These exploratory scores used a preliminary retrieval definition that included the seed. They are not directly comparable to the final results. We selected label-field orientation, CT refusal and optional intensity cost. We dropped a weaker-marker site variant that could delete about one fifth of a proposed layer. We froze the procedure locally before scoring the PHerc. 139 test. The second scroll, margin, extension, contact-profile and uncertainty checks are supplementary analyses.

The original contribution here is the combination of a constrained run forest, corroboration across observed gaps, an explicit 26-connected binary separator with rollback and a tested seeded-selection workflow. Structure tensors, graph cuts, region growing, watershed and the intensity cost all have prior art. [Source notes](DATA.md).
