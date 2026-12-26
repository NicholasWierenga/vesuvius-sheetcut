# What a seed can retrieve

This is a sparse connectivity test on real published predictions. A seed should retrieve other probes on its winding without retrieving probes from another. A small isolated fragment that never leaks can still fail badly by losing its own winding.

## Primary result on PHerc. 139

The fixed evaluation sampled 60 nonoverlapping 128³ blocks in six groups of three windings. Fifteen of 16 development blocks were scorable and used for method choices. The evaluation uses different windings and a disjoint Z range. Only mesh coverage informed placement. See [selection rules](PROTOCOL.md), [block plan](evidence/plan.json), [method table](evidence/summary.csv) and [pair outcomes](evidence/pairs.csv).

| Local method | Seed F1 | Own recall | Other separated | Recovered / 36 | Damaged / 101 |
|---|---:|---:|---:|---:|---:|
| Original M7, 26-connected | .8200 | .9592 | .7254 | 0 | 0 |
| Original M7, 6-connected | .8250 | .9584 | .7392 | 2 | 0 |
| Erode, then regrow | .8339 | .9535 | .7713 | 6 | 0 |
| Sheet-tools OFF | .6993 | .7132 | .8844 | 4 | 38 |
| Sheet-tools ON | .5217 | .4663 | .9388 | 1 | 89 |
| SheetCut geometry IDs | .8649 | .9147 | .8724 | 15 | 6 |
| SheetCut CT-gated IDs | .8649 | .9147 | .8724 | 15 | 6 |
| SheetCut binary, unit cost | .8662 | .9175 | .8700 | 15 | 4 |
| **SheetCut binary, intensity cost** | **.8662** | **.9175** | **.8692** | **15** | **4** |

The comparison uses a pinned [vesuvius-sheet-tools](https://github.com/IyanDopico/vesuvius-sheet-tools/tree/cc1fb1429d62670f7dc00943932e90d0e6d31c8a) patch entry point on the same 128³ prediction blocks. OFF uses EDT watershed and salience merging. ON adds CT ridge splitting. The upstream patch workflow was designed for labeled patches. These scores apply to this task, patch size and input. Their high separation can coincide with heavy fragmentation. The simple erosion comparator regrows one-step eroded markers of at least 64 voxels by distance watershed. It has fewer recoveries and no damaged controls here. It is a useful lower-risk alternative.

We subsequently ran the closest compatible native bridge-removal code, [vesuvius-snap](COMPARISON.md). On the same boxes, its isolated cutter yielded .8170 F1 and .9554 own recall, with zero of 36 dominant-pair recoveries and two damaged controls. The comparison includes full snapping, an argument-order sensitivity test and separate addition/removal counts.

**How to read the table**

- We took unique rounded vertices per winding within the two-voxel interior and used only exact M7 hits. Of 7,621 original nodes, 4,431 landed on foreground. No snapping to predictions. Exclude coordinate collisions, then require ≥5 probes per winding and ≥2 eligible windings per box. This left 4,296 probes in 55 blocks. The other five count toward cost. This procedure misses off-mask errors and leakage onto unprobed sheets.
- For every seed, use all other original eligible probes on its winding as positives. Retrieve probes with the same nonzero ID, or in the same component after binary changes. Count a deleted seed as F1 and recall zero. Other-winding separation requires different IDs and both endpoints present. Average across seeds per winding, then windings per box, then boxes. The [figure](evidence/selection.png) includes the seed in its illustrative counts.
- A winding is concentrated if one nonzero component holds ≥80% of its original probes. A merge is a pair with a shared dominant component, a control a pair with distinct dominant components. A recovery requires both still concentrated and now distinct. Damage means a control no longer meets that condition. All four damaged controls became uncertain, with no new shared dominant ID. Of 36 initial merges, 15 separated, 11 stayed merged and 10 became uncertain. Other initially uncertain pairs are logged separately. Pairs in a block are correlated.

**Magnitude and cost.** Relative to unedited 26-connectivity, 13 blocks improved, 5 worsened and 37 tied. The 15 recoveries span 10 blocks. The mean F1 gain of .0462 remains .0316 after dropping the two largest gains. Mean changes in each of the six winding groups were positive (.009 to .107). Weighting blocks by probe count gives .8333 to .8753. Of 23,349,028 foreground voxels, 96,507 were proposed for deletion (0.413%) in 35/60 boxes. Mean probe presence was 99.866%, with lower within-winding recall at 91.75%. Presence alone is insufficient. Two blocks had a rollback. Equal-budget darkest deletion recovered zero pairs. The erosion partition converted to a seam costs 1,078 deletions and recovers six pairs.

**A high-cost failure.** Block 18-26-33 lost 36,017 foreground voxels, 37% of all primary removals. All 20 contacts passed the evidence check. Own recall fell from 1 to .355, F1 from .478 to .407, and three merged pairs became uncertain. In a post-hoc check across the primary and PHerc. 1447 studies, five of six scorable blocks losing more than 1% of foreground worsened in F1, compared with five of 38 with smaller nonzero edits. The exception was the largest gain on PHerc. 1447. Inspect edit burden during review. These observations cannot validate a safety threshold.

**Where the benefit comes from.** Geometry alone and CT-gated IDs had identical probe scores. Across 201 candidate contacts, 184 met the ray count, 180 passed the CT gate and 175 survived grouping. Unit cost removed 93,222 voxels and scored .86622, compared with .86620 for the default. The test supports the grouping and local separation approach. It supplies no evidence that intensity cost is better. Use `propose(ct, labels, cost="unit")` for the less expensive deletion set.

**Uncertainty.** A descriptive paired bootstrap of blocks gives a 95% interval for the default F1 gain of [.0161, .0799] against original and [.0089, .0577] against erosion. These intervals resample observed blocks, with 20,000 draws and seed 128, and cannot establish independence across scrolls. The mesh annotations can include prediction assistance, errors, inpainting or misregistration. The tests measure agreement with those references. They cannot establish true boundaries, supervision quality, or improvement in a trained model.

## What happens outside the box

Only 6, 5 and 4 of 15 recovered pairs remained separated when the original mask was restored around them at margins of 8, 16 and 32 voxels. The four survivors came from two boxes. A patch edit cannot resolve bypasses it cannot see. [All bypass checks](evidence/halo.csv).

In a **post-hoc** test, we grew all core components simultaneously into the surrounding mask. They keep distinct IDs. This makes local picks usable across a larger window without making new physical cuts. The score uses the original inner seeds and 5,694 additional on-mask winding probes strictly outside the 128³ core in a 192³ window, in 55 scorable blocks. Require at least five inner and five outer hits on each of two windings. Wrong hit rate is the fraction of other-winding outer targets reached. Lower is better.

| Propagation to the exterior | Outer F1 | Own recall | Wrong hits |
|---|---:|---:|---:|
| Unrestricted flood, original | .7757 | .9569 | .3748 |
| Unrestricted flood, local cut | .7839 | .9477 | .3452 |
| Competing growth, original | .8070 | .9304 | .2694 |
| Competing growth, local cut | .8319 | .8612 | .1227 |

With competing growth held fixed, cuts improved 12 blocks and worsened 7. Mean F1 change +.0249 has a descriptive interval of [−.0022, +.0560]. With cuts held fixed, competing growth improved F1 by .0480 [.0143, .0839]. Both changes sacrifice own-winding recall. Exterior IDs remain provisional and do not repair the larger binary volume. [Per-block exterior scores](evidence/extension.csv).

## New locations on the same scroll

After the earlier exterior results, we specified a follow-up locally before retrieving new CT and M7 chunks. The unchanged solver and scoring functions were tested on 24 more PHerc. 139 blocks across w046–048 and w049–051, with three Z bands. None of the 192 M7 chunks in these enlarged contexts overlapped the earlier regions. The driver was revised after download. This is a new sample on the same specimen with related annotation and prediction sources.

**Matched exterior endpoint.** Of 24 boxes, 23 had enough probes. With competing growth on both arms, we scored 1,539 seeds against 2,258 eligible outer probes. F1 was .8638 before cuts and .8754 after. The difference +.0115 has a descriptive 95% paired-block interval [−.0236, +.0527]. Three improved, three worsened, 17 tied. Dropping the largest gain reversed the mean difference to −.0031. Wrong hits fell .2091 → .1460, own recall .9420 → .9088. Only one of the six strata showed a positive mean change.

**Secondary local endpoint.** With 1,546 probes, F1 moved .8544 → .8708, difference interval [−.0225, +.0675]. Four of 11 merges recovered in just two blocks, and four of 42 controls lost concentration. The gains remain inconclusive. [Plan](evidence/followup/plan.json) · [Overlap](evidence/followup/overlap.json) · [Effects](evidence/followup/effects.json) · [Summary](evidence/followup/summary.csv)

## Transfer to PHerc. 1447

This separate follow-up used the unchanged solver, 24 mesh-selected blocks and only w058, w060 and w062. These are nonconsecutive and miss possible intervening-sheet errors. Of 18 scorable blocks with 706 probes, **two improved and five worsened**. Mean F1 moved .8147 → .8203, difference interval [−.0362, +.0633]. Same-winding recall fell .9673 → .8807. There were 4/16 recoveries and 2/21 damaged controls. Dropping the best block gives a negative mean change of −.0185. Weighting by probes gives .8301 → .8282. **The primary gain did not transfer reliably.** [Separate summary](evidence/second/summary.csv).

## What happened on real training labels

The [updated errata](https://github.com/Wittmoon/vesuvius-label-topology-audit/blob/b1df126f0558a6e03ae3c97073374aa8ed5e38eb/data/errata.csv) are one reviewer's calls, 19 CUT, 11 FILL, 3 UNCLEAR. E01–15, including the crops with six prior proposals, were development. E16–33 use 13 other crop IDs. Some class information was visible in an external review. This is a reserved test of prelocalized sites. It provides neither a blind classification test nor voxel truth. The [existing audit](https://github.com/ScrollPrize/villa/pull/2147) and fill veto can prevent filling a real gap. They cannot remove an existing foreground bridge.

Only **one** of eight held-back CUT sites received an edit within 16 voxels of its center. No edits occurred at the eight FILL or two UNCLEAR sites. All ignore labels remained untouched. In E19, 23 removals separated a 13,177-voxel component into 896 and 12,258 voxels in the entire crop at both 6 and 26 connectivity. The small component may be a detached fragment. Of 300 eligible neighboring rays, 257 met the CT test. A stricter post-hoc check of the 16 directly edited profiles found just five with both flanks rising by ≥10 gray levels within six samples and none by ≥20. The unit-cost cover also disconnected the pair. **This is insufficient evidence to adopt E19 as an anatomical correction.** [Review totals](evidence/review_counts.json) · [E19 follow-up](evidence/E19.json)

We also inserted a known radius-four bridge between already separate connected components on unmodified CT, away from the review centers, where the sampler found two large components. Nine of 13 crops qualified. With the original components as reference, all nine became separate again with ≥95% of each concentrated in its own component, with zero original foreground deletions. No clean twin was edited. Only 596 of 3,434 added voxels were removed. Unit and geometry variants tied on connectivity. Erosion and equal-budget dark removal restored none. These deliberately planted, favorable defects test connectivity. Exact mask restoration and a natural repair rate remain unmeasured. The component IDs are mask identities without verified anatomy. [All planted controls](evidence/planted.csv)
