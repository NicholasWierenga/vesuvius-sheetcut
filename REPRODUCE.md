# Reproducing the evaluation

Use Python 3.12 and the pinned [requirements](requirements.txt) from the repository root. The recorded run used Python 3.12.16 on a Windows CPU. No account, training run or GPU is needed for the main experiment. Keep generated arrays and external repositories in sibling directories. Limit BLAS and OpenMP thread pools to one thread per process when using `--jobs`. Two jobs are suggested. Allow about 2 GB of working disk and several GB of RAM. The one-block [demo](README.md#try-it-on-one-block) is much smaller.

## First verify the tables offline

```sh
python -m pip install -r requirements.txt
python -m pytest -q
python -m evaluation.check evidence
```

This recounts the published results from per-block and per-pair records. It also prints the bootstrap sensitivity checks. To verify the underlying arrays, run the forward passes below. An independent AI reviewer also re-decoded M7 and probe inputs and checked the original stored outputs using component counts for nine methods on 55 blocks. That review did not independently retrain or run upstream inference. No human annotation review was performed.

## PHerc. 139 forward passes and reference scoring

The two `predict` commands use the same private directory. Run them sequentially so they can share the cache. Each verifies the plan if one already exists. [Location selection](evaluation/data.py) uses geometry coverage alone, six shuffled triplets with seed 49000 plus the first winding number, no overlaps, one-block buffer and CT chunk indices congruent to 0 or 2 modulo 3. Each CT cube lies in one 192³ M7 chunk. The primary run reads about 181 MB of public inputs. Median measured runtime of `propose` was 2.53 seconds per 128³ block with concurrent jobs. This excludes I/O, baselines, ablations and evaluation.

The comparison requires a local checkout of [vesuvius-sheet-tools](https://github.com/IyanDopico/vesuvius-sheet-tools) at the revision below. Review the code before executing it. The wrapper checks hashes of the four source files and runs the original patch CLI in a subprocess. It passes M7 as a 0/1 mask. No instance labels or probe locations are supplied.

```sh
git clone https://github.com/IyanDopico/vesuvius-sheet-tools.git ../sheet-tools
git -C ../sheet-tools checkout --detach cc1fb1429d62670f7dc00943932e90d0e6d31c8a
python -m evaluation.predict ../run139 ours --jobs 2
python -m evaluation.predict ../run139 upstream --scripts ../sheet-tools/scripts --jobs 2
python -m evaluation.score ../run139 ../reports139
python -m evaluation.figures ../run139 ../reports139/selection.png
```

Compare `../run139/plan.json` and `../reports139/inputs.csv` to the shipped [plan](evidence/plan.json) and [input hashes](evidence/inputs.csv). If source hashes change, use a fresh cache and investigate before interpreting the comparison. The scorer checks the local hashes of inputs and prediction arrays. Numerical differences can occur across platforms near eigensolver ties or watershed boundaries.

The table names `instances` and `geometry` denote partitions before binary cuts. `cut` and `unit_cut` re-label the physically edited mask with 26-connectivity. `dark_cut` removes the same number of positives by stable ascending CT. `six` uses 6-connected components. `erosion` regrows with EDT priority, using one 6-neighbor erosion, 26-connected cores, minimum size 64 and full connectivity. The names `off` and `on` are native upstream assignments. `off_cut`, `on_cut` and `erosion_cut` are our own cover conversions without rollback. Compare native instance IDs separately from binary edits.

## Optional follow-ups

```sh
python -m evaluation.halo ../run139 ../reports139
python -m evaluation.extension ../run139 ../reports139 --jobs 2
python -m evaluation.second ../run1447 ../reports139/second --jobs 2
python -m evaluation.check ../reports139
```

The first checks every primary recovery for bypasses after adding untouched margins. The second evaluates all 60 contexts using held-out outer probes. It requires about 156 MB more compressed prediction chunks if rerunning from scratch. The final forward pass uses the PHerc. 1447 named winding trio, a fresh cache and seed 1447, selecting 24 nonoverlapping boxes with the same spacing and coverage constraints. [Second plan](evidence/second/plan.json) · [Second inputs](evidence/second/inputs.csv). These tests are follow-ups to the original freeze. The secondary result is weak.

## Optional training-label check

Use only local inputs you are authorized to use, under the [data terms](DATA.md). Keep them outside this repository. Fetch the exact [errata CSV](https://raw.githubusercontent.com/Wittmoon/vesuvius-label-topology-audit/b1df126f0558a6e03ae3c97073374aa8ed5e38eb/data/errata.csv) as `../private/errata.csv`. For each entry in [label_sources.csv](evidence/label_sources.csv), place the corresponding file from [surfaces/kaggle](https://huggingface.co/buckets/scrollprize/datasets/tree/surfaces/kaggle) under `../private`, retaining the `images` and `labels` folders. The manifest includes SHA-256 digests. The public file pattern is `https://huggingface.co/buckets/scrollprize/datasets/resolve/surfaces/kaggle/{file}`. No unrestricted redistribution is assumed.

```sh
python -m evaluation.labels ../private ../local-review
python -m evaluation.inspect_site ../private E19
```

Compare the counts, the planted-control table and the E19 summary with [evidence](evidence). The local per-event CSV includes third-party review calls and stays private. Each event is prelocalized in a 64³ box shifted into bounds. Within each of 13 crops, the control sampler searches fixed-stride rays in X,Y,Z order away from the errata. It takes the first eligible pair of distinct global components, with at least 2,000 voxels each locally, facing foreground endpoints 3–9 voxels apart, no third component or unknown in the tube. It changes only background under a radius-four cylinder. CT and the intact control stay unchanged.

## Reproducibility record

To reproduce these raw hashes on another platform, normalize line breaks to CRLF before hashing. The local freeze preceded the PHerc. 139 test scoring. It is not an externally timestamped registration. Original file SHA-256 over UTF-8 bytes, with CRLF line endings for all three files and no final newline for the plan, was recorded as follows.

| File | SHA-256 |
|---|---|
| `sheetcut/cut.py` | `317836b679254d2d867347d4d839dbfa01476b0c392d827367f39e3496f07041` |
| `sheetcut/forest.py` | `fce28ecbc91e50036a636643478535d7c85d288cff17167a56f6ca85728246ce` |
| `evidence/plan.json` | `0a54b772b83f8a5d3f160a76b2f0f62dae59757f4a67540f8451aad873f1e5a4` |

Later changes added the command-line tools, tests, propagation study, secondary reader, figures, source-specific cache names and documentation. A possible w058 filename collision was checked by redownloading all three coordinates from both scrolls. The original caches were separate. The two sets matched their own sources and were different from one another. With the new names the primary rescoring and secondary rerun reproduced both sets of block, pair and summary tables exactly.

## Native bridge cutter comparison

This optional control requires Rust with edition 2024 and `u32::isolate_lowest_one`. We used rustc 1.101.0, x86_64-pc-windows-gnu. Rust 1.89 lacked that integer method. The adapter uses only the Rust standard library and the local upstream checkout. Review the upstream source and its license before executing. Work directories receive the minimal local source and executable. Retain the upstream MIT license with those generated files. The two `snap` invocations require the previous forward and scoring runs and verify cached file hashes.

```sh
git clone https://github.com/Ushioda-Riku/vesuvius-snap.git ../vesuvius-snap
git -C ../vesuvius-snap checkout --detach 48a5eb032a7fd4e847b49d449e13e906918995c6
python -m evaluation.snap ../vesuvius-snap/src ../run139 ../reports139 --jobs 2
python -m evaluation.snap ../vesuvius-snap/src ../run1447 ../reports139/second --second --jobs 2
python -m evaluation.snap_controls ../run139/snap-original/adapter --order ../run139/snap-sensitivity/adapter
python -m evaluation.check ../reports139
```

On Windows append `.exe` to both adapter paths in the synthetic test. The adapter pins the three Rust source hashes after normalizing line endings. It removes the streaming wrapper and its two imports, then calls the native numerical core. The original and sensitivity versions are built separately. Read the [method settings and limitations](COMPARISON.md). The additional controls were run after the initial study.

## Additional same-scroll follow-up

```sh
python -m evaluation.newscroll ../run139-fresh
```

A fresh directory is important. The [driver](evaluation/newscroll.py) reconstructs the locally specified plan, checks its SHA-256 and retrieves about 132 MB. It produces separate local and exterior results. To check input identity during retrieval place a copy of [inputs.csv](evidence/followup/inputs.csv) in that directory first. The original plan hash is `35226a729c156f1307a450174ee3ac51adc367ff255b81a65c4a24245bb5f9ad` (UTF-8 JSON, LF, no final newline). No changes were made to the original solver or endpoints. We selected four locations per winding trio and Z band, excluding even the possible margin object keys of 82 previous blocks. See [results](RESULTS.md#new-locations-on-the-same-scroll).

## Cost and reproducibility checks

For an optional fresh-process benchmark after `predict ours` and `extension`, run `python -m evaluation.profile ../run139`. On Windows install `psutil==7.2.2` alongside the other dependencies. One numerical thread, one process per measurement and the first five primary plan entries were used. The script checks outputs against saved masks, summaries and probe scores. It prints CSV to standard output.

| Operation | Median wall seconds | Median process CPU seconds | Median peak working set |
|---|---:|---:|---:|
| Raw 26-connected labeling | .039 | .031 | 91.5 MiB |
| Erosion + regrow | 1.389 | 1.078 | 188.7 MiB |
| SheetCut proposal + edited components | 3.688 | 2.891 | 210.9 MiB |
| Plain flood using saved cut, 192³ | .143 | .109 | 119.7 MiB |
| Competing growth using saved cut, 192³ | .876 | .812 | 266.8 MiB |

This small [post-hoc timing sample](evidence/profile.csv) used a shared Windows machine, Intel Core Ultra 9 275HX. Peak working set includes the interpreter, imported libraries and inputs through computation. Timings exclude launch, imports, input decoding, output checks, probe scoring and file writes. They include producing the labels reusable across seeds. The maximum observed memory was 246.4 MiB for the 128³ proposal plus components and 267.5 MiB for competing growth.

A separate masked replay selected plan indices 12, 52 and 47 with NumPy seed 319, saved predictions before loading references, and reproduced all three masks and instance maps exactly. An independent connected-component implementation reproduced 36 probe metrics and 27 pair outcomes over 187 anchors. One selected example was already known as the largest gain. This was an AI implementation check and does not supply independent anatomical truth.
