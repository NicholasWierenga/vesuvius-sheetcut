# Reproducing the 74-region benchmark inputs

The [fixed plan](plan.json) identifies 50 regions on PHerc. 139 and 24 on PHerc. 1447. The [source manifest](inputs.csv) gives each public object’s HTTPS URL, relative cache path, byte count and SHA-256 digest. The plan and manifest contain no image arrays or individual query marks.

## Fetch or verify

Run these commands from the project root. Replace `ABSOLUTE_CACHE` with a directory outside the checkout. Keep `plan.json` beside `inputs.csv`. Fetching requires Python and `requests` from the project requirements. Offline verification uses only the Python standard library.

```sh
python benchmark/replay.py benchmark/inputs.csv ABSOLUTE_CACHE
python benchmark/replay.py benchmark/inputs.csv ABSOLUTE_CACHE --verify-only
```

The first command retrieves missing files and checks existing ones. It stops if a cached file differs. Keep that file for investigation or choose a fresh cache. The second command neither connects to the network nor writes to disk. Both commands verify the plan and manifest, check that their file sets agree and validate each requested object. The default is one worker. Use `--jobs 2` for two concurrent requests at most.

| Scope | Files | Bytes |
|---|---:|---:|
| Core CT, core M7 predictions and reference meshes | 247 | 235,470,453 |
| Additional M7 chunks for 32-voxel margins | 518 | 177,305,355 |
| Full benchmark | 765 | 412,775,808 |

Add `--core-only` to either command to skip the exterior chunks. Use the full cache for the margin comparison. A successful complete check ends with `Verified 765 files and 412,775,808 bytes.`

## Provenance and coordinates

The Vesuvius Challenge [public data collection](https://registry.opendata.aws/vesuvius-challenge-herculaneum-scrolls/) includes both ESRF Grenoble scans and their surface reconstructions under [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/). We used the public S3 objects on 25–26 December 2026 UTC. Source data retain their own license.

| Specimen | Level-0 volume | Voxel size | Mesh groups |
|---|---|---:|---|
| [PHerc. 139](https://scrollprize.org/data_browser/PHerc0139) | `20250728140407` | 9.362 µm | 025–027, 028–030, 031–033, 035–037, 040–042, 043–045, 046–048, 049–051, 054–056, 057–059 |
| [PHerc. 1447](https://scrollprize.org/data_browser/PHerc1447) | `20250521151220` | 8.640 µm | 058, 060, 062 together |

Each `index` in the plan is a CT chunk coordinate in Z, Y, X order. Multiply by 128 to get its level-0 voxel origin. Each `group` lists the three winding IDs used as reference probes. The TIFXYZ coordinate arrays hold absolute voxel positions in the named volume. Stack the Z, Y and X values in that order and subtract the origin. The surface-grid spacing does not multiply the stored positions.

Under each specimen directory, `data/` contains 128³ CT chunks, core 192³ prediction chunks and the three TIFF arrays per reference mesh. The `halo/` directory contains the other prediction chunks needed for a 192³ context centered on the core. These are the published [M7](https://huggingface.co/scrollprize/surface_m7_nnunet) level-0 binary predictions, release `20260413222639`, threshold 0.2. The cache requires no model weights or inference. The full manifest lists 74 CT chunks, 592 M7 chunks and 99 mesh files.

## How locations were selected

We fixed locations from mesh coverage before inspecting CT values, foreground hits or cut outcomes at these locations. Each candidate had at least 20 original vertices from each assigned mesh in the half-open local box [2, 126) on every axis. Each core fit inside one M7 chunk. Each complete context lay within the volume.

We excluded every candidate whose 32-voxel margin or core would use an M7 chunk from the corresponding enlarged boxes at 190 earlier PHerc. 139 locations or 60 earlier PHerc. 1447 locations. The surviving candidate list had 2,871 winding-group and location combinations for PHerc. 139 and 86 for PHerc. 1447. Some coordinates qualified for multiple groups.

Within each specimen, we shuffled queues using NumPy’s default random generator with seed 26122026 plus the specimen number. PHerc. 139 used one queue per winding triplet and five locations per triplet. PHerc. 1447 used Z-index bands 80–87, 88–95, 96–103 and 104–111 with quotas 3, 7, 7 and 7. We visited queues in ascending order over successive rounds, skipping shared prediction chunks. The resulting 74 contexts share no M7 objects with one another or earlier contexts. Every pair within a specimen has at least 64 voxels of clearance on at least one axis after including both margins. The distributed plan fixes the exact draw.

These are fresh regions of two previously studied scrolls. The acquisition, prediction model and winding traces are shared with earlier work. [Prediction-assisted tracing and manual corrections](https://scrollprize.org/assets/files/main-v2-98b1a7fff58d0049f34420d914d1b063.pdf#page=22) make the meshes approximate identity references. The three named windings on PHerc. 1447 skip intervening turns. Availability of a simulated query is a separate condition from geometric eligibility, so the full plan retains blocks without a usable query.

## Fixed identities

The replay utility checks the SHA-256 of both UTF-8 files after normalizing line endings to LF. Raw CSV byte hashes can differ across checkouts.

| File | SHA-256 after LF normalization |
|---|---|
| `plan.json` | `6bb83e2534af94f9ecf35877bedf6aca4b7da27da473c93448293d91a58ff11d` |
| `inputs.csv` | `218e0596428e27856e66f8b20cd92e828a99bfd891a10b52de4e6751f4cd8a0b` |
