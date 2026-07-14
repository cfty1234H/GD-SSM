# Data preparation

The processed benchmark arrays are not redistributed in this repository. Obtain the raw datasets
from their original providers under the applicable terms, place the expected files under
`data/raw/`, and run the public processing script.

## Expected raw files

| Dataset | Raw file | Required content |
|---|---|---|
| PeMS04 | `raw/PEMS04.npz` | `data` array shaped `(16992, 307, feature)` |
| PeMS08 | `raw/PEMS08.npz` | `data` array shaped `(17856, 170, feature)` |
| METR-LA | `raw/vel_metr_la.csv` | timestamp column followed by 207 node-speed columns |
| PEMS-BAY | `raw/vel_pems_bay.csv` | timestamp column followed by 325 node-speed columns |

Raw files remain subject to the licences and access terms of their original providers. They are
ignored by Git and are not covered by the GD-SSM software licence.

## Generate the processed files

From the repository root, run:

```bash
python data/process_data.py
```

Use another raw or output directory when needed:

```bash
python data/process_data.py --raw-dir /path/to/raw --output-dir /path/to/output
```

A subset can be generated with, for example:

```bash
python data/process_data.py --datasets pems04 pems08
```

The script creates:

| Dataset | Output | Shape |
|---|---|---:|
| PeMS04 | `pems04_processed.npz` | `(16992, 307, 3)` |
| PeMS08 | `pems08_processed.npz` | `(17856, 170, 3)` |
| METR-LA | `metr-la_processed.npz` | `(34272, 207, 3)` |
| PEMS-BAY | `pems-bay_processed.npz` | `(52116, 325, 3)` |

Each output contains three keys: `data`, `mean`, and `std`. The `data` channels are normalized
traffic value, time-of-day index in `[0, 287]`, and day-of-week index in `[0, 6]`.

The global `mean` and `std` are computed from each dataset's training split: the first 60% of time
steps for PeMS04 and PeMS08, and the first 70% for METR-LA and PEMS-BAY. These fractions match the
train/validation/test splits applied by the experiment notebooks, so validation and test
observations never contribute to normalization statistics. Missing or infinite input values are
rejected; recorded calendar timestamps are retained when constructing temporal features.

## Verification

`process_data.py` automatically compares the generated arrays with `content_checksums.sha256`.
These canonical digests include every array name, dtype, shape, and value and are stable across
operating systems. The script also prints the NPZ file-level SHA-256, which can differ across
platforms because NPZ is a ZIP container with platform metadata.

The processed NPZ files are ignored by Git. Place them directly in `data/` before running the
training or evaluation notebooks.
