# Data

The notebooks use processed versions of four public traffic forecasting benchmarks. Place the
required file in this directory before running an experiment.

| Dataset | File | Shape | Chronological split |
|---|---|---:|---:|
| PeMS04 | `pems04_processed.npz` | `(16992, 307, 3)` | 6:2:2 |
| PeMS08 | `pems08_processed.npz` | `(17856, 170, 3)` | 6:2:2 |
| METR-LA | `metr-la_processed.npz` | `(34272, 207, 3)` | 7:1:2 |
| PEMS-BAY | `pems-bay_processed.npz` | `(52116, 325, 3)` | 7:1:2 |

Each NPZ file contains `data`, `mean`, and `std`. The `data` array is organized as
`[time, node, channel]`; its channels are normalized traffic value, time-of-day index, and
day-of-week index. The notebooks cast the arrays to `float32` when loading them.

The processed arrays are intentionally ignored by Git. An authorized download or archive link will
be added before the repository is made public. Expected SHA-256 values are recorded in
`checksums.sha256` and can be checked from this directory with:

```powershell
Get-FileHash -Algorithm SHA256 *.npz
```

Dataset use and redistribution remain subject to the terms of the original providers.
