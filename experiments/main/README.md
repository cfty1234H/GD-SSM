# Main experiments

Each notebook contains the complete model, training loop, evaluation code, and dataset-specific
settings for one benchmark.

| Notebook | Dataset |
|---|---|
| `pems04.ipynb` | PeMS04 |
| `pems08.ipynb` | PeMS08 |
| `metr_la.ipynb` | METR-LA |
| `pemsbay.ipynb` | PEMS-BAY |

Place the corresponding processed NPZ file under `../../data/`, open the notebook, and run all
cells from top to bottom. Checkpoints are written under `../../checkpoints/`. The reported
single-run settings and final metrics are summarized in the matching YAML file under
`../../configs/`.
