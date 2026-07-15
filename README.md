# GD-SSM

Official notebook-based implementation of **Graph Diffusion State Space Models for
Spatio-Temporal Traffic Forecasting**.

GD-SSM integrates adaptive graph diffusion into recurrent state-space updates for lightweight
traffic forecasting. The repository contains the four main benchmark experiments, PeMS04
component ablations, dataset-specific configurations, processed-data documentation, and a PeMS04
checkpoint.

## Repository structure

```text
configs/                  Dataset-specific hyperparameters and reported metrics
data/                     Processed benchmark files and data documentation
experiments/main/         Main notebooks for the four datasets
experiments/ablation/     PeMS04 component-ablation notebooks
checkpoints/              Released or locally stored model checkpoints
requirements.txt          Python dependencies
```

Main notebooks:

- `experiments/main/pems04.ipynb`
- `experiments/main/pems08.ipynb`
- `experiments/main/metr_la.ipynb`
- `experiments/main/pemsbay.ipynb`

## Environment

The notebooks were created with Python 3.12 and PyTorch and were run on an NVIDIA RTX 3090 GPU.

```bash
python -m pip install -r requirements.txt
```

Open the notebooks with JupyterLab, Jupyter Notebook, or the VS Code notebook interface. Install a
CUDA-compatible PyTorch build when GPU training is required.

## Data

The experiments use four public traffic forecasting benchmarks:

| Dataset | Processed file | Shape | Split |
|---|---|---:|---:|
| PeMS04 | `data/pems04_processed.npz` | `(16992, 307, 3)` | 6:2:2 |
| PeMS08 | `data/pems08_processed.npz` | `(17856, 170, 3)` | 6:2:2 |
| METR-LA | `data/metr-la_processed.npz` | `(34272, 207, 3)` | 7:1:2 |
| PEMS-BAY | `data/pems-bay_processed.npz` | `(52116, 325, 3)` | 7:1:2 |

Each sample contains the normalized traffic value, time-of-day index, and day-of-week index.
Processed arrays are not redistributed and are excluded from Git. Obtain the raw benchmarks under
the original providers' terms and run `python data/process_data.py`; expected raw filenames,
processing details, and cross-platform content checksums are documented in
[data/README.md](data/README.md).

The executed notebook outputs are retained as archival records of the original runs. The reported
METR-LA and PEMS-BAY runs used the documented 7:1:2 split with legacy arrays whose normalization
statistics came from the first 60% of timestamps, which is wholly contained in the 70% training
split. The current preprocessing script uses the complete 70% training window. Consequently, a
fresh run regenerates those normalization lines and may differ slightly from the stored outputs;
the stored results have not been retroactively edited.

## Running an experiment

1. Generate the required processed NPZ file with `python data/process_data.py`, or place an already
   verified processed file under `data/`.
2. Check the corresponding YAML file under `configs/`.
3. Open the dataset notebook under `experiments/main/`.
4. Run the notebook from top to bottom.

All experiments use 12 historical steps to predict 12 future steps. The reported metrics use the
`target > 0` mask, and negative predictions are clipped to zero before evaluation.

The ablation notebooks under `experiments/ablation/` cover the full PeMS04 model, forward-only
scan, static adjacency, aligned bidirectional scan, removal of embeddings, graph diffusion,
spatial gating, temporal decoder, and FFN sharing.

## Reported main-model results

The following values are single-run point estimates under the dataset-specific fixed seeds recorded
in `configs/`.

| Dataset | Seed | MAE | RMSE | MAPE (%) | Parameters |
|---|---:|---:|---:|---:|---:|
| PeMS04 | 42 | 18.2996 | 29.9338 | 12.47 | 144,049 |
| PeMS08 | 42 | 13.9852 | 23.8318 | 9.32 | 136,305 |
| METR-LA | 43 | 3.1356 | 6.4791 | 8.87 | 84,719 |
| PEMS-BAY | 42 | 1.6207 | 3.8149 | 3.67 | 146,225 |

The strongest evidence is the PeMS04 accuracy--parameter trade-off. Results on the other datasets
are reported as competitive lightweight performance rather than universal state-of-the-art
accuracy.

## Checkpoint

The PeMS04 checkpoint is distributed with the
[v1.0.0 release](https://github.com/cfty1234H/GD-SSM/releases/tag/v1.0.0):

```text
checkpoints/GDSSM_sparseadj_pems04.pth
```

SHA-256:

```text
5fef6396a084bcad34db39dc6d55e46b83ba6abac7a194347ce056ef8583c5e8
```

The checkpoint is excluded from normal Git history. Download
[`GDSSM_sparseadj_pems04.pth`](https://github.com/cfty1234H/GD-SSM/releases/download/v1.0.0/GDSSM_sparseadj_pems04.pth)
from the release assets and verify its SHA-256 value before evaluation.

## Citation and licence

The source code is released under the [MIT License](LICENSE). The reproducibility package is
versioned as [v1.0.0](https://github.com/cfty1234H/GD-SSM/releases/tag/v1.0.0); the article citation
will be added when it becomes available. Benchmark datasets are not covered by the software
licence; their reuse remains subject to the terms of the original providers.
