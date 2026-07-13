# PeMS04 ablations

These notebooks use the PeMS04 data split and training protocol while changing one model component.

| Notebook | Variant | MAE | RMSE | MAPE (%) |
|---|---|---:|---:|---:|
| `fullmodel.ipynb` | Full GD-SSM reference | 18.2996 | 29.9338 | 12.47 |
| `forwardonly.ipynb` | Forward scan only | 19.4590 | 32.1712 | 13.35 |
| `staticgraph.ipynb` | Static adjacency | 18.6374 | 30.6883 | 12.67 |
| `timeallined.ipynb` | Aligned bidirectional scan | 18.3627 | 30.1398 | 12.77 |
| `woemb.ipynb` | Without temporal, day, and node embeddings | 22.6896 | 35.8056 | 15.44 |
| `wographdiffusion.ipynb` | Without graph diffusion | 18.5251 | 30.1693 | 12.61 |
| `wosg.ipynb` | Without the spatial gate | 18.4223 | 30.1073 | 12.57 |
| `wosharedffn.ipynb` | Per-layer FFNs instead of the shared FFN | 18.4115 | 30.0815 | 12.31 |
| `wotempoaldecoder.ipynb` | Without the temporal decoder | 18.4024 | 30.0777 | 12.53 |

Place `pems04_processed.npz` under `../../data/` and run a notebook from top to bottom. Ablation
checkpoints are written under `../../checkpoints/ablation/`; the full-model checkpoint uses
`../../checkpoints/GDSSM_sparseadj_pems04.pth`.

The table reports the fixed-seed single-run point estimates associated with these notebooks.
