# Data behind RESULTS.md

Small per-run files, enough to redo the statistics of the December rounds without Modal.

| Folder | Content |
|---|---|
| `mbpo_training/<run>/` | Training curve (`metrics.csv`) and settings (`config.json`) of every MBPO agent |
| `fixed_starts/<run>.csv` | Frozen-model tests scored from fixed start states, one row per checkpoint, model and policy |
| `mbpo_refit/<run>_e<checkpoint>_hz_rf<width>/` | Held-out error of the models refitted on the same data (`e` at the end = 5 members) |
| `dreamer_train_ratio.csv` | DreamerV3 gap and return at train ratio 256, 512 and 1024 |
| `figures/` | Figures made from these files |

The full download (2.6 GB) is made with `scripts/sync_results.py`. Checkpoints stay on Modal.
