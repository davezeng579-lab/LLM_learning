# Training Logs

`run_demo.sh` writes one timestamped training log here for each run:

```bash
logs/train_YYYYMMDD_HHMM.log
```

Each log includes `step`, `loss`, `grad_norm`, checkpoint paths, and the final generation sample.

