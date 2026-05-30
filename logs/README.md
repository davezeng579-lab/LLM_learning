# Training Logs

`run_demo*.sh` writes timestamped logs here for each run.

## Log file naming

| Pattern | Script | Description |
|:--|:--|:--|
| `train_YYYYMMDD_HHMM.log` | `run_demo.sh` | v1 单层训练 (replaced by v2) |
| `train_v2_YYYYMMDD_HHMM.log` | `run_demo_v2.sh` | v2 两阶段训练 (3层4头Pre-LN GELU) |
| `train_v3_YYYYMMDD_HHMM.log` | `run_demo_v3.sh` | v3 warmup+cosine 学习率 |
| `train_smoke_test.log` | manual | Smoke test 快速验证 |
| `smoke_step_timing_*.log` | manual | Step timing 性能分析 |
| `data_fetch_*.log` | manual | 数据抓取日志 |

Each training log includes `step`, `loss`, `grad_norm`, checkpoint paths, and the final generation sample.

