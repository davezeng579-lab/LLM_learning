# Training Logs

`run_demo*.sh` writes timestamped training logs, organized by date.

## 目录结构

```text
logs/
├── README.md
├── YYYY-MM-DD/                  ← 按日期归档
│   ├── train_v4_torch_YYYYMMDD_HHMM.log  ← PyTorch v4 BPE 两阶段
│   ├── train_torch_char_YYYYMMDD_HHMM.log ← PyTorch v4 CharTokenizer 两阶段
│   ├── train_eval_torch_v16_scale_YYYYMMDD_HHMM.log ← PyTorch Char 适度加规模训练+评估
│   ├── train_v3_YYYYMMDD_HHMM.log     ← NumPy v3 (warmup+cosine)
│   ├── train_v2_YYYYMMDD_HHMM.log     ← NumPy v2
│   ├── eval_extended_v3_*_YYYYMMDD_HHMM.log ← 扩展评估
│   ├── data_fetch_*.log               ← 数据抓取
│   └── ...
```

## 日志内容

每个训练日志包含：
- log metadata: 执行 agent、任务摘要、开始时间、模型/脚本等上下文
- Stage 1/2 区分标记
- `step / loss / test_loss(如启用) / grad_norm / lr / step_sec / elapsed_sec`
- checkpoint 路径 + 时间戳备份
- 训练后生成样例

## 关键日志

| 文件 | 说明 | 结论 |
|:--|:--|:--|
| `2026-05-31/train_v4_torch_20260531_1205.log` | PyTorch + BPE 两阶段训练 | loss 很低但生成乱码，BPE 小语料不稳 |
| `2026-05-31/train_torch_char_20260531_1221.log` | PyTorch + CharTokenizer 两阶段训练 | 生成稳定，基础 eval 追平 NumPy v3 |
| `2026-05-31/train_eval_torch_20260531_1924.log` | R500x 数据补强后 PyTorch + CharTokenizer 重训与后测整合日志 | stage2 loss 0.0830；基础 eval 8/8；40 条扩展 eval 40/40；curated 16/26；R500x 专项 12/26 |
| `2026-05-31/data_fetch_public_ecommerce_20260531_1958.log` | 公开电商 API 数据转换 | 新增 145 个训练块、39 个测试块，并重建合并语料 |
| `2026-05-31/train_eval_torch_v16_scale_20260531_2022.log` | 公开电商语料补充后，适度加大 Torch Char 模型并重训评估 | 参数 1.65M；核心 eval 8/8；固定扩展 eval 40/40；curated 23/108；公开电商 holdout 事实召回仍失败 |
| `2026-05-31/eval_context_generation_compact_full_20260531_2206.log` | 公开电商 holdout 的普通生成 vs 短上下文检索生成对照 | 普通 generate 12/64；短上下文 generate 64/64；抽取式 context 64/64 |
| `2026-05-31/train_dpo_torch_20260531_2158.log` | v16 scale checkpoint 的 DPO 偏好微调 | preference margin 3.55 → 13.39，保存 `mini_transformer_torch_v16_scale_dpo.pt` |
| `2026-05-31/eval_dpo_torch_20260531_2158.log` | DPO checkpoint 的核心/扩展生成评估 | 核心 eval 8/8；固定扩展 eval 40/40 |
| `2026-05-31/eval_extended_v3_targeted_baseline_20260531_0835.log` | v3 专项 QA 训练前基线 | 16/30，用于后续对照 |
| `2026-05-31/eval_extended_v3_real_session_targeted_baseline_20260531_1414.log` | v3 真实会话专项 QA 强化后未重训基线 | 16/40，真实会话相关组仍 0 pass |

> 旧日志已从 `logs/*.log` 迁移到 `logs/YYYY-MM-DD/*.log`，保留原始文件名方便回溯。

---

*最后更新: 2026-05-31*
