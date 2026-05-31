# 🧪 实验记录

> 每次训练实验的记录，方便对比参数效果和回溯最佳配置。

---

## 实验历史

| # | 日期时间 | steps | embed | hidden | block | batch | 参数量 | Final Loss | 训练耗时 | 单步速度 | eval | checkpoint | 备注 |
|:--:|:-----|------:|------:|-------:|------:|------:|-------:|-----------:|:------:|:------:|:--:|:-----------|:-----|
| v1 | 05-30 --:-- | 1000 | 96 | 96 | 32 | 16 | ~0.25M | ~2.00 | — | — | — | `mini_transformer_v1.npz` | 初始实验，语料为水滸傳片段 |
| v2 | 05-30 --:-- | 2000 | 96 | 96 | 32 | 16 | ~0.25M | 0.85 | — | — | — | (覆盖) | 加入 Q&A 格式语料，格式混乱 |
| v3 | 05-30 --:-- | 3000 | 128 | 256 | 64 | 16 | ~0.80M | 0.31 | — | — | — | `mini_transformer.npz` | 历史最佳：增大参数 + 统一 Q&A 格式 |
| v4 | 05-30 22:45 | 3000 | 128 | 256 | 64 | 16 | ~0.80M | 0.1269 | — | — | — | `mini_transformer.npz` + `mini_transformer_20260530_2245.npz` | 切换为合成电商用户画像、商品画像、行为序列、意图问答 |
| v5 | 05-30 23:01 | 3000 | 128 | 256 | 64 | 16 | ~0.80M | 0.2429 | — | — | — | `mini_transformer.npz` + `mini_transformer_20260530_2301.npz` | 补强用户-意图一一对应 QA，加入 DummyJSON 公开假商品语料 |
| v6 | 05-30 23:20 | 3000 | 128 | 256 | 64 | 16 | ~0.80M | 0.8855 | — | — | — | `mini_transformer.npz` + `mini_transformer_20260530_2320.npz` | 加入 DummyJSON 全量商品和 Fake Store 补充样本 |
| v7 | 05-30 23:26 | 3000 | 128 | 256 | 64 | 16 | ~0.80M | 0.6788 | — | — | — | `mini_transformer.npz` + `mini_transformer_20260530_2326.npz` | 公开商品目录 + 本地语料加权重复；loss 优于 v6，但用户 ID 仍会串场 |
| v8 | 05-30 23:39 | 2200+1200 | 128 | 256 | 64 | 16 | ~0.80M | s1=0.99/s2=0.14 | — | — | — | `mini_transformer_stage1.npz` + `mini_transformer_20260530_2339.npz` | 加入 `<\|EOS\|>` 两阶段训练跑通 |
| v9 | 05-30 23:47 | 2200+1600 | 128 | 256 | 64 | 16 | ~0.80M | s1=0.80/s2=0.15 | — | — | — | `mini_transformer_stage1.npz` + `mini_transformer_20260530_2347.npz` | 新增用户-意图-商品强绑定修复语料 |
| v10 | 05-31 00:01 | 2200+1600 | 128 | 256 | 64 | 16 | ~0.80M | s1=0.83/s2=0.14 | — | — | 3/8 | `mini_transformer_stage1.npz` + `mini_transformer_20260531_0001.npz` | 加入 UCI 真实匿名电商会话语料 |
| **v11** | **05-31 00:24** | **2200+1600** | **128** | **512** | **64** | **16** | **~0.83M** | **s1=0.88/s2=0.13** | **~30min** | **~0.6s** (NumPy) | 5/8 | `mini_transformer_v2_stage1.npz` + `mini_transformer_v2.npz` | 🔥 **架构升级 v2**: 3层+4头+Pre-LN+GELU；54参数梯度校验通过 |
| **v12 / v3** | **05-31 07:24** | **2600+2400** | **128** | **512** | **64** | **16** | **~0.84M** | **s1=0.48/s2=0.08** | **~55min** | **~0.6s** (NumPy) | 6/8 | `mini_transformer_v3_stage1.npz` + `mini_transformer_v3.npz` | ✅ **warmup+cosine**: 架构不变，训练策略升级，eval 提升至 6/8 |
| **v13 / torch (BPE)** | **05-31 12:05** | **2600+2400** | **128** | **512** | **64** | **32** | **~1.1M** | **s1=0.38/s2=0.04** | **~11min** | **~0.12s** (CPU) | 1/8 | `mini_transformer_v4_torch_stage1.pt` + `mini_transformer_v4_torch.pt` | 🔥 **PyTorch BPE**: 速度 5× NumPy；BPE 小语料乱码 |
| **v14 / torch (Char)** | **05-31 12:38** | **2600+2400** | **128** | **512** | **64** | **32** | **~0.91M** | **s2≈0.07** | **~11min** | **~0.12s** (CPU) | 6/8 | `mini_transformer_torch_stage1.pt` + `mini_transformer_torch.pt` | ✅ **PyTorch CharTokenizer**: 稳定无乱码，5× NumPy 速度 |
| **v15 / torch (Char + R500x)** | **05-31 19:24** | **2600+2400** | **128** | **512** | **64** | **32** | **~0.91M** | **s1=0.33/s2=0.08** | **~11min** | **~0.12s** (CPU) | 8/8 | `mini_transformer_torch_stage1.pt` + `mini_transformer_torch.pt` | ✅ **R500x 数据补强**: 基础 eval 8/8，扩展 40/40 |
| **v16 / torch scale** | **05-31 20:22** | **3000+2800** | **160** | **640** | **96** | **32** | **1.65M** | **s1=0.20/s2=0.06** | **~15min** | **~0.15s** (CPU) | — | `mini_transformer_torch_v16_scale_stage1.pt` + `mini_transformer_torch_v16_scale.pt` | ⚠️ **适度加大**: 1.65M 参数，eval 8/8 但 holdout 失败 |
| **v17 / DPO** | **05-31 21:58** | **120 DPO** | **160** | **640** | **96** | **1 pair** | **1.65M** | **margin 3.55→13.39** | **~5s** | — | 8/8 | `mini_transformer_torch_v16_scale_dpo.pt` | ✅ **DPO 微调**: 核心 8/8、扩展 40/40 保持；偏好好坏回答差距显著拉大 |

---

## 参数含义

| 参数 | 含义 | 默认值 | 影响 |
|:-----|:-----|:------|:-----|
| `steps` | 训练迭代次数 | 3000 | 越大越充分，但可能过拟合 |
| `embed_dim` | token 向量维度 | 128 | 越大表达能力越强，参数越多 |
| `hidden_dim` | FFN 隐藏层维度 | 256 | 通常是 embed_dim 的 2-4 倍 |
| `block_size` | 上下文窗口（字符数） | 64 | 越大能看越远的上下文 |
| `batch_size` | 每次并行处理的段数 | 16 | 越大训练越稳定，但显存吃紧 |
| `temperature` | 生成随机度 | 0.7 | 低→确定性，高→多样性 |
| `top_k` | 生成候选范围 | 15 | 越小越保守 |

## 速度基准

| 引擎 | Tokenizer | ~0.9M 参数 | ~1.7M 参数 | 备注 |
|:--|:--|:--|:--|:--|
| NumPy v2/v3 | Char | ~0.6s/step | — | CPU only, 手写反向传播 |
| PyTorch torch | Char | ~0.12s/step | ~0.15s/step | CPU, autograd, 5× NumPy |
| PyTorch torch | BPE | ~0.12s/step | — | BPE 词表更大导致参数量增加 |
| PyTorch MPS | Char | ~13s/step (OOM) | — | GPU 4GB VRAM 不够，框架开销 ~6GB |

**推理速度**: PyTorch Char 约 0.01s/token (CPU 单线程生成)，每秒可生成 ~100 个中文字符。

---

## 实验模板

新实验前复制此模板：

```markdown
| vX | MM-DD HH:MM | steps | embed | hidden | block | batch | ~XM | loss | `.npz` | 实验目的：xxx |
```

---

## 已发现规律

1. **embed_dim 从 96→128，hidden_dim 从 96→256**：loss 从 0.85 降至 0.31，提升明显
2. **语料格式统一**：`问：...答：...`、`用户画像：...`、`商品画像：...`、`行为序列：...` 等固定模板比散乱文本训练效果更好
3. **block_size 从 32→64**：让模型能抓到更完整的 Q&A 对
4. ⚠️ **偶有幻觉**：训练数据中高频共现的用户、商品和意图会被混淆，需要负样本和更多覆盖样本
5. **大语料会稀释小样本绑定**：加入 214 个公开商品后，商品类目覆盖增加，但 U1001-U1008 这类小规模用户 ID 映射更容易串场；需要加权采样、分阶段训练或显式 EOS/样本分隔符。
6. **两阶段训练有效但不能完全解决实体绑定**：v9 的 U1001 意图问答已恢复正确，U1007/U1008 定向问答也更稳；但 `用户X应该匹配哪个商品` 这类高度相似模板仍可能串 ID，说明 0.8M 字符级模型缺少可靠的实体检索能力。
7. 🔥 **v2 架构升级 (3层+4头+Pre-LN+GELU)**: v11 首次跑通完整手写反向传播，54 参数梯度校验全部通过 (rel_err < 1e-4)。Stage 2 loss=0.1257 追平 v1 最佳 (0.1269)，但架构容量更大。5/8 eval pass，U1001/U1007 意图识别正确。
8. ✅ **v3 训练策略升级有效**：在架构不变的前提下，warmup+cosine decay + 更长训练 + 本地实体绑定语料 12x，将 stage2 loss 从 0.1257 降到 0.0827，基础 eval 从 5/8 提升到 6/8。最关键改善是 U1001 product 不再串到 U1005；但 R5001 真实会话问答仍失败，说明真实匿名会话需要更明确的 QA 监督或专门评估集。
9. 🔎 **v3 扩展生成评估**：不重训，仅调用 `generate` 跑 23 条扩展用例，结果为 15/23。用户-意图-商品绑定 8/8、商品属性 6/6，说明合成强绑定和商品知识已稳定；真实会话 0/5、泛化问法 1/4，说明模型仍偏向背熟模板，对匿名会话 ID 和改写问法泛化不足。日志：`logs/eval_extended_v3_20260531_0820.log`。
10. 🧩 **专项 QA 已补齐，训练前基线已记录**：新增 `ecommerce_real_session_targeted_qa.txt` 和 `ecommerce_paraphrase_targeted_qa.txt`，并接入 `run_demo_v3.sh` 的 stage2 本地微调文件列表。未重训前，用现有 `mini_transformer_v3.npz` 跑 30 条扩展用例为 16/30：binding 8/8、product 6/6、real_session 0/5、real_session_targeted 0/3、paraphrase 1/4、paraphrase_targeted 1/4。日志：`logs/eval_extended_v3_targeted_baseline_20260531_0835.log`。
11. 🔥 **PyTorch 重写已完成并实测** (v13/v14): `mini_transformer_torch.py` 对齐 v2/v3 架构，用 `loss.backward()` 自动求导。BPE 路线 loss 很低但生成乱码；CharTokenizer 路线稳定无乱码，基础 eval 6/8，追平 NumPy v3。
12. 🚀 **PyTorch 速度收益已验证**：2600+2400 步约 11 分钟完成，明显快于 NumPy v3。脚本: `run_demo_torch.sh`，Checkpoint: `.pt` 格式，日志归档在 `logs/2026-05-31/`。
13. ⚠️ **BPE 对中文小语料不友好**：BPE 压缩率 50-60% 但需要充足的训练样本(>100K 字符)才能学到好的合并规则。当前项目的纯 Python BPE 实现 O(n_merges × corpus_size) 太慢，建议①用更大样本+增量更新算法 ②或直接用 CharTokenizer(已验证 6/8) ③或复用 OpenAI tiktoken 等现成 BPE 词表。
14. 🚀 **PyTorch CharTokenizer 是当前最优方案**：v14 在 11.3 分钟内完成两阶段训练(NumPy 需 55min)，6/8 eval pass 追平 v3 最佳。CharTokenizer 稳定无乱码，PyTorch autograd 简化代码。建议后续所有实验默认使用此配置。
15. 🧪 **真实会话专项 QA 二次强化，未重训基线已记录**：继续补强 `ecommerce_real_session_targeted_qa.txt`，覆盖 R5002/R5004/R5005/R5008/R5014/R5018/R5020/R5021 的成交状态、运营动作、判断依据，并加入真实会话规则类问法。同步把 `eval_generation_extended.py` 扩到 40 条用例并收紧 R5001/R5004/R5020 的误判检查。用现有 `mini_transformer_v3.npz` 仅调用 `generate` 复测，结果仍为 16/40：binding 8/8、product 6/6、real_session 0/5、real_session_targeted 0/10、real_session_rules 0/3、paraphrase 1/4、paraphrase_targeted 1/4。说明新增真实会话 QA 只作为下一轮训练监督和评估基线，当前 checkpoint 不具备 R500x 匿名会话泛化能力。日志：`logs/2026-05-31/eval_extended_v3_real_session_targeted_baseline_20260531_1414.log`。
16. 🧹 **训练/测试数据一致性修正**：发现 `test_curated_18.txt` 将 R5001 错标为未成交/跳出风险，与 UCI 源会话和训练语料冲突；已修正为 `是否成交=是`。同时把 `ecommerce_real_session_targeted_qa.txt` 从 R5021 扩展到 R5032，补齐成交、跳出风险、浏览探索、比较意图强但未成交四类模式，并新增 `data/test_data/real_session_r500x_curated_qa.txt`。已重新生成 `all_train_stage1.txt`、`all_train_stage2.txt`、`all_train.txt` 和 `all_test_extended_qa.txt`，下一步可用 Torch + CharTokenizer 重训后复测。
17. ✅ **R500x 数据补强后重训有效**：用 Torch + CharTokenizer 重训 v15，基础 8 条生成测试达到 8/8；同一套 40 条扩展评估从未重训基线 16/40 提升到 40/40，其中 real_session 5/5、real_session_targeted 10/10、real_session_rules 3/3、paraphrase 4/4、paraphrase_targeted 4/4。额外 curated 测试为 16/26，R500x 专项测试为 12/26，失败主要集中在 U200x/U300x/P400x 和更自由的 R500x 依据改写，说明下一步应补生命周期/新类目权重和更丰富的 R500x paraphrase。训练和测试已整合到单一日志：`logs/2026-05-31/train_eval_torch_20260531_1924.log`。
18. 🌐 **公开电商 API 语料扩充**：从 DummyJSON Products/Carts、Fake Store API Products/Carts、Platzi Fake Store Products 拉取公开 fake ecommerce 数据，转换为 `ecommerce_public_api_products_qa.txt`、`ecommerce_public_api_carts_qa.txt` 和 `public_ecommerce_api_curated_qa.txt`。训练侧新增 145 个商品/购物车块，测试侧新增 39 个保留样本；已重新生成 `all_train_stage1.txt`、`all_train_stage2.txt`、`all_train.txt` 和 `all_test_extended_qa.txt`。本步骤只补数据，尚未重训。日志：`logs/2026-05-31/data_fetch_public_ecommerce_20260531_1958.log`。
19. ⚠️ **v16 适度加大模型后未解决 holdout 事实召回**：新增 `run_demo_torch_v16_scale.sh`，将模型从 v15 的 embed=128/hidden=512/layers=3/block=64 放大到 embed=160/hidden=640/layers=4/block=96，参数量从约 0.91M 增至 1.65M。训练 loss 更低(stage2=0.0596)，核心 8/8 与固定扩展 40/40 保持稳定；但 curated 文件仅 23/108，公开电商 API 保留样本几乎全部失败，模型倾向回到高频 `P200x/U100x/R500x` 模板。结论：下一步不应继续优先堆参数，应先补齐 U200x/U300x/P400x/R500x 依据问法，并考虑对公开商品 ID 做检索式上下文注入或专门训练权重。日志：`logs/2026-05-31/train_eval_torch_v16_scale_20260531_2022.log`。
20. ✅ **短上下文检索增强直接解决公开电商 holdout**：新增 `generate_with_context.py` 和 `eval_context_generation.py`，从 `data/raw/public_ecommerce/` 按 `DP/EP/FS/DC/FC` ID 检索事实，并把上下文压缩成不超过当前 `block_size=96` 的短资料行。完整 public holdout 对照：普通 generate `12/64`，短上下文 generate `64/64`，抽取式 context `64/64`。这说明公开商品/购物车不是模型容量问题，而是长尾事实应走检索或短上下文注入。日志：`logs/2026-05-31/eval_context_generation_compact_full_20260531_2206.log`。
21. ✅ **DPO 微调第一版完成**：新增 `train_dpo_torch.py`，使用 policy/reference 差分 DPO 公式训练 `mini_transformer_torch_v16_scale.pt`。10 条偏好对训练前已 100% 偏好正确，DPO 将平均 preference margin 从 `3.5516` 拉到 `13.3867`，核心 eval `8/8`、固定扩展 eval `40/40` 保持稳定。结论：DPO 适合压低串 ID/编造类坏回答，但 public holdout 事实问答仍更依赖检索增强。日志：`logs/2026-05-31/train_dpo_torch_20260531_2158.log`、`logs/2026-05-31/eval_dpo_torch_20260531_2158.log`。

---
## v2 架构参数表

| 参数 | v1 默认 | v2 默认 | 说明 |
|:-----|:------|:------|:-----|
| `num_layers` | 1 | **3** | Transformer Block 层数 |
| `num_heads` | 1 (单头) | **4** | Attention 头数 |
| `d_head` | — | **32** | 每头维度 (= embed_dim / num_heads) |
| `hidden_dim` | 256 | **512** | FFN 隐藏层 (每层) |
| 激活函数 | ReLU | **GELU** | tanh 近似 |
| 归一化 | 无 | **Pre-LN** | 7 个 LayerNorm (每层 2 + final 1) |
| 反向传播 | 单层 ~90 行 | 多层 ~200 行 | 完整手写链式法则 |
| 参数量 | ~0.80M | ~0.83M | 相近(多头减参 + FFN 加参) |
