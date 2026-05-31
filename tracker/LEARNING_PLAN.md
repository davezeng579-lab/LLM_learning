# 🎯 LLM 从 0 到 1 学习计划

> 基于 [`mini_transformer_lm.py`](../code/src/mini_transformer_lm.py)（≈595 行 NumPy 纯手写 GPT）的系统学习路线。
> 配套追踪器：[`LEARNING_TRACKER.md`](LEARNING_TRACKER.md)（33 个话题 + checkbox）

---

## 〇、学习前准备

### 先修知识

| 知识 | 最低要求 | 推荐资源 |
|:-----|:--------|:--------|
| Python | 能读写函数、类、numpy 基础 | — |
| 线性代数 | 理解矩阵乘法 (`@`)、转置、点积 | 3Blue1Brown 线性代数 |
| 概率论 | 理解概率分布、softmax | — |
| 微积分 | 理解链式法则（偏导数） | — |

### 环境准备

```bash
git clone <this-repo>
cd LLM_learning
python3 -m pip install numpy
./run_demo.sh          # 一键训练 + 生成
```

### 学习原则

> 🔑 **每学一个概念，必须：看懂公式 → 找到代码 → 跑通 Demo → 勾选 tracker**

---

## 一、第一阶段：Loss 与梯度（1-2 天）

**目标：理解模型如何衡量"对错"，以及梯度从何而来。**

### 话题清单

- [x] 1.1 `cross_entropy_with_grad` — 交叉熵损失 & 梯度
- [x] 1.2 `dlogits` — 反向传播的"第一棒"
- [x] 1.3 `grads['Wlm'] = h2ᵀ @ dlogits` — LM Head 的梯度
- [ ] 1.4 Softmax 的数学推导 — 为什么 softmax + cross_entropy 的梯度这么简洁？

### 配套 Demo

| Demo | 内容 | 命令 |
|:-----|:-----|:-----|
| [`demo_cross_entropy.py`](../code/test/demo_cross_entropy.py) | 自信正确 vs 自信错误 vs 不确定三场景 loss 对比 | `python3 code/test/demo_cross_entropy.py` |
| [`demo_dlogits.py`](../code/test/demo_dlogits.py) | dlogits 逐步手算 + 三种场景梯度大小 | `python3 code/test/demo_dlogits.py` |

### 关键公式

```
dlogits = (softmax(logits) - one_hot(target)) / N
         ─────────────────   ──────────────
              预测概率         正确答案标记(0/1)

规则: 正确答案位置梯度 < 0 (增大logit)
      错误答案位置梯度 > 0 (减小logit)
```

---

## 二、第二阶段：手动反向传播（2-3 天）

**目标：理解从 loss 到 embedding 的完整梯度链路。**

### 话题清单

- [x] 2.1 `loss_and_grads` 全流程 — forward 拿 cache → 逐层手动链式法则
- [x] 2.2 残差连接的梯度三规则 — 复制(分叉) + 累加(汇聚) + 不覆盖
- [x] 2.3 ReLU 的梯度 — `dff_pre = dff × (ff_pre > 0)`
- [x] 2.4 `add.at(tok_emb, idx, dx)` — token 重复出现时的梯度累加
- [ ] 2.5 Softmax 的反向传播 — `dscores = att × (datt - Σ(datt×att))` 推导

### 配套 Demo

| Demo | 内容 | 命令 |
|:-----|:-----|:-----|
| [`demo_loss_and_grads.py`](../code/test/demo_loss_and_grads.py) | 手动反向传播 + finite difference 数值梯度校验 | `python3 code/test/demo_loss_and_grads.py` |

### 核心链路

```
dlogits → Wlm → dh2 → 残差②分叉 → FFN(W2→ReLU→W1) + dh
                                  → 残差①分叉 → Attention(Wo→softmax→QKV) + dx
                                              → tok_emb
```

### 残差梯度三规则

```
规则① 复制：h = x + proj → dx = dh, dproj = dh  (一分为二)
规则② 累加：dx += dq·Wqᵀ + dk·Wkᵀ + dv·Wvᵀ       (多路汇聚)
规则③ 不覆盖：两条路径走不同的子层，梯度天然正交
```

---

## 三、第三阶段：模型架构逐层理解（3-4 天）

**目标：理解 Transformer 的每一层在做什么、为什么这样设计。**

### 话题清单

- [x] 3.1 Embedding 层 — `tok_emb` 查表 + `pos_emb` 切片 + 为什么加法而非拼接
- [x] 3.2 Q / K / V 投影 — `@` 矩阵乘法 + Wq≠Wk≠Wv 的不对称设计
- [x] 3.3 Scaled Dot-Product Attention — `QKᵀ/√c` + causal mask + softmax 归一化
- [x] 3.4 Output Projection + Residual ① — `h = x + proj`
- [x] 3.5 Feed-Forward Network — `h → W1 → ReLU → W2 → ff_out`，维度 `c → h → c`
- [ ] 3.6 为什么是 ReLU 而非 GELU/Swish？

### 配套 Demo

| Demo | 内容 | 命令 |
|:-----|:-----|:-----|
| [`demo_embedding.py`](../code/test/demo_embedding.py) | tok_emb + pos_emb 查表 & 加法全过程 | `python3 code/test/demo_embedding.py` |
| [`demo_qkv_projection.py`](../code/test/demo_qkv_projection.py) | x@Wq 手算验证 & QKV 三角色直觉 | `python3 code/test/demo_qkv_projection.py` |

### 架构文档

| 文档 | 内容 |
|:-----|:-----|
| [`model_architecture.md`](model_architecture.md) | Mermaid 流程图：Forward 全流程、残差梯度流、维度变化、参数总览、Causal Mask |

---

## 四、第四阶段：训练与数据流（2-3 天）

**目标：理解训练数据如何组织、X 和 Y 的关系、超参数如何影响训练。**

### 话题清单

- [x] 4.1 `batch` vs `steps` — batch 是并行句数，steps 是每句 token 数
- [x] 4.2 自监督 — X 和 Y 来自同一文本，Y = X 右移一位
- [x] 4.3 `c = embed_dim` — 贯穿全文的"管道宽度"
- [x] 4.4 训练规模实验 — steps/embed_dim/语料对效果的影响
- [x] 4.5 Tokenizer (`CharTokenizer`) — 字符级分词 vs BPE
- [x] 4.6 Adam 优化器 — 动量 + 自适应学习率
- [x] 4.7 梯度裁剪 (`clip_grad_norm`) — 防止梯度爆炸

### 自监督原理

```python
# sample_batch() — mini_transformer_lm.py L407-414
ids = [A, B, C, D, E, F, G, H, ...]    # 整段文本编码
x = ids[i : i + block_size]             # 前 N 个 token = 输入
y = ids[i+1 : i + block_size + 1]       # 右移一位 = 标签
```

> 📌 **不需要人工标注。GPT 能吞下全网文本，就是因为标签是免费的。**

### 当前实验参数

| 参数 | 值 | 说明 |
|:-----|:---|:-----|
| `steps` | 3000 | 训练迭代次数 |
| `embed_dim` | 128 | token 向量维度 |
| `hidden_dim` | 256 | FFN 隐藏层（扩张比 2x） |
| `block_size` | 64 | 上下文窗口 |
| `batch_size` | 16 | 并行段数 |
| 总参数 | ≈0.8M | — |
| 训练语料 | 合成电商用户画像、商品画像、行为序列、意图问答 | `data/train_data/` |

---

## 五、第五阶段：生成与推理（1-2 天）

**目标：理解模型如何从 prompt 出发，一个字一个字地生成文本。**

### 话题清单

- [ ] 5.1 Temperature 采样 — `t→0` 贪婪确定性，`t→∞` 随机
- [ ] 5.2 Top-K 采样 — 只从概率最高的 K 个 token 中选
- [ ] 5.3 自回归生成 — 预测 → 拼回输入 → 再预测 → 循环

### 代码位置

```python
# mini_transformer_lm.py L351-L373
next_logits = logits[0, -1] / max(temperature, 1e-6)  # Temperature
keep = np.argpartition(next_logits, -top_k)[-top_k:]   # Top-K
next_id = int(self.rng.choice(vocab_size, p=probs))    # 采样
ids.append(next_id)                                     # 拼回输入
```

---

## 六、第六阶段：进阶话题（按需学习）

**目标：理解当前模型的局限，以及真实 LLM 做了什么来克服它们。**

### 推荐学习顺序（按当前项目价值排序）

| 优先级 | 话题 | 学习价值 | 预计时间 |
|:------:|:-----|:--------|:--------|
| 🔥 | **评估体系固定** | 用基础 eval、扩展 eval、日志元信息把每次实验变成可对比记录 | 0.5 天 |
| 🔥 | **真实会话专项 QA** | 针对 R500x 匿名会话补成交状态、运营动作、判断依据、规则问法和负样本 | 1 天 |
| ✅ | **Torch + CharTokenizer 复训对照** | R500x 数据补强后已把 40 条扩展评估提升到 40/40 | 已完成 |
| 🔥 | **U200x/U300x/P400x 数据补齐** | curated 测试仍暴露生命周期、新类目和公开商品 QA 权重不足 | 1 天 |
| ⭐ | **更长上下文与更多 steps** | 在下一批薄弱数据补齐后，再观察 5000+ steps 或更大 block_size 的收益 | 按需 |
| ⭐ | **Multi-Head Attention / LayerNorm / GELU 复盘** | 已实现，可从代码和 demo 反向复盘为什么 v2/v3 更稳 | 1 天 |
| ⭐ | **BPE Tokenizer 专题** | 概念已验证；当前纯 Python BPE 在中文小语料上生成乱码，默认回到 CharTokenizer | 按需 |
| ✅ | **学习率调度器** | Warmup + Cosine Decay 已进入 v3/v4 默认训练策略 | 已完成 |
| ✅ | **PyTorch 重写** | 已新增 v4 PyTorch 版，使用 `loss.backward()` 自动求导，默认 CharTokenizer | 已完成 |

### 每阶段标准动作

```
1. 明确实验问题 → 例如“真实会话专项 QA 是否改善 R500x 泛化”
2. 固定评估集 → 更新 `eval_generation_cases.py` 或 `eval_generation_extended.py`
3. 补训练/测试数据 → 源数据放 `data/train_data/` 或 `data/test_data/`
4. 训练或仅评估 → 日志写入 `logs/YYYY-MM-DD/*_YYYYMMDD_HHMM.log`
5. 记录到 `EXPERIMENTS.md` → 写清 checkpoint、分组指标和结论
6. 更新 README / tracker → 只沉淀稳定结论
```

---

## 七、当前已发现的关键规律

1. **embed_dim 从 96→128, hidden_dim 从 96→256**：loss 从 0.85 降至 0.31
2. **语料格式统一**：`问：...答：...`、`用户画像：...`、`商品画像：...`、`行为序列：...` 等结构化格式比散乱文本效果更好
3. **block_size 从 32→64**：让模型抓取更完整的 Q&A 上下文
4. **偶有幻觉**：训练数据中高频共现的用户、商品和意图可能被模型混淆，需要更多负样本和更清晰格式
5. **模型不是理解，是统计**：没见过的问法不会答，说明只是模式匹配而非推理
6. **残差连接是深层网络的关键**：梯度不会在某层衰减到 0
7. **真实会话标准评估已明显改善**：R500x 数据补强 + Torch Char 重训后，40 条扩展评估从 16/40 提升到 40/40。
8. **当前默认路线是 Torch + CharTokenizer**：PyTorch autograd 简化训练代码，CharTokenizer 在中文小语料上比当前 BPE 更稳。
9. **下一批短板转向长尾数据**：curated 测试仍暴露 U200x/U300x/P400x 和自由改写问法覆盖不足，需要继续补训练权重和测试样本。

---

## 八、文件导航

```
LLM_learning/
├── code/src/mini_transformer_lm.py  ← 🔥 v1 NumPy 核心源码
├── code/src/mini_transformer_v2.py  ← 🔥 v2/v3 NumPy 多层多头源码
├── code/src/mini_transformer_torch.py ← 🔥 v4 PyTorch Char/BPE 源码
├── code/test/demo_*.py              ← 🧪 配套验证 Demo
├── code/lib/model_architecture.py   ← ASCII 架构图
├── tracker/
│   ├── LEARNING_TRACKER.md          ← 🗺️ 33 个话题 + checkbox
│   ├── LEARNING_PLAN.md             ← 📖 本文件
│   ├── EXPERIMENTS.md               ← 🧪 实验记录
│   └── model_architecture.md        ← 📐 Mermaid 架构图
├── data/train_data/                 ← 📝 训练语料
├── README.md                        ← 📖 项目入口
├── AGENTS.md                        ← 🤖 Agent 协作规范
├── run_demo.sh                      ← 🚀 v1 一键训练+生成
├── run_demo_v3.sh                   ← 🚀 NumPy v3 warmup+cosine
└── run_demo_torch.sh                ← 🚀 PyTorch v4 默认路线
```

---

> 💡 **使用建议**：跟着阶段顺序走，每个 Demo 跑通后再进下一阶段。LEARNING_TRACKER.md 勾 checkbox 会给你正反馈。
>
> 最后更新：2026-05-31
