# 🗺️ Transformer LM 学习追踪器

> 从 0 开始，逐层拆解一个 NumPy 手写 GPT 风格语言模型。
> 核心源码：[`../code/src/mini_transformer_lm.py`](../code/src/mini_transformer_lm.py) (≈450 行)

---

## 📋 学习进度总览

```
  Embedding ──→ Attention ──→ FFN ──→ LM Head ──→ Loss ──→ Backward ──→ Generate
      ✅            ✅         ✅        ✅          ✅        ✅           ⬜
      3            5          6         7          3         6            0
    话题          话题       话题       话题        话题      话题         话题
```

---

## 第一阶段：Loss 与梯度（底层数学）

- [x] **1.1 `cross_entropy_with_grad`** — 损失函数 & 梯度
  - 理解：softmax → 概率 → 取正确答案的概率 → -log = loss
  - 公式：`dlogits = (softmax(logits) - one_hot(targets)) / N`
  - 📎 代码：[L39-L52](../code/src/mini_transformer_lm.py#L39-L52)
  - 🧪 Demo：[`demo_cross_entropy.py`](../code/test/demo_cross_entropy.py) — 对比"自信正确" vs "自信错误" vs "不确定"三种场景的 loss

- [x] **1.2 `dlogits`** — 反向传播的"第一棒"
  - 理解：`dlogits = ∂loss/∂logits`，符号决定"增大还是减小每个 logit"
  - 关键：正确答案梯度 < 0（增大），错误答案梯度 > 0（减小）
  - 🧪 Demo：[`demo_dlogits.py`](../code/test/demo_dlogits.py) — 逐步手算，三种场景对比

- [x] **1.3 `grads['Wlm'] = h2ᵀ @ dlogits`** — LM Head 的梯度
  - 理解：矩阵乘法求参数梯度，`h2ᵀ @ dlogits` 就是链式法则
  - 笔记：[model_architecture.md §七](model_architecture.md#七正向--反向完整公式速查)

---

## 第二阶段：手动反向传播

- [x] **2.1 `loss_and_grads` 全流程**
  - 理解：forward 拿 cache → 从 `dlogits` 开始 → 逐层手动链式法则
  - 核心链路：`dlogits → Wlm → dh2 → 残差分叉 → FFN + Attention → dx → tok_emb`
  - 📎 代码：[L232-L311](../code/src/mini_transformer_lm.py#L232-L311)
  - 🧪 Demo：[`demo_loss_and_grads.py`](../code/test/demo_loss_and_grads.py) — 含 finite difference 数值梯度校验（全部通过 ✅）

- [x] **2.2 残差连接的梯度三规则**
  - 规则① 复制：`h = x + proj` → `dx = dh`, `dproj = dh`
  - 规则② 累加：`dx += dq·Wqᵀ + dk·Wkᵀ + dv·Wvᵀ`
  - 规则③ 不覆盖：多路径天然正交
  - 笔记：[model_architecture.md §二](model_architecture.md#二残差连接--梯度流-backward)

- [x] **2.3 ReLU 的梯度**
  - 理解：`dff_pre = dff × (ff_pre > 0)` — 关掉的神经元梯度为 0

- [x] **2.4 `add.at(tok_emb, idx, dx)`**
  - 理解：token 在序列中重复出现时，梯度需要累加而非覆盖

- [ ] **2.5 Softmax 的反向传播**
  - 待深入：`dscores = att × (datt - Σ(datt×att))` 的推导

---

## 第三阶段：模型架构逐层理解

- [x] **3.1 Embedding 层**
  - `tok_emb = p["tok_emb"][idx]` — 查表，`(V,c)` 参数表按 token id 取行
  - `pos_emb = p["pos_emb"][:steps]` — 切片，位置固定用对应行
  - 🔑 为什么是加法而非拼接？— 加法维度不变，拼接会让后续参数膨胀 4 倍
  - 📎 代码：[L156-L158](../code/src/mini_transformer_lm.py#L156-L158)
  - 🧪 Demo：[`demo_embedding.py`](../code/test/demo_embedding.py) — 查表+切片+加法全过程

- [x] **3.2 Q / K / V 投影**
  - `q = x @ Wq`, `k = x @ Wk`, `v = x @ Wv`
  - 🔑 `@` = 矩阵乘法 = `np.matmul`，`(batch,steps,c) @ (c,c) → (batch,steps,c)`
  - 🔑 Wq ≠ Wk ≠ Wv → 同一个 x 扮演三种角色（查询者、被查者、内容传递者）
  - 🧪 Demo：[`demo_qkv_projection.py`](../code/test/demo_qkv_projection.py) — 手算 q=x@Wq 每维结果

- [x] **3.3 Scaled Dot-Product Attention**
  - `scores = Q·Kᵀ / √c` — 点积除以 √c 防饱和
  - `causal mask` — 下三角，预测第 N 个词不能偷看第 N+1 个
  - `att = softmax(masked, axis=-1)` — 每行归一化
  - `att_out = att @ V` — 注意力权重加权求和
  - 笔记：[model_architecture.md §五](model_architecture.md#五causal-mask-工作原理)

- [x] **3.4 Output Projection + Residual ①**
  - `proj = att_out @ Wo + bo` → `h = x + proj` 🔗
  - 笔记：[model_architecture.md §一](model_architecture.md#一forward-全流程)

- [x] **3.5 Feed-Forward Network**
  - `h → W1 → ReLU → W2 → ff_out`，维度 `c → h → c`
  - 扩张比 `h/c = 4`，FFN 参数占总量 53% 🔥
  - 笔记：[model_architecture.md §四](model_architecture.md#四参数总览)

- [ ] **3.6 为什么是 ReLU 而非 GELU / Swish？**
  - 待研究：真实 GPT 用 GELU，这里用 ReLU 是为了教学简洁

---

## 第四阶段：训练与数据流

- [x] **4.1 `batch` vs `steps`**
  - `batch` = 一次并行处理几句话（GPU 利用率），`steps` = 每句话的 token 数
  - `idx` 形状 `(batch, steps)` → 2 句话 × 4 个 token

- [x] **4.2 自监督：X 和 Y 来自同一文本**
  - `sample_batch()`: `x = ids[i:i+block]`, `y = ids[i+1:i+block+1]`
  - Y 就是 X 右移一位，不需要人工标注
  - 笔记：[model_architecture.md §六](model_architecture.md#六自监督训练x-和-y-来自同一文本)

- [x] **4.3 `c = embed_dim`** — 贯穿全文的"管道宽度"
  - 除了 FFN 中间层和 scores 矩阵，所有向量维度都是 `c`
  - 残差连接要求 `h = x + proj` 维度一致
  - 笔记：[model_architecture.md §零](model_architecture.md#零核心概念速查)

- [x] **4.7 训练规模实验：steps / embed_dim / 语料**
  - 理解：`steps` 控制参数更新次数，`embed_dim` 控制 token 表示宽度，训练语料决定模型可模仿的文本分布
  - 本次实验：`steps=1000`、`embed_dim=96`，语料换成 Project Gutenberg 公版《水滸傳》片段
  - 观察：loss 从 `7.2785` 下降到约 `2.0028`，生成文本开始出现"史進"、"高俅"等语料风格
  - 📎 代码：[`run_demo.sh`](../run_demo.sh)；默认参数见 [`mini_transformer_lm.py`](../code/src/mini_transformer_lm.py#L512-L524)

- [x] **4.8 知识库沉淀** — 把项目学习过程整理成可迁移的方法论
  - 理解：稳定结论进入知识库，阶段性任务留在 tracker，入口说明留在 README
  - 笔记：[`KNOWLEDGE_BASE.md`](../knowledge_doc/KNOWLEDGE_BASE.md)

- [ ] **4.4 Tokenizer (`CharTokenizer`)**
  - 待深入：字符级分词 vs BPE vs SentencePiece
  - 📎 代码：[L55-L78](../code/src/mini_transformer_lm.py#L55-L78)

- [ ] **4.5 Adam 优化器**
  - 待深入：动量 + 自适应学习率，为什么比纯 SGD 好
  - 📎 代码：[L377-L395](../code/src/mini_transformer_lm.py#L377-L395)

- [ ] **4.6 梯度裁剪 (`clip_grad_norm`)**
  - 待深入：防止梯度爆炸
  - 📎 代码：[L398-L404](../code/src/mini_transformer_lm.py#L398-L404)

---

## 第五阶段：生成与推理

- [ ] **5.1 Temperature 采样**
  - 待深入：temperature → 0 = 贪婪（确定性），→ ∞ = 随机
  - 📎 代码：[L353](../code/src/mini_transformer_lm.py#L353)

- [ ] **5.2 Top-K 采样**
  - 待深入：只从概率最高的 K 个 token 中采样
  - 📎 代码：[L356-L360](../code/src/mini_transformer_lm.py#L356-L360)

- [ ] **5.3 自回归生成**
  - 待深入：预测 → 拼回输入 → 再预测 → 循环
  - 📎 代码：[L351-L373](../code/src/mini_transformer_lm.py#L351-L373)

---

## 第六阶段：进阶话题

- [ ] **6.1 Multi-Head Attention** — 多个头分别关注不同模式
- [ ] **6.2 LayerNorm** — 稳定深层网络训练
- [ ] **6.3 多层堆叠** — 如何堆 N 层 Transformer Block
- [ ] **6.4 BPE Tokenizer** — 子词分词，接近真实 LLM
- [ ] **6.5 PyTorch 重写** — `loss.backward()` 自动求导
- [ ] **6.6 训练一个稍大的模型** — 增大 embed_dim / 层数 / 数据

---

## 📁 文件地图

```
LLM_learning/
├── code/                       ← 💻 所有代码
│   ├── src/
│   │   └── mini_transformer_lm.py  ← 🔥 核心源码 (NumPy 纯手写)
│   ├── lib/
│   │   └── model_architecture.py   ← 📐 架构图 ASCII 源码 (可运行)
│   └── test/
│       ├── demo_cross_entropy.py   ← 🧪 Loss & dlogits 三场景对比
│       ├── demo_dlogits.py         ← 🧪 dlogits 逐步手算 & 三种场景
│       ├── demo_loss_and_grads.py  ← 🧪 手动反向传播 + 数值梯度校验
│       ├── demo_embedding.py       ← 🧪 tok_emb + pos_emb 查表&加法
│       └── demo_qkv_projection.py  ← 🧪 x@Wq 手算验证 & QKV 直觉
├── README.md                   ← 📖 项目说明 & 运行方式
├── AGENTS.md                   ← 🤖 Agent 协作规范 (本文档的守门人)
├── run_demo.sh                 ← 🚀 一键训练+生成
├── requirements.txt
│
├── data/train_data/
│   ├── tiny_story.txt, qa_*.txt  ← 训练语料源文件
│   └── all_train.txt             ← 自动合并的训练文件
│
├── checkpoints/                ← 训练后保存模型参数 (含时间戳副本)
│
├── tracker/                    ← 📚 学习追踪 & 架构文档
│   ├── LEARNING_TRACKER.md     ← 🗺️ 学习追踪器 (34个话题 + checkbox)
│   ├── LEARNING_PLAN.md        ← 📖 学习计划文档 (阶段路线图)
│   ├── EXPERIMENTS.md          ← 🧪 实验记录 (参数 + loss 对比)
│   └── model_architecture.md   ← 📐 完整架构图 (Mermaid 流程图)
│
└── zzd_memory/ → (已移至 workspace 根 zzd_memory/)
    └── KNOWLEDGE_BASE.md       ← 稳定知识沉淀
```

---

## 📊 统计

| 指标 | 数值 |
|------|:----:|
| 已覆盖话题 | **17** |
| 待深入话题 | **14** |
| 配套 Demo 文件 | **5** |
| 文档页 | **3** (README + ARCHITECTURE + TRACKER) |
| 核心源码行数 | **≈450** |

---

> 💡 **使用建议**：每理解一个话题，勾选对应的 checkbox。Demo 文件和核心代码对照着看效果最好。
>
> 最后更新：2026-05-30
