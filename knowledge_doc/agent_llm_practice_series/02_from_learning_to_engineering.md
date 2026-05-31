# 系列之二：从"学懂原理"到"工程实践"

> **摘要**：第一篇搭建了学习闭环（NumPy 手写 Transformer + 9 个 Demo + 两阶段训练），但跑通只是开始。本文记录后续 6 个关键迭代——架构升级、训练策略、引擎切换、数据管线、知识体系建设，以及对模型能力边界的诚实认知。核心收获：0.9M 参数的模型本质是模式匹配而非推理，RAG 比盲目加数据更能解决实体绑定问题，5 倍加速本身是研究杠杆。全文约 5000 字，读完约 12 分钟。

---

## 一、起点：第一篇留下了什么

```
状态: 单层 Transformer, NumPy 手写, 3/8 eval
痛点: U1001 的意图经常串到 U1007
结论: "需要检索增强"——但先不急着做 RAG，先让模型本身更强
```

## 二、六个关键迭代

```mermaid
flowchart LR
    A[v11 架构升级] --> B[v12 训练策略]
    B --> C[v14 引擎切换]
    C --> D[数据管线化]
    D --> E[知识体系建设]
    E --> F[认知边界校准]
```

### 2.1 架构升级：单层 → 多层 + 多头（v11）

**做了什么**：将单层单头 ReLU 升级为 3 层 4 头 Pre-LN GELU。

```
v1 (单层):                          v2 (3层):
Embedding                           Embedding
  ↓                                   ↓
[Attn→FFN] × 1                     [LN→MultiHeadAttn→+x→LN→GELU FFN→+x] × 3
  ↓                                   ↓
LM Head                             Final LN → LM Head
```

| 升级 | v1 | v2 | 为什么 |
|:--|:--|:--|:--|
| 层数 | 1 | 3 | 信息跨越多个字段需要多层传递 |
| 注意力头 | 单头 | 4头 (d_head=32) | 不同头学不同模式，参数量不变 |
| 激活 | ReLU | GELU | 平滑梯度，深层更稳定 |
| 归一化 | 无 | Pre-LN | 防止信号指数膨胀 |

**代价**：手写反向传播从 90 行膨胀到 200+ 行。用 finite difference 逐一校验 54 个参数梯度——全部通过（rel_err < 1e-4）。

### 2.2 训练策略：warmup + cosine（v12）

**做了什么**：架构不变，只改学习率调度。

```
Constant lr:  lr = 0.003 ──────────── 全程一样
              问题: 前期震荡，后期不收敛

Warmup+Cosine: 
  lr: 0 → 0.003 (线性爬升 260 步) → 0.0003 (余弦曲线)
       ──────                       ──────────
       warmup                        cosine decay
```

| 指标 | constant lr | warmup+cosine |
|:--|:--|:--|
| stage2 loss | 0.126 | **0.083** |
| eval | 5/8 | **6/8** |
| 代码改动 | — | **14 行** |

**投入产出比最高的单次改动。**

### 2.3 引擎切换：NumPy → PyTorch（v13/v14）

**做了什么**：用 PyTorch 重写同一架构。同一张设计图，换一个施工队。

| | NumPy v2 (864行) | PyTorch (629行) |
|:--|:--|:--|
| Attention | 手写 60 行 | `nn.MultiheadAttention` 1 行 |
| Backward | 手写 200 行 | `loss.backward()` 1 行 |
| 优化器 | 手写 Adam 50 行 | `torch.optim.AdamW` 1 行 |
| 单步耗时 | ~0.6s | **~0.12s** |
| 2600+2400步 | ~55min | **~11min** |

**附：BPE 的失败实验（v13）**

| | 预期 | 实际 |
|:--|:--|:--|
| loss | 更低 | ✅ 0.043 (Char: 0.072) |
| 生成质量 | 更好 | ❌ 1/8 eval, 大量乱码 |
| 根因 | — | 20K 训练样本不足以学中文子词合并规则 |

**教训**：loss 低 ≠ 质量好。BPE 每个 token 承载更多信息，per-token loss 自然更低。

### 2.4 数据管线化

从"手写几条 Q&A"到系统化数据管线：

```mermaid
flowchart TD
    A[Kaggle API] --> B[convert_kaggle_data.py]
    B --> C[项目模板格式]
    D[Olist 真实数据] --> E[generate_test_data.py]
    E --> F[Q&A 测试用例]
    C --> G[Stage1 预训练]
    C --> H[Stage2 微调]
    F --> I[批量评估]
```

| 阶段 | 数据规模 | 新增内容 |
|:--|:--|:--|
| 原始 | 8 用户 + 10 商品 | 手写合成数据 |
| 扩展后 | 500+ 用户 + 200+ 商品 | Kaggle/DummyJSON/UCI/生命周期/新类目/偏好数据 |

**关键教训**：尝试过标准的 train/test 随机拆分。结果——测试 Q&A 从训练集移除后，模型完全无法回答（2/25 eval）。0.9M 参数的字符级模型没有零样本泛化能力。

### 2.5 知识体系建设

从"聊天记录"变成可复用的知识库：

```
knowledge_doc/
├── KNOWLEDGE_BASE.md          ← 总索引（概念速查 + 进度）
├── fundamentals/              ← 基础知识（8 篇，一个概念一个文件）
│   ├── forward_vs_generate.md
│   ├── training_three_stages.md
│   ├── numpy_vs_pytorch.md
│   ├── char_vs_bpe.md
│   ├── chain_of_thought.md
│   ├── training_vs_inference.md
│   ├── rag.md
│   └── agent_tool_use.md
└── agent_llm_practice_series/ ← 系列文章
```

每篇 fundamentals 的结构：直觉 → 代码位置 → 项目实践 → 对比 GPT。

### 2.6 认知边界校准

| 已验证的规律 | 来源 |
|:--|:--|
| Pre-LN 比 Post-LN 更稳定 | v11 架构升级 |
| GELU 比 ReLU 更适合深层 | v11 |
| warmup+cosine 是 ROI 最高的改动 | v12 |
| 两阶段训练优于端到端 | v8-v10 |
| 0.9M 参数模型无零样本泛化 | train/test split 实验 |
| BPE 在小语料上不如 CharTokenizer | v13 |
| 串场问题本质是容量不够，不是数据不够 | v14-v16 |

## 三、个人思考与沉淀

**1. 速度本身就是研究杠杆**

从 55 分钟到 11 分钟，5 倍加速不只是省时间——同样一天，可以跑 10 轮实验而不是 2 轮。迭代速度直接决定了学习能走多深。代价是：PyTorch 的 `loss.backward()` 让你失去了对梯度流动的直觉。这是合理的取舍——先用 NumPy 建立直觉，再用 PyTorch 放大探索范围。

**2. 模型是模式匹配，不是推理**

0.9M 参数的模型不会推理。它做的只是"输入文本的统计模式告诉我，接下来最可能出现的字符是什么"。理解这个边界，比强行让它泛化更重要。这也解释了为什么 RAG 比"加更多训练数据"更适合解决实体绑定——既然模型记不住，就不要让它记。

**3. 失败是边界标记**

BPE 失败了，train/test split 失败了，GPU 训练失败了。但每次失败都精确标记了一条能力边界——知道"什么时候不该用什么方法"和知道"什么时候该用什么方法"同样重要。

**4. 数据的组织方式比数量更重要**

加入 194 个公开假商品后 loss 反而上升了（v6: loss=0.89 vs v5: loss=0.24）。大语料带来覆盖，也带来稀释。结构化格式（`问：...答：...`、`用户画像：...`）本身就是训练信号。

**5. "预训练 vs 微调"需要操作化判断**

不只是理论概念：

```
数据分布变了 → 预训练 + 微调
只强化已有知识 → 只微调
模型想"更好地回答" → DPO（数据已准备）
```

## 四、下一步

当前核心矛盾：**Q&A 格式学得很好（8/8），但新事实的泛化几乎为零。**

三条正交路线：

| 优先级 | 路线 | 思路 | 预期 |
|:--|:--|:--|:--|
| 🔥🔥🔥 | RAG | 外部知识库 + 注入 prompt | 消灭串场/编造 |
| 🔥🔥 | 增大模型 | embed 128→256, layers 3→6 | loss 下降，泛化仍有限 |
| 🔥 | DPO | 偏好微调（数据已有） | 减少 ID 串场 |

**RAG 优先**——它直接解决"模型记不住事实"这个根问题，且不依赖更大的训练数据或模型容量。

## 五、关键文件索引

| 目的 | 文件 |
|:--|:--|
| NumPy v2 架构 | [`code/src/mini_transformer_v2.py`](../../code/src/mini_transformer_v2.py) |
| PyTorch 当前主线 | [`code/src/mini_transformer_torch.py`](../../code/src/mini_transformer_torch.py) |
| 实验记录 (v1-v16) | [`tracker/EXPERIMENTS.md`](../../tracker/EXPERIMENTS.md) |
| 学习追踪 (32/33) | [`tracker/LEARNING_TRACKER.md`](../../tracker/LEARNING_TRACKER.md) |
| 知识库总索引 | [`knowledge_doc/KNOWLEDGE_BASE.md`](../../knowledge_doc/KNOWLEDGE_BASE.md) |
| 基础知识 | [`knowledge_doc/fundamentals/`](../../knowledge_doc/fundamentals/) |
| Agent 协作规范 | [`AGENTS.md`](../../AGENTS.md) |
| DPO 偏好数据 | [`data/train_data/preference_pairs.txt`](../../data/train_data/preference_pairs.txt) |

---

> 第一篇回答"怎么开始"，这一篇回答"怎么深入"。下一篇将聚焦"怎么落地"——RAG、DPO 和模型缩放三条路线的实践对比。
