# 系列之一：用大模型 Agent 从 0 到 1 学大模型

> 受众：想系统理解大模型，并希望把学习过程变成可复现实验的读者。
> 本文目标：不是泛泛介绍“我学了什么”，而是给出一套可以照着做的 Agent + LLM 学习实践路线。

---

## 一、这篇文章解决什么问题

很多大模型学习路线有两个极端。

一种是只讲概念：Transformer、Attention、Embedding、Loss、Fine-tuning 都讲一遍，但读者不知道代码里发生了什么。

另一种是只给代码：跑一个 demo，loss 降了，文本生成了，但读者不知道为什么这个实验能说明问题。

这次实践采用第三种方式：让大模型 Agent 和学习者一起维护一个可运行、可记录、可复盘的学习项目。它的目标不是一次性“学完大模型”，而是建立一个学习闭环：

```text
提出问题 → 读源码 → 跑 Demo → 做实验 → 看日志 → 记录结论 → 设计下一轮
```

这篇文章记录这个闭环怎么搭起来、怎么执行、哪里失败、又如何修正。

---

## 二、最终项目长什么样

最终项目不是一个孤立脚本，而是一套学习工程。

```text
LLM_learning/
├── code/
│   ├── src/mini_transformer_lm.py        # NumPy 手写 GPT 核心
│   └── test/
│       ├── demo_cross_entropy.py         # loss demo
│       ├── demo_dlogits.py               # dlogits demo
│       ├── demo_loss_and_grads.py        # 手写反传 + 数值梯度
│       ├── demo_embedding.py             # embedding demo
│       ├── demo_qkv_projection.py        # QKV demo
│       ├── demo_adam.py                  # Adam demo
│       ├── demo_grad_clip.py             # 梯度裁剪 demo
│       ├── demo_multihead.py             # 多头注意力 demo
│       ├── demo_layernorm_deep.py        # LayerNorm/深层 demo
│       └── eval_generation_cases.py      # 批量生成测试
├── data/train_data/                      # 训练语料
├── tracker/                              # 学习追踪和实验记录
├── knowledge_doc/                        # 知识库和系列文章
├── logs/                                 # 每次执行日志
├── checkpoints/                          # 训练 checkpoint
├── AGENTS.md                             # Agent 协作规范
├── README.md
└── run_demo.sh
```

这套结构的重点是：每个学习动作都有去处。

| 学习动作 | 文件落点 | 作用 |
|---|---|---|
| 运行训练 | `logs/train_*.log` | 留下过程证据 |
| 比较实验 | `tracker/EXPERIMENTS.md` | 对比参数、loss、样例 |
| 学新概念 | `tracker/LEARNING_TRACKER.md` | 勾选进度、补链接 |
| 稳定结论 | `knowledge_doc/` | 形成可复用文章 |
| 验证概念 | `code/test/demo_*.py` | 最小可运行理解 |
| 约束 Agent | `AGENTS.md` | 防止动作和文档脱节 |

---

## 三、整体流程图

```mermaid
flowchart TD
    A[学习者提出目标] --> B[Agent 读取 README / AGENTS / Tracker]
    B --> C[定位核心源码 mini_transformer_lm.py]
    C --> D[拆概念: Loss / Backward / Attention / Training / Generation]
    D --> E[为概念创建 Demo]
    E --> F[运行训练和评估]
    F --> G[写入 logs]
    G --> H[记录 EXPERIMENTS]
    H --> I[更新 Tracker]
    I --> J[沉淀 Knowledge Doc]
    J --> K{发现问题?}
    K -- 是 --> L[改语料/脚本/测试/训练策略]
    L --> F
    K -- 否 --> M[形成系列文章]
```

这张图表达了本文最重要的思想：学习不是“问一次答一次”，而是持续闭环。

---

## 四、第一步：先把核心模型跑起来

项目核心是一个 NumPy 手写的 GPT 风格语言模型：

[../../code/src/mini_transformer_lm.py](../../code/src/mini_transformer_lm.py)

它包含：

- `CharTokenizer`
- token embedding
- position embedding
- causal self-attention
- FFN
- residual connection
- cross entropy
- hand-written backward
- Adam
- generate

读者可以先跑：

```bash
cd /Users/mac/Documents/work_study/codex_project/LLM_learning
./run_demo.sh
```

现在的 `run_demo.sh` 会自动做：

1. 生成 stage1/stage2 训练语料。
2. 插入 `<|EOS|>` 样本分隔符。
3. Stage 1：公开商品/行为数据预训练。
4. Stage 2：本地用户意图绑定微调。
5. 生成样例。
6. 跑批量评估。
7. 把全流程写入 `logs/train_YYYYMMDD_HHMM.log`。

日志中会出现类似：

```text
[time] full_run started_at=...
=== stage 1: product catalog pretraining ===
data chars: 156371 | vocab: 880
step  220 | loss 1.2399 | grad_norm 0.82
...
=== stage 2: local user-intent fine-tuning ===
step 1600 | loss 0.1443 | grad_norm 0.37
=== batch evaluation ===
summary: 3/8 passed
[time] full_run ended_at=... duration_sec=...
```

这一步不是为了追求模型效果，而是建立实验可见性：你要知道模型怎么训、训了多久、loss 怎么变、测试有没有过。

---

## 五、第二步：用 Demo 拆开底层概念

不要一开始就问“Transformer 是什么”。更可操作的顺序是从 loss 往回拆。

### 5.1 Cross Entropy：模型怎么知道自己错了

运行：

```bash
python3 code/test/demo_cross_entropy.py
```

对应源码：

[../../code/src/mini_transformer_lm.py](../../code/src/mini_transformer_lm.py)

重点理解：

```text
loss = -log(p_correct)
dlogits = (softmax(logits) - one_hot(target)) / N
```

你应该观察三种情况：

| 场景 | 现象 |
|---|---|
| 自信且正确 | loss 小 |
| 自信但错误 | loss 大 |
| 不确定 | loss 中等 |

### 5.2 dlogits：反向传播的第一棒

运行：

```bash
python3 code/test/demo_dlogits.py
```

重点看：

- 正确答案位置的梯度通常为负，表示要增大该 logit。
- 错误答案位置的梯度通常为正，表示要减小该 logit。

### 5.3 手写反向传播：从 loss 回到 embedding

运行：

```bash
python3 code/test/demo_loss_and_grads.py
```

这个 demo 会用 finite difference 做数值梯度校验。它的价值在于：你不只是“相信反向传播”，而是用小数字验证手写梯度是否对。

反向链路可以简化成：

```text
dlogits
  → Wlm
  → dh2
  → FFN backward
  → Attention backward
  → token embedding gradient
```

### 5.4 Embedding：文字怎么变成向量

运行：

```bash
python3 code/test/demo_embedding.py
```

重点看：

```text
tok_emb = p["tok_emb"][idx]
pos_emb = p["pos_emb"][:steps]
x = tok_emb + pos_emb
```

这一步能解释为什么模型不直接处理文字，而是处理向量。

### 5.5 Q/K/V：Attention 的三种角色

运行：

```bash
python3 code/test/demo_qkv_projection.py
```

重点理解：

```text
q = x @ Wq
k = x @ Wk
v = x @ Wv
```

同一个 token 表示 `x` 会被投影成三种角色：

| 角色 | 直觉 |
|---|---|
| Q | 我想找什么 |
| K | 我能被什么匹配 |
| V | 我真正传递什么内容 |

---

## 六、第三步：把概念 Demo 连接成训练实验

当你能跑懂 Demo，就可以看完整训练。

训练数据来自：

[../../data/train_data/](../../data/train_data/)

目前包括：

- 合成用户画像。
- 合成行为序列。
- 合成商品画像。
- 用户意图问答。
- 强绑定修复语料。
- DummyJSON/Fake Store 公开假商品。
- UCI Online Shoppers 匿名会话。
- UCI Online Retail 匿名交易序列。

训练脚本：

[../../run_demo.sh](../../run_demo.sh)

核心训练策略：

```mermaid
flowchart LR
    A[公开商品和真实行为数据] --> B[Stage 1 预训练]
    B --> C[mini_transformer_stage1.npz]
    D[本地用户-意图-商品绑定数据] --> E[Stage 2 微调]
    C --> E
    E --> F[mini_transformer.npz]
    F --> G[生成样例]
    F --> H[批量评估]
```

为什么要两阶段？

| 阶段 | 数据 | 目的 |
|---|---|---|
| Stage 1 | 大商品目录 + 真实匿名行为 | 学领域语言、商品表达、行为模板 |
| Stage 2 | 本地用户意图绑定 | 把模型拉回 U1001-U1008 等目标任务 |

这就是一个缩小版的“预训练 + 微调”。

---

## 七、第四步：看实验表，而不是只看生成样例

实验记录在：

[../../tracker/EXPERIMENTS.md](../../tracker/EXPERIMENTS.md)

关键实验可以压缩成这张表：

| 版本 | 关键变化 | 结果 |
|---|---|---|
| v4 | 切到合成电商语料 | loss 0.1269，格式学得好 |
| v5 | 补一一对应 QA + 降低 temperature/top-k | U1001 意图更稳 |
| v6 | 加入 214 个公开商品 | loss 0.8855，商品目录稀释本地绑定 |
| v7 | 本地语料加权重复 | loss 0.6788，但仍串 ID |
| v8 | 加 `<|EOS|>` + 两阶段训练 | 训练跑通，但 U1001 仍串到 U1007 |
| v9 | 增加强绑定修复语料 | U1001 意图恢复正确 |
| v10 | 加 UCI 真实匿名会话 | 真实行为覆盖增加，批量测试 3/8 |

这张表比单个样例更重要。它告诉我们：模型效果不是线性变好，而是在“数据规模、样本格式、训练策略、测试口径”之间来回平衡。

---

## 八、第五步：用日志做分析证据

日志目录：

[../../logs/](../../logs/)

建议每次实验都看三类信息。

### 8.1 看训练是否正常

```text
step  220 | loss 1.2399 | grad_norm 0.82
step 1600 | loss 0.1443 | grad_norm 0.37
```

loss 下降说明模型在拟合训练文本；grad_norm 不爆炸说明训练大体稳定。

### 8.2 看阶段耗时

```text
[time] stage1_pretraining started_at=...
[time] stage1_pretraining ended_at=... duration_sec=...
```

耗时能帮助判断实验成本。之后如果增大 steps、embed_dim 或数据量，就能量化代价。

### 8.3 看批量评估

```text
[PASS] U1001 intent
[FAIL] U1001 product
summary: 3/8 passed
```

这一步把“生成看起来还行”变成可比较的测试结果。

---

## 九、第六步：分析失败，而不是掩盖失败

这次最重要的失败是实体绑定不稳。

例子：

```text
问：用户U1001应该匹配哪个商品？
答：用户U1003应该优先匹配商品P2003三模机械键盘...
```

这不是简单的 prompt 问题，而是模型能力边界：

- 字符级 tokenizer 不理解 `U1001` 是一个实体。
- 小模型参数量只有约 0.8M。
- 商品匹配问题需要稳定查事实。
- 大语料会稀释本地绑定。
- 高度相似模板容易让模型套错 ID。

所以后续方向不是继续盲目加语料，而是引入检索增强：

```mermaid
flowchart LR
    A[用户问题: U1001 应该匹配什么] --> B[结构化查表]
    B --> C[得到事实: U1001 -> P2001 -> 春夏通勤鞋]
    C --> D[小模型生成自然语言解释]
    D --> E[答案]
```

这就是从“让模型背事实”转向“模型负责表达，事实由检索提供”。

---

## 十、读者可以照做的最小实践路线

如果你想复现这套学习方式，可以按下面做。

### Step 1：跑通项目

```bash
cd /Users/mac/Documents/work_study/codex_project/LLM_learning
./run_demo.sh
```

看：

- `logs/train_*.log`
- `tracker/EXPERIMENTS.md`
- `checkpoints/`

### Step 2：按概念跑 Demo

```bash
python3 code/test/demo_cross_entropy.py
python3 code/test/demo_dlogits.py
python3 code/test/demo_loss_and_grads.py
python3 code/test/demo_embedding.py
python3 code/test/demo_qkv_projection.py
```

每跑一个 demo，都问自己：

1. 它验证了哪个公式？
2. 它对应核心源码哪几行？
3. 如果改一个数字，输出会怎么变？

### Step 3：改一个语料文件

例如改：

[../../data/train_data/ecommerce_intent_qa.txt](../../data/train_data/ecommerce_intent_qa.txt)

加一条强绑定：

```text
问：用户U1001应该匹配哪个商品？
答：用户U1001应该匹配商品P2001春夏通勤低跟乐福鞋。
```

再跑训练，看测试是否改善。

### Step 4：看批量评估

```bash
python3 code/test/eval_generation_cases.py \
  --python /Users/mac/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 \
  --model checkpoints/mini_transformer.npz
```

注意：评估失败不是坏事。失败说明你终于知道模型弱在哪里。

### Step 5：把结论写回知识库

不是每次都写长文章，但至少补三处：

- `tracker/EXPERIMENTS.md`：记录实验。
- `tracker/LEARNING_TRACKER.md`：更新进度和文件地图。
- `knowledge_doc/`：沉淀稳定结论。

---

## 十一、实践中的关键文件索引

| 目的 | 文件 |
|---|---|
| 跑完整训练和评估 | [../../run_demo.sh](../../run_demo.sh) |
| 核心模型源码 | [../../code/src/mini_transformer_lm.py](../../code/src/mini_transformer_lm.py) |
| 批量生成测试 | [../../code/test/eval_generation_cases.py](../../code/test/eval_generation_cases.py) |
| 实验记录 | [../../tracker/EXPERIMENTS.md](../../tracker/EXPERIMENTS.md) |
| 学习追踪 | [../../tracker/LEARNING_TRACKER.md](../../tracker/LEARNING_TRACKER.md) |
| 训练日志 | [../../logs/](../../logs/) |
| 合成用户意图语料 | [../../data/train_data/ecommerce_intent_qa.txt](../../data/train_data/ecommerce_intent_qa.txt) |
| 强绑定修复语料 | [../../data/train_data/ecommerce_user_intent_bindings.txt](../../data/train_data/ecommerce_user_intent_bindings.txt) |
| 真实匿名会话语料 | [../../data/train_data/ecommerce_real_uci_online_shoppers_sessions.txt](../../data/train_data/ecommerce_real_uci_online_shoppers_sessions.txt) |
| 真实匿名交易语料 | [../../data/train_data/ecommerce_real_uci_online_retail_transactions.txt](../../data/train_data/ecommerce_real_uci_online_retail_transactions.txt) |

---

## 十二、这次实践的核心结论

### 12.1 小模型最先学到格式

统一的模板能显著降低学习难度。`问：...答：...`、`用户画像：...`、`商品画像：...` 这些格式本身就是训练信号。

### 12.2 loss 下降不等于任务可靠

loss 是 next-token 拟合指标，不是事实正确率。实体绑定类任务必须看测试。

### 12.3 大语料会带来覆盖，也会带来稀释

公开商品和真实行为数据让模型见识更广，但也会冲淡小规模目标任务。需要加权、分阶段、强绑定和测试。

### 12.4 EOS 是工程改进，不是理解能力

`<|EOS|>` 能减少样本串写，但不能保证模型知道 U1001 一定对应 P2001。

### 12.5 推荐类任务最终需要检索增强

如果问题本质是查事实，就不要强迫小模型背事实。更稳的方式是：

```text
结构化数据查事实 → 小模型生成解释
```

---

## 十三、下一篇可以继续写什么

1. 《为什么 loss 降了，生成还是会错？》
2. 《从 U1001 串到 U1007：小模型实体绑定失败分析》
3. 《EOS、两阶段训练和微调：小模型训练工程的三个杠杆》
4. 《从语言模型到检索增强：推荐任务为什么不能只靠模型背答案》
5. 《用 Demo 学反向传播：把公式变成可运行的理解》

