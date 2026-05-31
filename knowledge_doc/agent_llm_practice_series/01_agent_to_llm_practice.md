# 系列之一：用大模型 Agent 从 0 到 1 学大模型

> **摘要**：很多 LLM 学习路线要么只讲概念不看代码，要么只跑代码不理解原理。本文记录第三种方式：让 AI Agent 和学习者一起维护一个可运行、可记录、可复盘的学习项目。从跑通 NumPy 手写 Transformer 到建立实验追踪系统，从拆解 9 个概念 Demo 到形成两阶段训练体系。核心收获：学习不是"问一次答一次"，而是建立闭环——实验可见性 + 概念拆解 + 日志分析 + 诚实对待失败。全文约 4500 字，读完约 10 分钟。

---

## 一、建立学习闭环

这次实践的核心不是"学完大模型"，而是建立一个可持续运转的学习系统：

```mermaid
flowchart LR
    A[提出问题] --> B[读源码]
    B --> C[跑 Demo]
    C --> D[做实验]
    D --> E[看日志]
    E --> F[记录结论]
    F --> A
```

**每个学习动作都有文件落点**：

| 学习动作 | 落点 | 作用 |
|:--|:--|:--|
| 运行训练 | `logs/train_*.log` | 留下过程证据 |
| 比较实验 | `tracker/EXPERIMENTS.md` | 对比参数、loss、样例 |
| 学新概念 | `tracker/LEARNING_TRACKER.md` | 勾选进度、补链接 |
| 稳定结论 | `knowledge_doc/` | 形成可复用文章 |
| 验证概念 | `code/test/demo_*.py` | 最小可运行理解 |
| 约束 Agent | `AGENTS.md` | 防止动作和文档脱节 |

**不要只关注模型效果，先建立实验可见性**——知道模型怎么训、训了多久、loss 怎么变、测试有没有过。

---

## 二、第一步：核心模型跑起来

项目核心是一个 NumPy 手写的 GPT 风格语言模型（~450 行），包含完整的前向传播、手写反向传播和生成。

```bash
./run_demo.sh
```

脚本自动完成：生成语料 → Stage1 预训练 → Stage2 微调 → 生成样例 → 批量评估 → 写入日志。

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
```

这一步的价值不是追求模型效果——是让每一次实验都留下过程证据。

---

## 三、第二步：用 Demo 拆开底层概念

不要从"Transformer 是什么"开始。从 loss 往回拆——每一步都能小数字验证。

### 学习顺序

```mermaid
flowchart LR
    A[Cross Entropy Loss] --> B[dlogits 梯度]
    B --> C[手写反向传播]
    C --> D[Embedding]
    D --> E[Q/K/V 投影]
```

### 3.1 Cross Entropy：模型怎么知道自己错了

```
loss = -log(p_correct)
dlogits = (softmax(logits) - one_hot(target)) / N
```

| 场景 | 现象 |
|:--|:--|
| 自信且正确 | loss 小 |
| 自信但错误 | loss 大 |
| 不确定 | loss 中等 |

### 3.2 dlogits：反向传播的第一棒

正确答案位置的梯度为负（增大 logit），错误答案位置的梯度为正（减小 logit）。

### 3.3 手写反向传播：从 loss 回到 embedding

这个 Demo 用 finite difference 做数值梯度校验——用小数字验证手写梯度是否正确：

```text
梯度链路: dlogits → Wlm → dh2 → FFN backward → Attention backward → token embedding
```

### 3.4 Embedding + Q/K/V

```text
tok_emb = p["tok_emb"][idx]     ← 查表
pos_emb = p["pos_emb"][:steps]  ← 切片
x = tok_emb + pos_emb           ← 加法不增维度

q = x @ Wq   ← 我想找什么
k = x @ Wk   ← 我能被什么匹配
v = x @ Wv   ← 我真正传递什么
```

---

## 四、第三步：从 Demo 到训练实验

训练数据从手写几条语料开始，逐步扩展到：

| 阶段 | 数据 |
|:--|:--|
| 初始 | 合成用户画像、商品画像、行为序列 |
| 补强 | 用户-意图-商品绑定、DummyJSON 公开商品 |
| 扩展 | UCI 真实匿名会话和交易序列 |

**训练策略**：两阶段——预训练 + 微调。

```mermaid
flowchart LR
    A[公开商品/行为数据] --> B[Stage 1 预训练]
    B --> C[stage1.npz]
    D[本地意图绑定数据] --> E[Stage 2 微调]
    C --> E
    E --> F[最终模型]
```

| 阶段 | 数据 | 目的 |
|:--|:--|:--|
| Stage 1 | 大商品目录 + 真实行为 | 学领域语言、商品表达 |
| Stage 2 | 本地用户意图绑定 | 拉回 U1001-U1008 目标任务 |

这就是缩小版的"预训练 + 微调"——大模型用同样的原理在更大规模上运行。

---

## 五、第四步：看实验表，不只是看生成样例

实验记录在 [`tracker/EXPERIMENTS.md`](../../tracker/EXPERIMENTS.md)。

| 版本 | 关键变化 | 结果 |
|:--|:--|:--|
| v4 | 切到合成电商语料 | loss 0.13，格式学得好 |
| v5 | 补 QA + 降低 temperature | U1001 意图更稳 |
| v6 | 加入 214 个公开商品 | loss 0.89，商品目录稀释本地绑定 |
| v7 | 本地语料加权重复 | loss 0.68，但仍串 ID |
| v8 | 加 `<\|EOS\|>` + 两阶段训练 | 训练跑通，U1001 仍串到 U1007 |
| v9 | 增加强绑定修复语料 | U1001 意图恢复正确 |
| v10 | 加 UCI 真实匿名会话 | 真实行为覆盖，3/8 eval |

**模型效果不是线性变好，而是在"数据规模、样本格式、训练策略、测试口径"之间来回平衡。**

---

## 六、第五步：用日志做分析证据

每次实验看三类信息：

| 看什么 | 怎么看 | 判断标准 |
|:--|:--|:--|
| 训练是否正常 | `loss` + `grad_norm` | loss 下降 + grad_norm 不爆炸 |
| 阶段耗时 | `[time] ... duration_sec=...` | 量化实验成本 |
| 批量评估 | `[PASS] / [FAIL] summary:` | 把"看起来还行"变成可比较的数字 |

---

## 七、最重要的失败分析

```
问：用户U1001应该匹配哪个商品？
答：用户U1003应该优先匹配商品P2003三模机械键盘...
```

这不是 prompt 问题，是模型能力边界：

- 字符级 tokenizer 不理解 `U1001` 是一个实体
- 小模型参数量只有 ~0.8M
- 大语料会稀释本地绑定
- 高度相似模板容易让模型套错 ID

**所以下一步不是盲目加数据，而是改变架构思路**：

```mermaid
flowchart LR
    A[用户问题] --> B[结构化查表]
    B --> C[得到事实: U1001→P2001]
    C --> D[小模型生成自然语言解释]
    D --> E[答案]
```

**从"让模型背事实"转向"模型负责表达，事实由检索提供"。**

---

## 八、个人思考与沉淀

**1. 小模型最先学到格式**

统一的模板（`问：...答：...`、`用户画像：...`）本身就是训练信号。结构化格式降低学习难度。

**2. loss 下降 ≠ 任务可靠**

loss 是 next-token 拟合指标，不是事实正确率。实体绑定类任务必须看测试。

**3. 大语料是双刃剑**

公开商品和真实行为数据让模型见识更广，但也会冲淡小规模目标任务。需要加权、分阶段、强绑定。

**4. EOS 是工程改进，不是理解能力**

`<|EOS|>` 能减少样本串写，但不能保证模型知道 U1001 一定对应 P2001。

**5. 推荐类任务最终需要检索增强**

如果问题本质是查事实，就不要强迫小模型背事实。外部知识库 + 模型生成解释，是更务实的架构。

---

## 九、关键文件索引

| 目的 | 文件 |
|:--|:--|
| 跑完整训练和评估 | [`run_demo.sh`](../../run_demo.sh) |
| 核心模型源码 | [`code/src/mini_transformer_lm.py`](../../code/src/mini_transformer_lm.py) |
| 批量生成测试 | [`code/test/eval_generation_cases.py`](../../code/test/eval_generation_cases.py) |
| 实验记录 | [`tracker/EXPERIMENTS.md`](../../tracker/EXPERIMENTS.md) |
| 学习追踪 | [`tracker/LEARNING_TRACKER.md`](../../tracker/LEARNING_TRACKER.md) |
| 训练日志 | [`logs/`](../../logs/) |
| 合成意图语料 | [`data/train_data/ecommerce_intent_qa.txt`](../../data/train_data/ecommerce_intent_qa.txt) |
| 强绑定修复语料 | [`data/train_data/ecommerce_user_intent_bindings.txt`](../../data/train_data/ecommerce_user_intent_bindings.txt) |

---

> 第一篇回答"怎么开始"。下一篇——[系列之二：从"学懂原理"到"工程实践"](02_from_learning_to_engineering.md)——覆盖架构升级、引擎切换、数据管线和知识体系建设。
