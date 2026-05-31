# 从 0 到 1 学一个迷你大模型

> **一句话**：用 NumPy 手写 + PyTorch 重写一个 GPT 风格语言模型，逐层理解 Transformer 的每个零件怎么工作。
>
> **当前状态**：32/33 话题已覆盖，14 个概念 Demo，17 轮实验。主力引擎 PyTorch，0.9M 参数，两阶段训练 11 分钟，核心评估 8/8。

## 这个项目是什么

一个**教育用途**的微型 GPT，包含大模型最关键的骨架：

| 组件 | 做什么 | 代码位置 |
|:--|:--|:--|
| Tokenizer | 文本 → token 序列 | `code/src/mini_transformer_lm.py` L58-81 |
| Embedding | token → 向量 | L156-158 |
| Causal Attention | 每个位置只看左边 | L180-210 |
| FFN + GELU | 非线性变换 | L380-386 |
| Residual + Pre-LN | 让深层训练稳定 | L371-386 |
| Cross Entropy Loss | 衡量预测好坏 | L39-52 |
| 手写 Backward | 链式法则逐层回传 | L232-311 |
| Adam 优化器 | 自适应更新参数 | L378-396 |
| Generate | 自回归逐 token 生成 | L351-373 |

**它和 GPT-3/4 的 Transformer Block 结构完全一致——只是规模差了 200,000 倍。** 自行车和火箭，物理原理一样。

## 两个版本

| | NumPy 版 | PyTorch 版 |
|:--|:--|:--|
| 文件 | `mini_transformer_v2.py` (864 行) | `mini_transformer_torch.py` (629 行) |
| 反向传播 | 手写 200+ 行链式法则 | `loss.backward()` 1 行 |
| 速度 | ~0.6s/step | **~0.12s/step (5×)** |
| 用途 | 理解每一行怎么算 | 快速实验迭代 |
| 什么时候用 | 学原理时 | 做实验时 |

## 项目结构

```
LLM_learning/
├── code/
│   ├── src/                         ← 核心模型 (NumPy v2 + PyTorch v4)
│   ├── test/                        ← 14 个概念 Demo + 评估脚本
│   └── lib/                         ← 数据转换工具
├── data/
│   ├── train_data/                  ← 训练语料 (500+ 用户, 200+ 商品, 多源)
│   └── test_data/                   ← 测试集 (curated 17 条 + 专项)
├── tracker/                         ← 学习追踪 + 实验记录 (v1-v17)
├── knowledge_doc/                   ← 知识库
│   ├── fundamentals/                ← 8 篇基础知识
│   └── agent_llm_practice_series/   ← 实践系列文章
├── logs/                            ← 按日期归档的训练/评估日志
├── run_demo*.sh                     ← 一键训练脚本
├── README.md                        ← 你在这里
└── AGENTS.md                        ← Agent 协作规范
```

## 怎么执行代码

### 环境准备

```bash
python3 -m pip install numpy     # NumPy 版模型
python3 -m pip install torch     # PyTorch 版模型（推荐）
```

### 一键运行

```bash
./run_demo.sh          # NumPy 手写版 — 理解原理用
./run_demo_torch.sh    # PyTorch 版 — 快速实验用（推荐，5× 速度）
```

脚本自动完成：合并语料 → Stage1 预训练(2600步) → Stage2 微调(2400步) → 生成样例 → 批量评估 → 写入日志。PyTorch 版约 11 分钟。

### 手动训练

```bash
# PyTorch 版（推荐）
# Stage1: 预训练
python3 code/src/mini_transformer_torch.py train \
  --data data/train_data/all_train_stage1.txt \
  --out checkpoints/mini_transformer_torch_stage1.pt \
  --tokenizer char --steps 2600 --batch-size 32 --block-size 64 \
  --embed-dim 128 --hidden-dim 512 --num-heads 4 --num-layers 3 \
  --lr 0.003 --lr-schedule warmup_cosine --warmup-steps 260

# Stage2: 微调
python3 code/src/mini_transformer_torch.py train \
  --data data/train_data/all_train_stage2.txt \
  --out checkpoints/mini_transformer_torch.pt \
  --init-from checkpoints/mini_transformer_torch_stage1.pt \
  --steps 2400 --batch-size 32 --block-size 64 \
  --embed-dim 128 --hidden-dim 512 --num-heads 4 --num-layers 3 \
  --lr 0.003 --lr-schedule warmup_cosine --warmup-steps 240

# NumPy 手写版
python3 code/src/mini_transformer_v2.py train \
  --data data/train_data/all_train.txt \
  --out checkpoints/mini_transformer.npz \
  --steps 3000 --embed-dim 128 --hidden-dim 512
```

### 生成文本

```bash
# PyTorch checkpoint
python3 code/src/mini_transformer_torch.py generate \
  --model checkpoints/mini_transformer_torch.pt \
  --prompt "问：用户U1001应该匹配哪个商品？答："

# NumPy checkpoint
python3 code/src/mini_transformer_v2.py generate \
  --model checkpoints/mini_transformer.npz \
  --prompt "问：用户U1001应该匹配哪个商品？答："
```

### 跑 Demo

```bash
# 14 个概念 Demo，每个独立可运行，≤150 行
python3 code/test/demo_cross_entropy.py    # Loss 三场景
python3 code/test/demo_loss_and_grads.py   # 手写反向传播 + 梯度校验
python3 code/test/demo_adam.py             # 四种优化器对比
python3 code/test/demo_multihead.py        # 单头 vs 多头
python3 code/test/demo_lr_schedule.py      # 学习率调度对比
python3 code/test/demo_dpo_ppo.py          # DPO vs PPO
python3 code/test/demo_chain_of_thought.py # 思维链
# ... 完整列表见 code/test/
```

### 评估模型

```bash
# 核心 8 条评估
python3 code/test/eval_generation_cases.py \
  --model checkpoints/mini_transformer_torch.pt \
  --source code/src/mini_transformer_torch.py

# 加载外部测试文件
python3 code/test/eval_generation_cases.py \
  --model checkpoints/mini_transformer_torch.pt \
  --source code/src/mini_transformer_torch.py \
  --test-file data/test_data/test_curated_18.txt
```

### 本机硬件上限

| 参数量 | 训练内存 | 2600 步耗时 | 状态 |
|:--|:--|:--|:--|
| 0.9M (当前) | ~200MB | 6min | ✅ |
| ~4M | ~600MB | 15min | 🔥 推荐下一步 |
| ~15M | ~2GB | 45min | ✅ 可行 |
| ~50M | ~5GB | 2h | ⚠️ 可跑但慢 |
| >100M | >12GB | — | ❌ 需要换机器 |

## 核心实验

| 版本 | 关键变化 | Stage2 Loss | Eval | 训练耗时 |
|:--|:--|:--|:--|:--|
| v11 | 架构升级：3层+4头+Pre-LN+GELU | 0.13 | 5/8 | ~30min (NumPy) |
| v12 | warmup+cosine 调度 | **0.08** | **6/8** | ~55min |
| v14 | PyTorch 重写 + CharTokenizer | 0.07 | 6/8 | **~11min** |
| v15 | R500x 数据补强 | 0.08 | **8/8** | ~11min |
| v16 | 1.65M 参数规模实验 | 0.06 | 8/8 | ~30min |
| v17 | DPO 偏好微调 | margin 3.55→13.39 | 8/8 | ~5s |

[完整实验记录 →](tracker/EXPERIMENTS.md)

## 最新结论

- **长尾事实不要硬背**：公开商品/购物车 holdout 普通生成只有 `12/64`。严格短上下文生成前 20 条为 `6/20`，说明当前 checkpoint 还没学会稳定读上下文。
- **检索抽取最可靠**：`generate_with_context.py` 默认 hybrid 模式，命中 `DP/EP/FS/DC/FC` 时直接按 raw JSON 检索结果回答，完整 public holdout 为 `64/64`。
- **DPO 已可执行**：`train_dpo_torch.py` 将 v16 的 preference margin 从 `3.55` 拉到 `13.39`，核心 eval `8/8`、扩展 eval `40/40` 保持。

```bash
python3 code/test/generate_with_context.py \
  --prompt "问：公开商品DP2008来自 DummyJSON，它属于什么类目？答："

python3 code/test/train_dpo_torch.py \
  --model checkpoints/mini_transformer_torch_v16_scale.pt \
  --out checkpoints/mini_transformer_torch_v16_scale_dpo.pt
```

## 知识库与深入学习

### 基础知识（`knowledge_doc/fundamentals/`，8 篇）

不涉及数学推导，帮助理解模型"在做什么"和"怎么训练"：

| 文章 | 回答什么问题 |
|:--|:--|
| [`forward_vs_generate`](knowledge_doc/fundamentals/forward_vs_generate.md) | forward 一次处理整段，generate 逐个生成——它们怎么配合？ |
| [`training_three_stages`](knowledge_doc/fundamentals/training_three_stages.md) | 预训练→微调→对齐，什么时候该用哪个阶段？ |
| [`numpy_vs_pytorch`](knowledge_doc/fundamentals/numpy_vs_pytorch.md) | 同一张设计图两个施工队——手写反传 vs autograd |
| [`char_vs_bpe`](knowledge_doc/fundamentals/char_vs_bpe.md) | 字符级 vs 子词级 tokenizer，什么时候该换？ |
| [`chain_of_thought`](knowledge_doc/fundamentals/chain_of_thought.md) | 让模型"先推理再回答"——CoT 怎么在你的项目里落地？ |
| [`training_vs_inference`](knowledge_doc/fundamentals/training_vs_inference.md) | 训练比推理多占 10 倍资源——你的 Mac 能训多大？ |
| [`rag`](knowledge_doc/fundamentals/rag.md) | 模型记不住事实怎么办？外挂知识库 + 现场查 |
| [`agent_tool_use`](knowledge_doc/fundamentals/agent_tool_use.md) | Codex/Claude 不只是聊天——它们怎么"做事"？ |

### 实践系列文章（`knowledge_doc/agent_llm_practice_series/`）

| 篇 | 标题 | 内容 | 字数 |
|:--|:--|:--|:--|
| [01](knowledge_doc/agent_llm_practice_series/01_agent_to_llm_practice.md) | **用大模型 Agent 从 0 到 1 学大模型** | 搭建学习闭环：NumPy 手写 Transformer → 9 个 Demo → 两阶段训练 → 日志分析 → 诚实对待失败 | ~4,500 |
| [02](knowledge_doc/agent_llm_practice_series/02_from_learning_to_engineering.md) | **从"学懂原理"到"工程实践"** | 6 个关键迭代：架构升级 → 训练策略 → PyTorch 切换 → 数据管线 → 知识体系 → 认知边界 | ~5,000 |

### 深入学习路径

```
1. 跑通模型     ./run_demo_torch.sh
2. 跑概念 Demo  从 demo_cross_entropy.py 开始，每个 ≤150 行
3. 看实验表     tracker/EXPERIMENTS.md — 知道什么改动带来什么效果
4. 读系列文章   上面两篇，了解完整迭代过程
5. 建立基础知识  fundamentals/ — 8 个核心概念
```

| 其他入口 | 直达链接 |
|:--|:--|
| 所有概念和进度 | [`tracker/LEARNING_TRACKER.md`](tracker/LEARNING_TRACKER.md) |
| 完整实验对比 | [`tracker/EXPERIMENTS.md`](tracker/EXPERIMENTS.md) |
| 知识库总索引 | [`knowledge_doc/KNOWLEDGE_BASE.md`](knowledge_doc/KNOWLEDGE_BASE.md) |

---

> **核心原则**：真正的大模型不是另一个物种，而是同一套机制在数据、参数和算力上被大规模放大。看懂这个 0.9M 参数的模型，96 层的 GPT-3 就不再是黑箱。
