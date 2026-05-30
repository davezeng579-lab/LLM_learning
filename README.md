# 从 0 到 1 学一个迷你大模型

这个目录里是一个可运行的教学 demo：用 NumPy 从零实现一个极小的 GPT 风格语言模型。它不是商业级大模型，但它包含大模型最关键的骨架：分词、嵌入、位置编码、因果自注意力、前馈网络、残差连接、交叉熵损失、反向传播、参数更新和文本生成。

## 先理解底层原理

大语言模型的核心任务很朴素：给定前面的文本，预测下一个 token。

```text
输入：小 模 型 在 桌 面
目标：模 型 在 桌 面 上
```

训练时，模型不断做“猜下一个 token”的题。如果猜错，交叉熵损失变大；反向传播会计算每个参数应该怎么改；优化器再把参数往更好的方向推一点。

一个 GPT 风格模型通常包含这些部分：

1. Tokenizer：把文本切成 token。这个 demo 为了直观，用“字符级分词”，一个汉字或符号就是一个 token。
2. Embedding：把 token 编号变成向量。模型不直接理解文字，只处理向量。
3. Position Embedding：告诉模型每个 token 的位置。否则“我爱你”和“你爱我”的 token 集合差不多，但意思不同。
4. Causal Self-Attention：每个位置只能看自己和左边的历史，不能偷看未来。注意力会学会“当前 token 应该参考哪些过去 token”。
5. Feed Forward Network：对每个位置的表示做非线性变换，让模型有更强的表达能力。
6. Residual Connection：把输入直接加到输出上，让训练更稳定。
7. LM Head：把最后的向量变成词表中每个 token 的分数。
8. Softmax + Cross Entropy：把分数变成概率，并衡量正确答案的负对数概率。
9. Backprop + Adam：计算梯度并更新参数。
10. Sampling：训练后，循环预测下一个 token，再把新 token 接回输入，生成文本。

## 项目文件

```
LLM_learning/
├── code/                        ← 💻 所有代码
│   ├── src/
│   │   └── mini_transformer_lm.py  ← 🔥 核心源码 (NumPy 纯手写)
│   ├── lib/
│   │   └── model_architecture.py   ← 架构图 ASCII 源码
│   └── test/
│       ├── demo_cross_entropy.py   ← 🧪
│       ├── demo_dlogits.py         ← 🧪
│       ├── demo_loss_and_grads.py  ← 🧪
│       ├── demo_embedding.py       ← 🧪
│       └── demo_qkv_projection.py  ← 🧪
├── tracker/                    ← 📚 学习追踪 & 架构文档
│   ├── LEARNING_TRACKER.md     ← 🗺️ 学习进度追踪器
│   └── model_architecture.md   ← 📐 Mermaid 架构流程图
├── knowledge_doc/              ← 📒 知识库与实践方法论
│   └── KNOWLEDGE_BASE.md
├── data/train_data/         ← 训练语料 (水滸傳片段)
├── checkpoints/                ← 训练后保存模型参数
├── README.md                   ← 📖 项目说明
├── AGENTS.md                   ← 🤖 Agent 协作规范
├── run_demo.sh                 ← 🚀 一键训练+生成
└── requirements.txt
```

> 💡 Demo 移到了 [`code/test/`](code/test/)，核心源码在 [`code/src/mini_transformer_lm.py`](code/src/mini_transformer_lm.py)。

## 运行方式

当前机器的系统 `python3` 没有 NumPy，但 Codex 桌面内置 Python 有 NumPy，所以可以直接运行：

```bash
./run_demo.sh
```

如果脚本没有执行权限，可以运行：

```bash
chmod +x run_demo.sh
./run_demo.sh
```

也可以手动运行：

```bash
/Users/mac/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 code/src/mini_transformer_lm.py train
```

训练完成后生成文本：

```bash
/Users/mac/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 code/src/mini_transformer_lm.py generate --prompt "史進"
```

如果你使用自己的 Python 环境，先安装依赖：

```bash
python3 -m pip install -r requirements.txt
python3 code/src/mini_transformer_lm.py train
python3 code/src/mini_transformer_lm.py generate --prompt "史進"
```

## 代码阅读路线

建议按这个顺序读 `code/src/mini_transformer_lm.py`：

1. `CharTokenizer`：看文本如何变成 token id。
2. `MiniTransformerLM._init_params`：看模型有哪些参数。
3. `MiniTransformerLM.forward`：看一次预测如何从输入走到 logits。
4. `cross_entropy_with_grad`：看损失如何产生梯度。
5. `MiniTransformerLM.loss_and_grads`：看手写反向传播。
6. `Adam.step`：看参数如何更新。
7. `MiniTransformerLM.generate`：看模型如何一个字一个字生成文本。

> 💡 需要逐概念深入理解？打开 [`tracker/LEARNING_TRACKER.md`](tracker/LEARNING_TRACKER.md)，里面有分阶段学习计划 + 5 个配套 Demo + Mermaid 架构图。

## 你会看到什么

刚开始生成的文本会很乱。训练几十到几百步后，它会逐渐学到训练语料里的局部模式。因为数据和模型都非常小，它更像“会模仿训练文本的小玩具”，不是能聊天的通用 AI。

这正是学习时应该看的东西：真正的大模型不是另一个物种，而是同一套机制在数据、参数、算力和工程系统上被大规模放大。

## 当前实验设置

| 参数 | 值 | 说明 |
|:-----|:---|:-----|
| `steps` | 3000 | 训练迭代次数 |
| `batch_size` | 16 | 每次并行处理 16 段 |
| `block_size` | 64 | 上下文窗口 64 个字符 |
| `embed_dim` | 128 | token 向量维度 |
| `hidden_dim` | 256 | FFN 隐藏层维度（扩张比 2x） |
| 总参数量 | ≈ 0.8M | 约 80 万参数 |
| 训练语料 | `data/train_data/` | 水滸傳原文 + QA 格式语料

## 下一步学习路线

1. 继续把 `steps` 调到 2000 或 5000，观察是否过拟合训练语料。
2. 把 `hidden_dim` 从 96 改到 192 或 384，让 FFN 层也随 `embed_dim` 扩大。
3. 把 `data/train_data/` 换成你自己的现代中文文本。
4. 把字符级 tokenizer 换成 BPE tokenizer，接近真实 LLM。
5. 用 PyTorch 重写这个模型，学习现代深度学习框架如何自动反向传播。
6. 加多层 Transformer、多头注意力、LayerNorm，再对齐真实 GPT 架构。
