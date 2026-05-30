# LLM_learning 知识库

> 目标：把这个项目的学习过程沉淀成可复用知识。以后遇到新的模型、代码库或学习项目时，可以按同样的方法拆解、实践、记录和验证。

## 一、项目定位

`LLM_learning` 是一个教育用途的 NumPy 手写 GPT 风格语言模型项目。它不追求模型规模，而是把大模型最核心的机制压缩到一个可读、可运行、可实验的小系统里。

核心学习对象：

- 字符级 tokenizer：文本如何变成 token id。
- embedding 与 position embedding：token 与位置如何变成向量。
- causal self-attention：每个位置如何只看历史、不偷看未来。
- FFN 与残差连接：每个位置如何被非线性变换，并保持梯度通路。
- softmax + cross entropy：预测如何变成 loss。
- 手写 backward：梯度如何从 loss 回传到每个参数。
- Adam：参数如何被更新。
- sampling：模型如何一个 token 一个 token 生成文本。

## 二、文件职责

```text
LLM_learning/
├── code/src/mini_transformer_lm.py     核心源码：训练、生成、checkpoint、手写 forward/backward
├── code/test/demo_*.py                 概念 demo：每个文件解释一个概念
├── code/lib/model_architecture.py      ASCII 架构图
├── tracker/LEARNING_TRACKER.md         分阶段学习追踪器
├── tracker/model_architecture.md       Mermaid 架构与反向传播图
├── knowledge_doc/KNOWLEDGE_BASE.md     本知识库
├── data/train_data/                    训练语料，目前包含《水滸傳》片段与 QA 格式样本
├── checkpoints/mini_transformer.npz    当前训练好的小模型参数
├── run_demo.sh                         一键训练 + 生成
├── README.md                           项目入口
└── AGENTS.md                           协作与沉淀规范
```

## 三、核心学习路线

推荐顺序：

1. `CharTokenizer`：先理解字符到 token id 的映射。
2. `sample_batch`：理解自监督训练中 `x` 和 `y` 为什么来自同一段文本。
3. `_init_params`：看清模型到底有哪些可训练参数。
4. `forward`：从 `idx` 走到 `logits`。
5. `cross_entropy_with_grad`：loss 如何给出第一份梯度 `dlogits`。
6. `loss_and_grads`：手写链式法则如何逐层回传。
7. `Adam.step`：梯度如何真正改变参数。
8. `generate`：训练后的模型如何自回归生成。

## 四、关键概念速记

### 1. `steps` 有两个含义

- 训练参数里的 `--steps`：训练多少轮小批次，参数更新多少次。
- `idx.shape` 里的 `steps`：一次输入序列有多少个 token。

不要混淆：

```text
args.steps = 训练步数
idx.shape[1] = 当前序列长度
```

### 2. 自监督训练

训练数据不需要人工标注。模型输入和目标都来自同一段文本：

```text
x = 文本片段
y = x 右移一位
```

本质任务是：给定前文，预测下一个 token。

### 3. `embed_dim` 是模型管道宽度

`embed_dim = c`。从 embedding、QKV、attention output、residual 到 LM head 之前，大多数中间表示都保持 `(batch, steps, c)`。

残差连接要求参与相加的张量维度一致，因此 `c` 是贯穿模型的主干宽度。

### 4. Attention 的直觉

Q/K/V 是同一个输入 `x` 的三种角色：

- Q：当前位置想找什么。
- K：每个历史位置提供什么标签。
- V：真正传递出去的内容。

`scores = Q @ K.T / sqrt(c)` 得到关注程度，causal mask 保证不能看未来，softmax 后用权重加权求和 V。

### 5. Cross entropy 的梯度

核心公式：

```text
dlogits = (softmax(logits) - one_hot(targets)) / N
```

直觉：

- 正确答案位置梯度为负，梯度下降会增大它的 logit。
- 错误答案位置梯度为正，梯度下降会减小它们的 logit。

### 6. 残差连接的反向传播

残差连接的梯度规则：

```text
h = x + proj
反向：dx += dh, dproj += dh
```

梯度会分叉，也会在多条路径汇总。理解“分叉 + 累加”，就能理解大部分手写 backward。

## 五、当前实验记录

当前增强实验：

- `steps`: 220 -> 1000
- `embed_dim`: 48 -> 96
- 语料：从短小自造文本替换为 Project Gutenberg 公版《水滸傳》片段
- 训练结果：loss 从约 `7.2785` 降到约 `2.0028`，中间最低到过约 `1.5756`
- 生成效果：开始模仿《水滸傳》语料风格，能出现“史進”“高俅”等人物与古白话句式

## 六、实践方法论

这个项目最有价值的不是某一次代码，而是学习闭环：

```text
读源码 -> 建概念地图 -> 写小 demo -> 跑实验 -> 记录现象 -> 更新 tracker/README -> 继续下一个概念
```

每个新概念都尽量沉淀为四层：

1. 直觉：一句话解释它在干什么。
2. 公式/机制：最小必要数学或流程。
3. 代码位置：指向实际实现。
4. 可运行 demo：用小数字验证理解。

## 七、迁移到新项目

以后遇到新项目，可以复用这套结构：

- `README.md`：入口、运行方式、文件地图、阅读路线。
- `AGENTS.md`：协作规则和同步要求。
- `tracker/PROJECT_TRACKER.md` 或 `tracker/LEARNING_TRACKER.md`：学习/实践进度。
- `knowledge_doc/KNOWLEDGE_BASE.md`：沉淀稳定结论。
- `code/test/demo_*.py` 或 `examples/`：每个关键概念一个最小 demo。
- `docs/` 或 `tracker/`：架构图、决策记录、排错记录。

通用原则：

- 不只问“代码怎么跑”，还要问“这个项目如何被我再次理解和复用”。
- 每次改动后同步 README、tracker、知识库或架构文档。
- 每次学习后留下可验证证据：命令、输出、截图、loss、生成样例或测试结果。

## 八、后续可继续沉淀

- Softmax 反向传播推导。
- Adam 优化器的动量与自适应学习率。
- Temperature 与 Top-K 采样。
- 字符级 tokenizer 与 BPE tokenizer 的差异。
- LayerNorm、多头注意力、多层 Transformer。
- 用 PyTorch 重写，让自动求导和手写反向传播互相校验。
