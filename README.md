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
│   │   ├── mini_transformer_lm.py  ← 🔥 v1 核心源码 (单层·单头·ReLU)
│   │   └── mini_transformer_v2.py  ← 🔥 v2 升级版 (3层·4头·Pre-LN·GELU)
│   ├── lib/
│   │   ├── model_architecture.py   ← 架构图 ASCII 源码
│   │   └── convert_kaggle_data.py  ← 🔧 Kaggle→训练语料转换脚本
│   └── test/
│       ├── demo_cross_entropy.py   ← 🧪
│       ├── demo_dlogits.py         ← 🧪
│       ├── demo_loss_and_grads.py  ← 🧪
│       ├── demo_embedding.py       ← 🧪
│       ├── demo_qkv_projection.py  ← 🧪
│       ├── demo_adam.py            ← 🧪
│       ├── demo_grad_clip.py       ← 🧪
│       ├── demo_multihead.py        ← 🧪
│       ├── demo_layernorm_deep.py    ← 🧪
│       ├── demo_activation_functions.py ← 🧪
│       ├── demo_softmax_backward.py ← 🧪
│       └── eval_generation_cases.py ← ✅ 批量生成测试用例
├── tracker/                    ← 📚 学习追踪 & 架构文档
│   ├── LEARNING_TRACKER.md     ← 🗺️ 学习进度追踪器
│   ├── LEARNING_PLAN.md        ← 📋 学习计划
│   ├── EXPERIMENTS.md          ← 🧪 实验记录 (v1-v11)
│   └── model_architecture.md   ← 📐 Mermaid 架构流程图
├── knowledge_doc/              ← 📒 知识库与实践方法论
│   ├── KNOWLEDGE_BASE.md
│   └── agent_llm_practice_series/
│       └── 01_agent_to_llm_practice.md  ← 完整实践复盘
├── data/train_data/         ← 训练语料（合成电商用户画像/商品画像/意图/行为 + Kaggle真实行为/订单数据 + DummyJSON假商品 + UCI真实匿名会话/交易 + AI消费者行为）
│   ├── ecommerce_profiles.txt              ← 8个合成电商用户画像
│   ├── ecommerce_product_profiles.txt      ← 10个合成商品画像
│   ├── ecommerce_behavior_events.txt       ← 8个合成浏览/搜索/加购/下单行为
│   ├── ecommerce_intent_qa.txt             ← 意图识别与推荐问答
│   ├── ecommerce_user_intent_bindings.txt  ← 用户-意图-商品强绑定修复语料
│   ├── ecommerce_product_attribute_qa.txt  ← 商品属性与人货匹配问答
│   ├── ecommerce_public_dummyjson_products.txt    ← DummyJSON 公开假商品语料
│   ├── ecommerce_public_product_catalog_bulk.txt  ← DummyJSON + Fake Store 批量商品
│   ├── ecommerce_real_uci_online_shoppers_sessions.txt    ← UCI 真实匿名会话
│   ├── ecommerce_real_uci_online_retail_transactions.txt  ← UCI 真实匿名交易用户
│   ├── ecommerce_kaggle_users.txt          ← 🆕 Kaggle eCommerce 真实行为用户画像 (40人)
│   ├── ecommerce_kaggle_qa.txt             ← 🆕 Kaggle eCommerce 用户Q&A (40组)
│   ├── ecommerce_ai_consumer_users.txt     ← 🆕 AI消费者行为用户画像 (40人)
│   ├── ecommerce_ai_consumer_products.txt  ← 🆕 AI消费者行为商品画像 (40个)
│   ├── ecommerce_ai_consumer_qa.txt        ← 🆕 AI消费者行为Q&A (40组)
│   ├── all_train_stage1.txt               ← 阶段1：商品目录预训练语料 (自动合并)
│   └── all_train_stage2.txt               ← 阶段2：本地用户意图微调语料 (自动合并)
├── checkpoints/                ← 训练后保存模型参数
├── logs/                       ← 每次训练的 step/loss/生成样例日志
├── README.md                   ← 📖 项目说明
├── AGENTS.md                   ← 🤖 Agent 协作规范
├── run_demo.sh                 ← 🚀 一键训练+生成 (v1)
├── run_demo_v2.sh              ← 🚀 一键训练+生成 (v2 升级版)
├── run_demo_v3.sh              ← 🚀 一键训练+生成 (v3 warmup+cosine)
├── requirements.txt
```

> 💡 Demo 移到了 [`code/test/`](code/test/)，核心源码在 [`code/src/mini_transformer_lm.py`](code/src/mini_transformer_lm.py)。

## 运行方式

当前机器的系统 `python3` 没有 NumPy，但 Codex 桌面内置 Python 有 NumPy，所以可以直接运行：

```bash
./run_demo.sh
```

脚本会实时打印训练过程，并同步保存到 `logs/train_YYYYMMDD_HHMM.log`。日志里包含执行开始/结束时间、各阶段耗时、数据规模、模型参数、每个记录点的 `step/loss/grad_norm/step_sec/avg_step_sec/elapsed_sec`、checkpoint 路径、最终生成样例和批量测试结果。当前脚本采用两阶段训练：先用公开商品目录预训练，再用本地用户意图语料微调；训练样本之间会插入 `<|EOS|>` 分隔符。

> 约定：所有训练、批量评估、长时间实验都必须写入 `logs/`。如果不通过 `run_demo.sh`，手动命令也要用 `tee` 保存输出，例如 `... 2>&1 | tee logs/manual_YYYYMMDD_HHMM.log`。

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
/Users/mac/.cache/codex-runtimes/codex-primary-runtime/dependencies/python/bin/python3 code/src/mini_transformer_lm.py generate --prompt "问：用户U1001近期最可能的购买意图是什么？答："
```

如果你使用自己的 Python 环境，先安装依赖：

```bash
python3 -m pip install -r requirements.txt
python3 code/src/mini_transformer_lm.py train
python3 code/src/mini_transformer_lm.py generate --prompt "问：用户U1001近期最可能的购买意图是什么？答："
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

> 💡 需要逐概念深入理解？打开 [`tracker/LEARNING_TRACKER.md`](tracker/LEARNING_TRACKER.md)，里面有分阶段学习计划 (25/32 话题已覆盖) + 11 个配套 Demo + Mermaid 架构图。
> 想看完整实践复盘？读 [`knowledge_doc/agent_llm_practice_series/01_agent_to_llm_practice.md`](knowledge_doc/agent_llm_practice_series/01_agent_to_llm_practice.md)。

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
| 训练语料 | `data/train_data/` | 合成电商用户画像/商品/行为/意图QA + Kaggle真实行为订单(500人) + AI消费者行为(5000人) + DummyJSON/Fake Store公开假商品 + UCI真实匿名会话/交易 |

### 🔥 v2 升级版 (`mini_transformer_v2.py`)

在 v1 基础上实现了四项架构升级（纯 NumPy 手写反向传播）：

| 升级 | v1 | v2 |
|:-----|:---|:---|
| 层数 | 1 | **3** |
| 注意力头 | 单头 | **4 头 (d_head=32)** |
| 激活函数 | ReLU | **GELU** |
| 归一化 | 无 | **Pre-LN LayerNorm** |
| FFN 宽度 | 256 | **512** |
| 参数量 | ~0.8M | ~0.83M |

```bash
# 运行 v2 两阶段训练
./run_demo_v2.sh

# 手动训练
python3 code/src/mini_transformer_v2.py train \
  --embed-dim 128 --hidden-dim 512 --num-heads 4 --num-layers 3 \
  --steps 3000
```

最新实验详见 [`tracker/EXPERIMENTS.md`](tracker/EXPERIMENTS.md)（当前 v11: stage2 loss=0.1257, 5/8 eval pass, 54 参数梯度校验全部通过）。

## 下一步学习路线

1. 继续调大 `steps` 到 5000+，观察生成质量变化。
2. 增加更多电商类目、用户生命周期样本（新客/复购/流失风险）。
3. 把字符级 tokenizer 换成 BPE tokenizer，接近真实 LLM。
4. 用 PyTorch 重写 v1 模型，学习框架自动反向传播。
5. ~~加多层 Transformer、多头注意力、LayerNorm~~ ✅ 已在 v2 实现。
