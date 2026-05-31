# 从 0 到 1 学一个迷你大模型

这个目录里是一个可运行的教学 demo：先用 NumPy 从零手写一个极小的 GPT 风格语言模型，再用 PyTorch 重写同一条主线来学习自动反向传播。它不是商业级大模型，但它包含大模型最关键的骨架：分词、嵌入、位置编码、因果自注意力、前馈网络、残差连接、交叉熵损失、反向传播、参数更新和文本生成。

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
│   │   ├── mini_transformer_v2.py  ← 🔥 v2/v3 NumPy版 (3层·4头·Pre-LN·GELU)
│   │   └── mini_transformer_torch.py ← 🔥 v4 PyTorch版 (Char/BPE + autograd)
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
│       ├── demo_lr_schedule.py      ← 🧪
│       ├── demo_bpe_tokenizer.py    ← 🧪
│       ├── demo_dpo_ppo.py          ← 🧪 DPO vs PPO 对齐方法对比
│       ├── demo_chain_of_thought.py  ← 🧪 思维链 (CoT) 效果验证
│       ├── eval_generation_cases.py ← ✅ 基础批量生成测试用例
│       └── eval_generation_extended.py ← ✅ 扩展生成测试用例
├── tracker/                    ← 📚 学习追踪 & 架构文档
│   ├── LEARNING_TRACKER.md     ← 🗺️ 学习进度追踪器
│   ├── LEARNING_PLAN.md        ← 📋 学习计划
│   ├── EXPERIMENTS.md          ← 🧪 实验记录 (v1-v14 / torch)
│   └── model_architecture.md   ← 📐 Mermaid 架构流程图
├── knowledge_doc/              ← 📒 知识库与实践方法论
│   ├── KNOWLEDGE_BASE.md
│   ├── fundamentals/             ← 📖 基础知识（不涉及具体推导）
│   │   ├── forward_vs_generate.md    ← forward vs generate
│   │   ├── training_three_stages.md  ← 预训练→微调→对齐
│   │   ├── numpy_vs_pytorch.md       ← NumPy vs PyTorch 实现对比
│   │   ├── char_vs_bpe.md            ← 字符级 vs BPE tokenizer
│   │   ├── chain_of_thought.md       ← 思维链 (CoT)
│   │   └── training_vs_inference.md  ← 训练 vs 推理资源对比
│   └── agent_llm_practice_series/
│       └── 01_agent_to_llm_practice.md  ← 完整实践复盘
├── data/train_data/         ← 训练语料（合成电商用户画像/商品画像/意图/行为 + Kaggle真实行为/订单数据 + DummyJSON假商品 + UCI真实匿名会话/交易 + AI消费者行为）
│   ├── ecommerce_profiles.txt              ← 8个合成电商用户画像
│   ├── ecommerce_product_profiles.txt      ← 10个合成商品画像
│   ├── ecommerce_behavior_events.txt       ← 8个合成浏览/搜索/加购/下单行为
│   ├── ecommerce_intent_qa.txt             ← 意图识别与推荐问答
│   ├── ecommerce_user_intent_bindings.txt  ← 用户-意图-商品强绑定修复语料
│   ├── ecommerce_real_session_targeted_qa.txt ← R500x真实会话专项QA（成交状态/运营动作/判断依据/规则问法）
│   ├── ecommerce_paraphrase_targeted_qa.txt ← 改写问法专项QA
│   ├── ecommerce_product_attribute_qa.txt  ← 商品属性与人货匹配问答
│   ├── ecommerce_public_dummyjson_products.txt    ← DummyJSON 公开假商品语料
│   ├── ecommerce_public_product_catalog_bulk.txt  ← DummyJSON + Fake Store 批量商品
│   ├── ecommerce_public_api_products_qa.txt        ← 公开电商 API 商品 QA（DummyJSON/FakeStore/Platzi）
│   ├── ecommerce_public_api_carts_qa.txt           ← 公开电商 API 购物车 QA（DummyJSON/FakeStore）
│   ├── ecommerce_context_qa.txt                    ← 检索增强短上下文 QA（训练模型按资料回答）
│   ├── ecommerce_real_uci_online_shoppers_sessions.txt    ← UCI 真实匿名会话
│   ├── ecommerce_real_uci_online_retail_transactions.txt  ← UCI 真实匿名交易用户
│   ├── ecommerce_kaggle_users.txt          ← 🆕 Kaggle eCommerce 真实行为用户画像 (40人)
│   ├── ecommerce_kaggle_qa.txt             ← 🆕 Kaggle eCommerce 用户Q&A (40组)
│   ├── ecommerce_ai_consumer_users.txt     ← 🆕 AI消费者行为用户画像 (40人)
│   ├── ecommerce_ai_consumer_products.txt  ← 🆕 AI消费者行为商品画像 (40个)
│   ├── ecommerce_ai_consumer_qa.txt        ← 🆕 AI消费者行为Q&A (40组)
│   ├── preference_pairs.txt               ← 🧪 DPO 偏好数据对（好回答 vs 坏回答）
│   ├── all_train_stage1.txt               ← 阶段1：商品目录预训练语料 (自动合并)
│   └── all_train_stage2.txt               ← 阶段2：本地用户意图微调语料 (自动合并)
├── data/test_data/          ← 测试语料（Olist/Clickstream/专项 curated QA）
│   ├── test_curated_18.txt                  ← 核心 curated 测试集
│   ├── real_session_r500x_curated_qa.txt    ← R500x 真实会话专项测试集
│   ├── public_ecommerce_api_curated_qa.txt  ← 公开电商 API 保留测试集
│   └── all_test_extended_qa.txt             ← 扩展测试合集
├── data/raw/public_ecommerce/ ← 公开 API 原始 JSON（无 FakeStore users 身份字段）
├── checkpoints/                ← 训练后保存模型参数
├── logs/                       ← 按日期归档的训练/评估日志
├── README.md                   ← 📖 项目说明
├── AGENTS.md                   ← 🤖 Agent 协作规范
├── run_demo.sh                 ← 🚀 一键训练+生成 (v1)
├── run_demo_v2.sh              ← 🚀 一键训练+生成 (v2 升级版)
├── run_demo_v3.sh              ← 🚀 一键训练+生成 (v3 warmup+cosine)
├── run_demo_torch.sh           ← 🚀 v4 PyTorch CharTokenizer 两阶段训练
├── requirements.txt
```

> 💡 Demo 移到了 [`code/test/`](code/test/)，核心源码在 [`code/src/mini_transformer_lm.py`](code/src/mini_transformer_lm.py)。

## 运行方式

当前机器的系统 `python3` 没有 NumPy，但 Codex 桌面内置 Python 有 NumPy，所以可以直接运行：

```bash
./run_demo.sh
```

脚本会实时打印训练过程，并同步保存到 `logs/YYYY-MM-DD/*.log`。日志里包含执行开始/结束时间、各阶段耗时、数据规模、模型参数、每个记录点的 `step/loss/grad_norm/lr/step_sec/elapsed_sec`、checkpoint 路径、最终生成样例和批量测试结果。当前脚本采用两阶段训练：先用公开商品目录预训练，再用本地用户意图语料微调；训练样本之间会插入 `<|EOS|>` 分隔符。

> 约定：所有训练、批量评估、长时间实验都必须写入 `logs/YYYY-MM-DD/`。日志文件名需要包含日期和小时分钟，例如 `manual_YYYYMMDD_HHMM.log`；日志开头需要写清楚执行 agent 和任务摘要。如果不通过脚本，手动命令也要用 `tee` 保存输出。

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

> 💡 需要逐概念深入理解？打开 [`tracker/LEARNING_TRACKER.md`](tracker/LEARNING_TRACKER.md)，里面有分阶段学习计划 (32/33 话题已覆盖) + 14 个配套 Demo + Mermaid 架构图。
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
| 总参数量 | NumPy≈0.84M / Torch Char≈0.91M / Torch BPE≈1.10M | 取决于 tokenizer 词表大小 |
| 训练语料 | `data/train_data/` | 合成电商用户画像/商品/行为/意图QA + Kaggle真实行为订单(500人) + AI消费者行为(5000人) + DummyJSON/Fake Store/Platzi公开假商品与购物车 + UCI真实匿名会话/交易 |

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

### ✅ v3 训练策略版

v3 沿用 v2 模型结构，主要验证训练策略升级：

- `warmup + cosine decay` 学习率调度
- stage1 从 2200 步增加到 2600 步，stage2 从 1600 步增加到 2400 步
- 本地用户-意图-商品绑定语料从 10x 增加到 12x

```bash
./run_demo_v3.sh
```

只评估不重训：

```bash
python3 code/test/eval_generation_extended.py --model checkpoints/mini_transformer_v3.npz
```

最新实验详见 [`tracker/EXPERIMENTS.md`](tracker/EXPERIMENTS.md)（当前 v15/Torch Char: R500x 数据补强后 stage2 loss=0.0830，基础 eval 8/8，40 条扩展 eval 40/40）。

### PyTorch 版最新架构

[`mini_transformer_torch.py`](code/src/mini_transformer_torch.py) 用 PyTorch 重写了当前 v2/v3 主线：3层 Transformer、4头注意力、Pre-LN、GELU、warmup+cosine，并用 autograd 自动反向传播。v4 已实测两条路线：

- **BPE tokenizer**：训练更快、token 更短，但当前纯 Python BPE 在小中文语料上生成会乱码，基础评估只有 `1/8`。
- **CharTokenizer**：更稳定、无乱码，PyTorch 速度仍明显快于 NumPy，基础评估 `6/8`，是当前推荐默认配置。

```bash
./run_demo_torch.sh
```

脚本会运行两阶段训练：

1. `data/train_data/all_train_stage1.txt`：公开商品目录和真实/合成大语料预训练。
2. `data/train_data/all_train_stage2.txt`：本地用户意图、实体绑定和专项 QA 微调。

训练后的基础生成评估会写入同一个日志。

### 🧪 DPO 对齐方法 Demo

[`demo_dpo_ppo.py`](code/test/demo_dpo_ppo.py) 对比了 GPT 训练流程第三阶段（对齐/偏好学习）的两种方法：

- **RLHF / PPO**：需要 4 个模型（Policy + Reference + Reward + Value），训练不稳定，不适合小模型。
- **DPO**：只需 1 条 loss 公式，直接优化 "好回答 vs 坏回答" 的偏好差距，0.9M 参数模型完全能跑。

偏好数据对已准备：[`preference_pairs.txt`](data/train_data/preference_pairs.txt)（10 对：正确匹配 vs 串ID/编造）。

```bash
python3 code/test/demo_dpo_ppo.py
```

真实 DPO 微调脚本也已加入：

```bash
python3 code/test/train_dpo_torch.py \
  --model checkpoints/mini_transformer_torch_v16_scale.pt \
  --out checkpoints/mini_transformer_torch_v16_scale_dpo.pt
```

最近一次 DPO 结果：偏好 margin 从 `3.55` 提升到 `13.39`，核心 eval `8/8`，固定扩展 eval `40/40`。

### 🔎 检索增强生成

公开商品/购物车 ID 属于长尾事实，当前最有效路线是短上下文检索：

```bash
python3 code/test/generate_with_context.py \
  --prompt "问：公开商品DP2008来自 DummyJSON，它属于什么类目？答：" \
  --mode generate
```

对 `public_ecommerce_api_curated_qa.txt` 的完整对照结果：

- 普通 generate：`12/64`
- 短上下文 generate：`64/64`
- 抽取式 context：`64/64`

日志：`logs/2026-05-31/eval_context_generation_compact_full_20260531_2206.log`。

如果当前环境还没有 PyTorch，先安装依赖：

```bash
python3 -m pip install -r requirements.txt
```

## 下一步学习路线

当前不建议继续盲目加大 `steps` 或参数量。v16 已在公开电商 API 语料补充后，把模型从约 0.91M 放大到 1.65M 参数并重训：核心 8 条与固定 40 条扩展评估依旧稳定，但 curated 文件只有 23/108，公开商品/购物车 holdout 几乎无法事实召回。下一步更适合按“评估 → 数据监督 → 训练对照 → 检索/机制升级”的顺序推进。

1. **先固定评估基线**：继续维护 `eval_generation_cases.py` 和 `eval_generation_extended.py`，所有评估日志统一写入 `logs/YYYY-MM-DD/*_YYYYMMDD_HHMM.log`，日志头保留 agent、任务摘要、模型、脚本和用例数。
2. **补强真实会话监督**：围绕 `ecommerce_real_session_targeted_qa.txt` 扩展 R500x 的成交状态、运营动作、判断依据、改写问法和负样本；测试侧用 `real_session_r500x_curated_qa.txt` 检查训练/测试标签是否一致，再用 40 条扩展评估集观察是否改善 `real_session*` 分组。
3. **用 Torch + CharTokenizer 作为默认训练路线**：`mini_transformer_torch.py` 已验证稳定；v15 是当前综合最稳基线，v16 scale 作为“加规模未解决 holdout 事实召回”的对照实验保留。
4. **补齐下一批薄弱数据**：重点补 U200x/U300x/P400x 生命周期、新类目、真实会话依据问法，以及公开电商 `DP/EP/FS/DC/FC` ID 的训练侧强绑定和改写问法；否则模型会回退到高频 `U100x/P200x/R500x` 模板。
5. ~~优先做检索式上下文注入实验~~ ✅ 已完成：短上下文检索把公开电商 holdout 从普通生成 `12/64` 提升到 `64/64`。注意上下文必须短，v16 的 `block_size=96`，长上下文会被截断。
6. **BPE 作为后续专题**：当前纯 Python BPE 在中文小语料上生成不稳，日常实验默认 CharTokenizer；继续研究 BPE 时优先使用成熟 tokenizer 或优化增量合并算法。
7. ~~用 PyTorch 重写当前最新 v2/v3 架构，并按两阶段训练/评估观察效果~~ ✅ 已完成。
8. ~~DPO 偏好对齐~~ ✅ 已完成第一版：`train_dpo_torch.py` 可对 `.pt` checkpoint 做 DPO 微调；现有 10 条偏好对已能拉大好/坏回答 margin，但对 public holdout 这类事实查表题仍需检索增强。
9. ~~适度增大模型容量并观察 loss/eval 变化~~ ✅ v16 已完成：embed 128→160、hidden 512→640、layers 3→4、block 64→96；loss 更低但 holdout 事实召回未改善。
10. ~~加多层 Transformer、多头注意力、LayerNorm~~ ✅ 已在 v2/v3/v4 主线实现。
