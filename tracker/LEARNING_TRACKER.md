# 🗺️ Transformer LM 学习追踪器

> 从 0 开始，逐层拆解一个 NumPy 手写 GPT 风格语言模型。
> 核心源码：[`../code/src/mini_transformer_lm.py`](../code/src/mini_transformer_lm.py) (≈595 行)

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

- [x] **3.6 为什么用 ReLU 而非 GELU / Swish？**
  - ReLU: `max(0,x)` — 负数全变 0（神经元死亡），梯度不连续
  - GELU: `x×Φ(x)` — 平滑过渡 + 负数保留微小负值 → 梯度永不为 0 + 自带"软 Dropout"
  - 你的代码用 ReLU 因为单层足够简单；GPT-3 用 GELU 因为 96 层需要平滑梯度
  - 组合: GELU + Dropout = 激活平滑 + 随机关闭 → 深层网络稳定训练
  - 🔥 已实现：[`mini_transformer_v2.py`](../code/src/mini_transformer_v2.py) 使用 GELU (tanh近似) + 解析导数 `gelu_grad`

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
  - 历史实验：`steps=1000`、`embed_dim=96`，语料曾换成 Project Gutenberg 公版《水滸傳》片段
  - 观察：loss 从 `7.2785` 下降到约 `2.0028`，生成文本开始出现对应语料风格
  - 📎 代码：[`run_demo.sh`](../run_demo.sh)；默认参数见 [`mini_transformer_lm.py`](../code/src/mini_transformer_lm.py#L512-L524)

- [x] **4.8 知识库沉淀** — 把项目学习过程整理成可迁移的方法论
  - 理解：稳定结论进入知识库，阶段性任务留在 tracker，入口说明留在 README
  - 笔记：[`KNOWLEDGE_BASE.md`](../knowledge_doc/KNOWLEDGE_BASE.md)

- [x] **4.9 训练语料场景切换：电商用户画像/商品画像/意图/行为**
  - 理解：小模型会模仿训练语料的文本分布；换语料就是换它最容易生成的场景模式
  - 本次实验：从水滸傳/泛 QA 切换为合成电商用户画像、商品画像、行为序列和意图问答
  - 关键规范：源语料可追踪，`all_train.txt` 只作为生成合并文件并保持 Git 忽略
  - 最新补强：`ecommerce_real_session_targeted_qa.txt` 扩展到 R5032，覆盖成交状态、运营动作、判断依据、规则问法和 R500x/U100x 防混淆；测试侧新增 `real_session_r500x_curated_qa.txt`
  - 复训结果：Torch Char v15 将 40 条扩展评估从未重训 16/40 提升到 40/40；下一批短板是 U200x/U300x/P400x 和自由改写问法
  - 公开语料：新增 DummyJSON/FakeStore/Platzi 商品与购物车公开 API 语料，训练侧 145 块、测试侧 39 块；尚未基于这批数据重训
  - 📎 语料：[`data/train_data/`](../data/train_data/)；脚本：[`run_demo.sh`](../run_demo.sh)

- [x] **4.4 Tokenizer (`CharTokenizer`)**
  - CharTokenizer: 一字一 token，`sorted(set(text))` 5 行搞定，完全可逆，OOV 免疫
  - BPE: 统计高频相邻 token 对 → 合并 → 子词 token，语义密度高但实现复杂
  - 你的代码用 CharTokenizer 是刻意的教学选择，BPE 在生产中使用

- [x] **4.5 Adam 优化器**
  - 理解：Adam = Momentum(惯性导航) + RMSprop(自适应刹车) + 偏差校正(起步不熄火)
  - 关键：`m = β₁m + (1-β₁)g`（方向记忆），`v = β₂v + (1-β₂)g²`（陡峭度估计），`w -= lr·m̂/(√v̂+ε)`
  - 解决两大困难：各向异性（不同参数量级差百倍）+ 梯度噪声（mini-batch 随机性）
  - 📎 代码：[L378-L396](../code/src/mini_transformer_lm.py#L378-L396)
  - 🧪 Demo：[`demo_adam.py`](../code/test/demo_adam.py) — SGD/Momentum/RMSprop/Adam 四种优化器在各项异性+噪声曲面上的对比 + Adam 内部状态逐变量追踪

- [x] **4.6 梯度裁剪 (`clip_grad_norm`)**
  - 理解：所有梯度的总 L2 范数超过阈值 → 等比例缩小（保持方向，只限步长）
  - 关键："loss 越小 grad_norm 反而越大" — 因为参数在长大（σ 从 0.02→0.5），激活值变大，梯度自然变大；dlogits 的缩小（~20x）远不如参数³的增长（~4000x）
  - 📎 代码：[L399-L405](../code/src/mini_transformer_lm.py#L399-L405) + 调用点 [L475](../code/src/mini_transformer_lm.py#L475)
  - 🧪 Demo：[`demo_grad_clip.py`](../code/test/demo_grad_clip.py) — 手算裁剪过程 + 解析 loss↓&grad↑ 悖论 + 模拟有无裁剪的全流程

- [x] **4.10 Warmup + Cosine Decay**
  - 理解：warmup 先用小学习率让深层模型稳定起步，cosine decay 后半段逐渐减小步长做细致收敛
  - 关键：v3 在 v2 架构不变的前提下，把 stage2 loss 从 0.1257 降到 0.0827，batch eval 从 5/8 提升到 6/8
  - 📎 代码：[`learning_rate_at_step`](../code/src/mini_transformer_v2.py)；脚本：[`run_demo_v3.sh`](../run_demo_v3.sh)
  - 🧪 Demo：[`demo_lr_schedule.py`](../code/test/demo_lr_schedule.py) — 手算 warmup/cosine 关键点 + 三种调度策略对比
  - 🧪 记录：[`EXPERIMENTS.md`](EXPERIMENTS.md) — v12/v3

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

- [x] **6.1 Multi-Head Attention**
  - 理解：把 embed_dim 切成 num_heads 份（每份 d_head），每份独立做 Attention → 拼接 → Wo 融合
  - 关键：不是魔法，是"分头行动"；参数量完全不变（单头 4×c² = 多头 h×3×c×d_head + c²）
  - 效果：不同头自然分化（初始化不同 + 梯度各自更新），语法/指代/语义/位置各有专攻
  - 🧪 Demo：[`demo_multihead.py`](../code/test/demo_multihead.py)
  - 🔥 已实现：[`mini_transformer_v2.py`](../code/src/mini_transformer_v2.py) — 4头完整前向+反向传播，54参数梯度校验通过
- [x] **6.2 LayerNorm**
  - 理解：沿特征维度归一化 `y = γ×(x-μ)/σ + β`，把每个 token 的激活值拉到 mean=0, std=1 的安全范围
  - 关键：每层输入处做 LN（Pre-LN），阻断信号在深层网络中的指数膨胀
  - 🧪 Demo：[`demo_layernorm_deep.py`](../code/test/demo_layernorm_deep.py)
  - 🔥 已实现：[`mini_transformer_v2.py`](../code/src/mini_transformer_v2.py) — 7个 LayerNorm (每层2+final1), 完整LN反向传播
- [x] **6.3 多层堆叠**
  - 理解：N 个 Transformer Block 串联 → 更强的表达能力 → 更低 loss
  - 关键：没有 LayerNorm 的深层网络，信号/梯度在层间指数膨胀/消失；Pre-LN + 残差让任意深度都稳定
  - 🧪 Demo：[`demo_layernorm_deep.py`](../code/test/demo_layernorm_deep.py)
  - 🔥 已实现：[`mini_transformer_v2.py`](../code/src/mini_transformer_v2.py) — 3层Transformer, stage2 loss=0.1257, eval 5/8
- [x] **6.4 BPE Tokenizer** — 子词分词，接近真实 LLM
  - 理解：BPE 能把常见片段合并成子词，降低序列长度，提高同样 block_size 下的有效上下文
  - 关键：当前纯 Python BPE 在小中文训练样本上合并规则不足，v13 loss 很低但生成乱码，基础 eval 仅 1/8
  - 🧪 Demo：[`demo_bpe_tokenizer.py`](../code/test/demo_bpe_tokenizer.py)
  - 结论：BPE 概念已验证；当前项目默认继续用 CharTokenizer，后续如继续 BPE 应改用更成熟的 tokenizer 实现
- [x] **6.5 PyTorch 重写** — `loss.backward()` 自动求导
  - 理解：保留 v2/v3 的 3层、4头、Pre-LN、GELU 结构，用 PyTorch autograd 替代手写反向传播
  - 关键：v14 PyTorch + CharTokenizer 在约 11 分钟完成两阶段训练，基础 eval 6/8，速度约为 NumPy v3 的 5 倍
  - 📎 代码：[`mini_transformer_torch.py`](../code/src/mini_transformer_torch.py)；脚本：[`run_demo_torch.sh`](../run_demo_torch.sh)
- [x] **6.6 预训练→微调→对齐 三阶段训练**
  - 理解：预训练学通用表示，微调学特定能力，对齐（RLHF/DPO）学人类偏好
  - 关键：0.9M 参数模型不适合零样本泛化；数据分布变了→需预训练+微调，只是强调已有知识→只需微调
  - 笔记：[KNOWLEDGE_BASE.md §3.7](../knowledge_doc/KNOWLEDGE_BASE.md)
- [x] **6.7 DPO vs RLHF/PPO**
  - 理解：DPO 只需 1 条公式直接优化偏好差距；RLHF/PPO 需要 4 个模型+强化学习
  - 🧪 Demo：[`demo_dpo_ppo.py`](../code/test/demo_dpo_ppo.py)
  - 📎 数据：[`preference_pairs.txt`](../data/train_data/preference_pairs.txt) (10 对)
- [x] **6.8 思维链 (Chain of Thought)** — 让模型先推理再回答
  - 理解：CoT 把"一步跳到答案"拆成多步简单推理，每一步都在模型能力范围内
  - 🧪 Demo：[`demo_chain_of_thought.py`](../code/test/demo_chain_of_thought.py)
  - 笔记：[fundamentals/chain_of_thought.md](../knowledge_doc/fundamentals/chain_of_thought.md)
- [x] **6.9 训练 vs 推理资源需求** — 训练比推理多 10 倍资源
  - 理解：训练 = forward + backward + 优化器状态，推理 = forward only
  - 笔记：[fundamentals/training_vs_inference.md](../knowledge_doc/fundamentals/training_vs_inference.md)
- [ ] **6.10 训练一个稍大的模型** — 增大 embed_dim / 层数 / 数据

---

## 📁 文件地图

```
LLM_learning/
├── code/                       ← 💻 所有代码
│   ├── src/
│   │   ├── mini_transformer_lm.py  ← 🔥 v1 核心源码 (单层·单头·ReLU)
│   │   ├── mini_transformer_v2.py  ← 🔥 v2/v3 NumPy版 (3层·4头·Pre-LN·GELU)
│   │   └── mini_transformer_torch.py ← 🔥 v4 PyTorch版 (Char/BPE + autograd)
│   ├── lib/
│   │   ├── model_architecture.py   ← 📐 架构图 ASCII 源码 (可运行)
│   │   └── convert_kaggle_data.py  ← 🔧 Kaggle→训练语料转换脚本
│   └── test/
│       ├── demo_cross_entropy.py   ← 🧪 Loss & dlogits 三场景对比
│       ├── demo_dlogits.py         ← 🧪 dlogits 逐步手算 & 三种场景
│       ├── demo_loss_and_grads.py  ← 🧪 手动反向传播 + 数值梯度校验
│       ├── demo_embedding.py       ← 🧪 tok_emb + pos_emb 查表&加法
│       ├── demo_adam.py             ← 🧪 SGD/Momentum/RMSprop/Adam 对比 + 内部状态追踪
│       ├── demo_grad_clip.py        ← 🧪 梯度裁剪机制 + loss↓&grad↑ 悖论解析
│       ├── demo_multihead.py        ← 🧪 单头 vs 多头全流程 + 4种注意力模式可视化
│       ├── demo_layernorm_deep.py   ← 🧪 LayerNorm手算 + 1/3层训练对比 + 激活值分布
│       ├── demo_activation_functions.py ← 🧪 ReLU/GELU/SiLU 对比 + 梯度特性
│       ├── demo_softmax_backward.py ← 🧪 Softmax 反向传播手算验证
│       ├── demo_lr_schedule.py      ← 🧪 Warmup/Cosine 学习率调度
│       ├── demo_bpe_tokenizer.py    ← 🧪 BPE 合并规则与压缩率演示
│       ├── eval_generation_cases.py ← ✅ 基础批量生成测试用例
│       ├── eval_generation_extended.py ← ✅ 扩展生成测试用例
│       └── demo_qkv_projection.py  ← 🧪 x@Wq 手算验证 & QKV 直觉
├── README.md                   ← 📖 项目说明 & 运行方式
├── AGENTS.md                   ← 🤖 Agent 协作规范 (本文档的守门人)
├── run_demo.sh                 ← 🚀 一键训练+生成 (v1)
├── run_demo_v2.sh              ← 🚀 一键训练+生成 (v2 升级版)
├── run_demo_v3.sh              ← 🚀 一键训练+生成 (v3 warmup+cosine)
├── run_demo_torch.sh           ← 🚀 v4 PyTorch CharTokenizer 两阶段训练
├── logs/                       ← 🧾 训练日志（step/loss/grad_norm/sample）
├── requirements.txt
│
├── data/train_data/
│   ├── ecommerce_profiles.txt        ← 合成电商用户画像
│   ├── ecommerce_behavior_events.txt ← 合成浏览/搜索/加购/下单行为
│   ├── ecommerce_intent_qa.txt       ← 意图识别与推荐问答
│   ├── ecommerce_user_intent_bindings.txt ← 用户-意图-商品强绑定修复语料
│   ├── ecommerce_real_session_targeted_qa.txt ← R500x 真实会话专项 QA（成交状态/运营动作/判断依据/规则问法）
│   ├── ecommerce_paraphrase_targeted_qa.txt ← 改写问法专项 QA
│   ├── ecommerce_product_profiles.txt      ← 合成商品画像与属性
│   ├── ecommerce_product_attribute_qa.txt  ← 商品属性与人货匹配问答
│   ├── ecommerce_public_dummyjson_products.txt ← DummyJSON 公开假商品改写语料
│   ├── ecommerce_public_product_catalog_bulk.txt ← DummyJSON + Fake Store 批量公开假商品语料
│   ├── ecommerce_real_uci_online_shoppers_sessions.txt ← UCI 真实匿名电商会话语料
│   ├── ecommerce_real_uci_online_retail_transactions.txt ← UCI 真实匿名用户交易序列语料
│   ├── ecommerce_kaggle_users.txt          ← 🆕 Kaggle eCommerce 500人行为数据→40人用户画像
│   ├── ecommerce_kaggle_qa.txt             ← 🆕 Kaggle eCommerce Q&A (40组)
│   ├── ecommerce_ai_consumer_users.txt     ← 🆕 AI-Driven Consumer 5000人→40人画像
│   ├── ecommerce_ai_consumer_products.txt  ← 🆕 AI-Driven Consumer 商品画像 (40个)
│   ├── ecommerce_ai_consumer_qa.txt        ← 🆕 AI-Driven Consumer Q&A (40组)
│   ├── all_train_stage1.txt          ← 自动生成：商品目录预训练语料 + EOS
│   ├── all_train_stage2.txt          ← 自动生成：本地意图微调语料 + EOS
│   └── all_train.txt                 ← 自动合并的训练文件（Git 忽略）
│
├── checkpoints/                ← 训练后保存模型参数 (含时间戳副本)
│
├── tracker/                    ← 📚 学习追踪 & 架构文档
│   ├── LEARNING_TRACKER.md     ← 🗺️ 学习追踪器 (33个话题 + checkbox)
│   ├── LEARNING_PLAN.md        ← 📖 学习计划文档 (阶段路线图)
│   ├── EXPERIMENTS.md          ← 🧪 实验记录 (参数 + loss 对比)
│   └── model_architecture.md   ← 📐 完整架构图 (Mermaid 流程图)
│
├── knowledge_doc/              ← 📒 知识库与系列文章
│   ├── KNOWLEDGE_BASE.md
│   └── agent_llm_practice_series/
│       └── 01_agent_to_llm_practice.md
│
└── zzd_memory/ → (已移至 workspace 根 zzd_memory/llm_learning/)
```

---

## 📊 统计

| 指标 | 数值 |
|------|:----:|
| 已覆盖话题 | **32** |
| 待深入话题 | **1** |
| 配套 Demo 文件 | **14** |
| 文档页 | **8** (README + AGENTS + TRACKER + PLAN + EXPERIMENTS + ARCHITECTURE + KB + SERIES) |
| 核心源码行数 | **v1≈595 / v2≈683** |

---

> 💡 **使用建议**：每理解一个话题，勾选对应的 checkbox。Demo 文件和核心代码对照着看效果最好。
>
> 最后更新：2026-05-31
