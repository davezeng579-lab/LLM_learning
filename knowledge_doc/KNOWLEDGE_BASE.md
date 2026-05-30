# LLM_learning 知识库

> 目标：把学习过程沉淀成可复用知识。每个概念 = 直觉 + 公式 + 代码位置 + Demo 验证。

---

## 一、项目定位

本项目包含两个版本的 NumPy 纯手写 GPT 模型，逐步升级：

| 文件 | 架构 | 行数 |
|------|------|:--:|
| `code/src/mini_transformer_lm.py` | 1层·单头·ReLU·无 LN | ~450 |
| `code/src/mini_transformer_v2.py` | 3层·4头·GELU·Pre-LN | ~660 |

学习原则：**看懂公式 → 找到代码 → 跑通 Demo → 勾选 tracker → 沉淀知识。**

## 专题文章

- [系列之一：用大模型 Agent 从 0 到 1 学大模型](agent_llm_practice_series/01_agent_to_llm_practice.md)

---

## 二、已掌握概念速查（按学习阶段）

### 第一阶段：Loss 与梯度

| 概念 | 一句话 | 代码位置 |
|------|--------|---------|
| **Cross Entropy Loss** | `-log(p_correct)` — 模型越自信且正确，loss 越小 | [L40-L53](code/src/mini_transformer_lm.py) |
| **dlogits** | `(softmax - one_hot) / N` — 正确位置梯度<0(增大logit)，错误>0(减小) | — |
| **Wlm 梯度** | `h2^T @ dlogits` — LM Head 参数的梯度来源于隐藏状态和上游梯度的矩阵乘 | [L250](code/src/mini_transformer_lm.py) |

### 第二阶段：手动反向传播

| 概念 | 一句话 |
|------|--------|
| **残差梯度三规则** | ①分叉: `dx=dh, dproj=dh` ②累加: `dx += dq·Wq^T + ...` ③不覆盖 |
| **ReLU 梯度** | `dff_pre = dff × (ff_pre > 0)` — 负半轴梯度为 0 |
| **Token 重复累加** | `add.at(tok_emb, idx, dx)` — 同一 token 出现多次，梯度累加 |

### 第三阶段：模型架构

| 概念 | 一句话 |
|------|--------|
| **Embedding** | `tok_emb[idx] + pos_emb[:steps]` — 查表 + 切片，加法不增维度 |
| **Q/K/V 投影** | 同一个 x 扮演三种角色 → 查询者、被查者、内容传递者 |
| **Scaled Dot-Product Attention** | `QK^T/√c` — 除 √c 防饱和 |
| **Causal Mask** | 下三角矩阵 — 预测第 N 个词不能偷看第 N+1 个 |
| **FFN** | `h → W1 → ReLU → W2 → ff_out`，维度 c→h→c，参数占比最大(53%) |
| **ReLU vs GELU** | ReLU=`max(0,x)` 硬截断(神经元会死)；GELU=`x·Φ(x)` 平滑+概率性(深层标配) |

### 第四阶段：训练与数据流

| 概念 | 一句话 | 代码位置 |
|------|--------|---------|
| **batch vs steps** | batch=并行句数，steps=每句 token 数 | — |
| **自监督** | Y = X 右移一位，标签免费 | [L407-L415](code/src/mini_transformer_lm.py) |
| **embed_dim = c** | 贯穿全文的"管道宽度"，残差要求维度一致 | — |
| **Tokenizer** | CharTokenizer: 一字一 token，简单可逆；BPE: 子词合并，语义密度高 | [L57-L79](code/src/mini_transformer_lm.py) |
| **Adam 优化器** | `w -= lr × m̂ / √v̂` — 惯性(EMA方向) + 自适应(EMA陡峭度) + 偏差校正 | [L378-L396](code/src/mini_transformer_lm.py) |
| **梯度裁剪** | 总范数超标 → 等比例缩放 → 方向不变，步长受控 | [L399-L405](code/src/mini_transformer_lm.py) |

### 第六阶段：进阶（已学）

| 概念 | 一句话 |
|------|--------|
| **Multi-Head Attention** | 把 c 切成 h×d_head，每份独立做 Attention → 拼回来 → Wo 融合；参数不变！ |
| **LayerNorm** | `y = γ×(x-μ)/σ + β` — 沿特征维归一化，信号"稳压器" |
| **多层堆叠** | N 个 Block 串联 → 更强；Pre-LN + 残差 → 任意深度都稳定 |
| **GELU + Dropout** | GELU 给负数区留梯度(不死神经元)，Dropout 随机关神经元(防过拟合) |

---

## 三、关键深入概念

### 3.1 Adam 优化器

```
公式:  m = β₁·m + (1-β₁)·g           ← 一阶矩（过去 10 步的平均方向）
      v = β₂·v + (1-β₂)·g²          ← 二阶矩（过去 1000 步的平均陡峭度）
      m̂ = m/(1-β₁ᵗ), v̂ = v/(1-β₂ᵗ)  ← 偏差校正
      w -= lr × m̂ / (√v̂ + ε)         ← 方向 ÷ 自适应步长

核心价值: 解决两项困难:
  ① 各向异性: 不同参数的梯度量级差百倍 → √v̂ 自适应缩放
  ② 梯度噪声: mini-batch 随机性 → m̂ 平滑方向

对比: SGD(一刀切) < Momentum(有惯性) < RMSprop(自适应) < Adam(惯性+自适应)
```

### 3.2 梯度裁剪 & "loss↓但grad↑"悖论

```
grad_norm ∝ param³ × (1-prob_correct) / N

loss 下降 → prob_correct 上升 → (1-prob) 缩小 (~20x)
但同时参数在长大 (σ 从 0.02→0.5, ~25x) → param³ 膨胀 (~15000x)
→ 15000x 碾压 20x → grad_norm 总体越来越大！

梯度裁剪在"梯度变大 → 更新变大"这一环上打断正反馈循环。
```

### 3.3 Multi-Head Attention

```
不是魔法，是"分头行动":
  embed_dim = num_heads × d_head  (128 = 4 × 32)
  每个头在自己的 32 维子空间做 Attention
  4 个头 → 4 个注意力矩阵 → 4 种模式(语法/指代/语义/位置)

参数量: 单头=4c², 多头=h×3×c×d_head + c² = 完全相同！
头分化是训练中自然涌现的(初始化不同 + 梯度各自更新)。
```

### 3.4 LayerNorm + 深层堆叠

```
Pre-LN 结构:  x → LN → Attention → +x → LN → FFN → +x

LayerNorm: y = γ×(x-μ)/σ + β → 信号稳压器
  → 不管上一层输出多大/多小，下一层收到的都是 mean=0, std=1 的标准化信号
  → 没有 LN 时 N 层导致信号指数膨胀(1.3^N)

多层的威力: 更多 Block = 更强表达能力 = 更低 loss
多层的代价: 需要 LN + 残差双保险才能稳定训练
```

### 3.5 GELU + Dropout

```
激活函数对比:
  ReLU:  max(0, x)    → 负数区梯度=0 → "死神经元"
  GELU:  x × Φ(x)     → 平滑过渡 + 负数保留微小负值 → 梯度永不为 0

Dropout: 训练时随机关闭 p% 的神经元 → 每个人都不能依赖别人 → 防过拟合

组合: GELU 保证梯度不消失 + Dropout 保证不依赖特定神经元 → 深层网络稳定
```

---

## 四、配套 Demo 清单（9 个）

| # | Demo | 对应概念 |
|:--|------|---------|
| 1 | `demo_cross_entropy.py` | Cross Entropy Loss 三场景对比 |
| 2 | `demo_dlogits.py` | dlogits 逐步手算 |
| 3 | `demo_loss_and_grads.py` | 手动反向传播 + 数值梯度校验 |
| 4 | `demo_embedding.py` | tok_emb + pos_emb |
| 5 | `demo_qkv_projection.py` | x@Wq 手算验证 |
| 6 | `demo_adam.py` | SGD/Momentum/RMSprop/Adam 对比 |
| 7 | `demo_grad_clip.py` | 梯度裁剪 + loss↓&grad↑ 悖论 |
| 8 | `demo_multihead.py` | 单头 vs 4头 + 注意力可视化 |
| 9 | `demo_layernorm_deep.py` | LayerNorm + 1/3层训练对比 |

运行: `python3 code/test/demo_<name>.py`

---

## 五、实践方法论

### 学习闭环

```
读源码 → 建概念地图 → 写小 Demo → 跑实验对比 → 记录现象 → 更新 tracker → 继续
```

### 四层沉淀

1. **直觉**: 一句话解释它干什么
2. **公式/机制**: 最小必要数学
3. **代码位置**: 指向实际实现
4. **可运行 Demo**: 小数字验证理解

### Agent 同步规则

任何概念讨论后必须: 更新 tracker ✓ → 沉淀知识 ✓ → 维护 Demo 清单 ✓ → 更新 README 统计 ✓

---

## 六、当前进度

```
已覆盖: 25/32 话题    待深入: 7 个
  阶段一: ✅✅✅⬜  (4/4 → 缺 1.4 Softmax 数学推导)
  阶段二: ✅✅✅✅⬜  (4/5 → 缺 2.5 Softmax 反向传播推导)
  阶段三: ✅✅✅✅✅✅  (6/6 ✓)
  阶段四: ✅✅✅✅✅✅✅✅✅  (9/9 ✓)
  阶段五: ⬜⬜⬜  (0/3 → Temperature/Top-K/自回归)
  阶段六: ✅✅✅⬜⬜⬜  (3/6 → 缺 BPE/PyTorch/大模型)

Demo: 11 个   文档: README + TRACKER + KNOWLEDGE_BASE + ARCHITECTURE
v2 架构: 3层+4头+Pre-LN+GELU, ~0.83M params, stage2 loss=0.1257, eval 5/8
v2 架构: 3层+4头+Pre-LN+GELU, ~0.83M params, stage2 loss=0.1257, eval 5/8
```

---

## 七、迁移到新项目

以后遇到新项目可复用这套结构:

- `README.md`: 入口、运行方式、文件地图、阅读路线
- `AGENTS.md`: 协作规则、同步清单、文件职责表
- `tracker/LEARNING_TRACKER.md`: 分阶段学习进度 + checkbox
- `knowledge_doc/KNOWLEDGE_BASE.md`: 沉淀稳定结论 + 概念速查
- `code/test/demo_*.py`: 每个关键概念一个最小可运行 demo
- `tracker/model_architecture.md`: Mermaid 架构图

通用原则:
- 不只问"怎么跑"，还要问"如何被再次理解和复用"
- 每次改动后同步: README、tracker、knowledge_doc、架构文档
- 每次学习后留下: 命令、输出、demo、loss 记录

---

> 最后更新：2026-05-30
