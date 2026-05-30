# MiniTransformerLM 模型结构详解

> 对照源码 [`mini_transformer_lm.py`](../code/src/mini_transformer_lm.py) `forward()` 方法 + [`mini_transformer_v2.py`](../code/src/mini_transformer_v2.py) v2 升级版
>
> 💡 配套 demo 文件 (11个)：[`demo_cross_entropy.py`](../code/test/demo_cross_entropy.py) · [`demo_dlogits.py`](../code/test/demo_dlogits.py) · [`demo_loss_and_grads.py`](../code/test/demo_loss_and_grads.py) · [`demo_embedding.py`](../code/test/demo_embedding.py) · [`demo_qkv_projection.py`](../code/test/demo_qkv_projection.py) · [`demo_adam.py`](../code/test/demo_adam.py) · [`demo_grad_clip.py`](../code/test/demo_grad_clip.py) · [`demo_multihead.py`](../code/test/demo_multihead.py) · [`demo_layernorm_deep.py`](../code/test/demo_layernorm_deep.py) · [`demo_activation_functions.py`](../code/test/demo_activation_functions.py) · [`demo_softmax_backward.py`](../code/test/demo_softmax_backward.py)

---

## 零、核心概念速查

开始前先搞清楚几个贯穿全文的符号：

| 符号 | 含义 | 在代码中的值（默认） | 说明 |
|:----:|:-----|:-------------------|:-----|
| `V` | vocab_size | 65 | 词表大小，共 65 个不同字符 |
| `S` | block_size | 256 | 最大序列长度（上下文窗口） |
| `c` | embed_dim | 128 | **最关键的数字**，所有中间向量的维度 |
| `h` | hidden_dim | 512 | FFN 隐藏层维度（通常是 `c` 的 4 倍） |
| `batch` | — | 可变（如 32） | 一次并行处理几句话 |
| `steps` | — | ≤ S | 当前输入序列有多少个 token |
| `@` | — | — | Python 矩阵乘法运算符，等价于 `np.matmul(A, B)` |

> 🔑 **`c` 为什么这么重要？** 从 `x` → `QKV` → `att_out` → `h` → `h2`，向量维度始终是 `c`。残差连接 `h = x + proj` 要求两者维度一致，所以整个模型像一条**宽度为 `c` 的管道**，只有 FFN 中间会临时膨胀到 `h`。

> 🔑 **`batch` 和 `steps` 的区别？**
> ```
> idx 形状 = (batch=2, steps=4)
>   batch → 2 句话并行处理，互不影响
>   steps → 每句话 4 个 token
> ```
> `batch` 让 GPU 一次算多句话（提效），`steps` 是句子本身的 token 数。

---

## 一、Forward 全流程

```mermaid
flowchart TB
    subgraph INPUT[" "]
        idx["<b>idx</b><br/>(batch, steps) = (2, 4)<br/>例: [[0, 1, 2, 3], [4, 0, 2, 1]]<br/><br/>📌 batch=2句话, steps=每句4个token<br/>📌 训练时 targets = idx 右移一位<br/>　 (自监督: 文本同时是X和Y)"]
    end

    subgraph EMB["① Embedding 层"]
        tok_emb["<b>tok_emb[idx]</b><br/>查表: 按 id 取行 → (batch, steps, c)<br/><br/>📌 参数 tok_emb (V,c) 随机初始化+训练学习<br/>📌 未被选中的行梯度为0"]
        pos_emb["<b>pos_emb[:steps]</b><br/>切片: 取前 steps 行 → (steps, c)<br/><br/>📌 参数 pos_emb (S,c) 随机初始化+训练学习<br/>📌 位置0永远用第0行,位置1用第1行..."]
        x["<b>x = tok_emb + pos_emb</b><br/>加法融合语义 + 位置 → (batch, steps, c)<br/><br/>📌 为什么是加法而非拼接?<br/>拼接 → 维度翻倍, 后续参数×4<br/>加法 → 维度不变, Wq/Wk/Wv 尺寸不变<br/>模型通过训练学会区分语义维度和位置维度"]
    end

    subgraph QKV["② Q / K / V 投影"]
        q["<b>q = x @ Wq</b> 参数: Wq (c,c)<br/>Query: 「我要找什么?」(主动查询)<br/><br/>📌 @ = 矩阵乘法 = np.matmul<br/>📌 (batch,steps,c) @ (c,c) → (batch,steps,c)<br/>📌 最后两维做矩阵乘法, batch维度广播"]
        k["<b>k = x @ Wk</b> 参数: Wk (c,c)<br/>Key: 「我是什么标签?」(被动被查)<br/><br/>📌 Wq≠Wk≠Wv → 同一个x扮演三种角色<br/>📌 例子: Q(吃)·K(苹果)→高分<br/>　　　 Q(吃)·K(我) →低分<br/>　 语言本就不对称, 所以投影矩阵也不同"]
        v["<b>v = x @ Wv</b> 参数: Wv (c,c)<br/>Value: 「我的实际内容是什么?」(传出信息)"]
    end

    subgraph ATTN["③ Scaled Dot-Product Attention"]
        scores["<b>scores = Q·Kᵀ / √c</b><br/>形状: (batch, steps, steps)<br/>scores[i,j]=位置i对位置j的关注度<br/><br/>📌 除以√c 防止点积过大导致softmax饱和<br/>📌 Q和K都是c维 → 点积≈c → 除√c后≈1"]
        mask["<b>causal mask</b><br/>下三角矩阵: j≤i 保留, j>i → -∞<br/><br/>📌 为什么叫causal(因果)?<br/>预测第N个词时只能看前N-1个词<br/>不能偷看未来 → 因果顺序"]
        att["<b>att = softmax(masked, axis=-1)</b><br/>每行归一化为概率分布, 和为1<br/><br/>📌 被mask的位置exp(-∞)→0<br/>📌 位置2只能attend位置0,1,2"]
        att_out["<b>att_out = att @ V</b><br/>用注意力权重对V加权平均<br/>形状回到: (batch, steps, c)"]
    end

    subgraph PROJ["④ Output Projection + Residual ①"]
        proj["<b>proj = att_out @ Wo + bo</b><br/>Wo (c,c), bo (c,)<br/>把多头注意力的输出投影回c维"]
        h["<b>h = x + proj</b> 🔗 残差连接①<br/><br/>📌 残差的意义:<br/>如果attention学坏了,模型可以<br/>退化为h≈x (跳过attention层)<br/>梯度也能直达embedding层"]
    end

    subgraph FFN["⑤ Feed-Forward Network"]
        ff_pre["<b>ff_pre = h @ W1 + b1</b><br/>维度扩张: c(128) → h(512)<br/>W1 (c,h), b1 (h,)<br/><br/>📌 为什么先扩张?<br/>更多神经元=更大容量<br/>典型的扩张比: h/c = 4"]
        ff["<b>ff = ReLU(ff_pre)</b><br/>负值→0, 正值原样通过<br/><br/>📌 ReLU引入非线性<br/>没有它, 多层线性变换=单层线性变换<br/>梯度规则: dff_pre = dff × (ff_pre>0)"]
        ff_out["<b>ff_out = ff @ W2 + b2</b><br/>维度压缩: h(512) → c(128)<br/>W2 (h,c), b2 (c,)<br/><br/>📌 必须压缩回c维<br/>残差连接要求h2维度=c"]
        h2["<b>h2 = h + ff_out</b> 🔗 残差连接②<br/><br/>📌 残差=信息高速路<br/>h2 = h + FFN(h)<br/>如果FFN学坏了,h2≈h也不差"]
    end

    subgraph HEAD["⑥ LM Head"]
        logits["<b>logits = h2 @ Wlm + blm</b><br/>映射回词表: c(128) → V(65)<br/>Wlm (c,V), blm (V,)<br/><br/>📌 每个token位置输出V个分数<br/>分数最高的token = 模型的首选预测"]
    end

    subgraph LOSS["⑦ Loss"]
        ce["<b>cross_entropy_with_grad(logits, targets)</b><br/><br/>📌 loss = -log(prob[正确答案])<br/>📌 dlogits = (prob - one_hot)/N<br/>　　 → 正确答案位置梯度为负(增大logit)<br/>　　 → 错误答案位置梯度为正(减小logit)<br/>📌 dlogits是整个反向传播的起点!"]
    end

    idx --> tok_emb
    idx --> pos_emb
    tok_emb --> x
    pos_emb --> x
    x --> q & k & v
    q --> scores
    k --> scores
    scores --> mask --> att
    att --> att_out
    v --> att_out
    att_out --> proj
    x --> h
    proj --> h
    h --> ff_pre --> ff --> ff_out
    h --> h2
    ff_out --> h2
    h2 --> logits --> ce

    style idx fill:#2d3436,color:#dfe6e9
    style x fill:#0984e3,color:#fff
    style h fill:#00b894,color:#fff
    style h2 fill:#00b894,color:#fff
    style att fill:#6c5ce7,color:#fff
    style ff fill:#e17055,color:#fff
    style ce fill:#d63031,color:#fff
```

---

## 二、残差连接 & 梯度流 (Backward)

```mermaid
flowchart LR
    subgraph FW["Forward (前向)"]
        direction TB
        f_x["x"]
        f_attn["QKV → att → Wo → proj"]
        f_h["h = x + proj 🔗①"]
        f_ffn["W1 → ReLU → W2 → ff_out"]
        f_h2["h2 = h + ff_out 🔗②"]
        f_head["Wlm → logits → loss"]
        f_x --- f_attn --- f_h --- f_ffn --- f_h2 --- f_head
    end

    subgraph BW["Backward (反向)"]
        direction TB
        b_loss["<b>dlogits</b><br/>起点: (prob-one_hot)/N"]
        b_head["Wlm ← Wlm_grad<br/><b>dh2</b> = dlogits @ Wlmᵀ"]
        b_h2["<b>分叉 🔀</b><br/>dh = dh2 (直通)<br/>dff_out = dh2 (进入FFN)"]
        b_ffn["dff_out → <b>W2 ← W2_grad</b><br/>dff → ReLU: dff×(ff_pre>0)<br/>→ dff_pre → <b>W1 ← W1_grad</b>"]
        b_h["<b>分叉 🔀 + 汇聚</b><br/>dx = dh (直通)<br/>dproj = dh (进入attention)<br/>然后 dx += dq·Wqᵀ+dk·Wkᵀ+dv·Wvᵀ"]
        b_attn["dproj → <b>Wo ← Wo_grad</b><br/>datt_out → softmax → dscores<br/>→ dq,dk,dv → <b>Wq,Wk,Wv ← grad</b>"]
        b_x["最终 dx 到达 embedding<br/><b>add.at(tok_emb, idx, dx)</b><br/>用累加处理重复token"]
        b_loss --> b_head --> b_h2 --> b_ffn & b_h --> b_attn --> b_x
    end

    FW --> BW

    style f_h fill:#00b894,color:#fff
    style f_h2 fill:#00b894,color:#fff
    style b_h2 fill:#fdcb6e,color:#2d3436
    style b_h fill:#fdcb6e,color:#2d3436
    style b_loss fill:#d63031,color:#fff
```

### 残差梯度的三条核心规则

```
规则① 复制 (分叉):
  前向:  h  = x + proj        反向:  dx    = dh        dproj   = dh
  前向:  h2 = h + ff_out      反向:  dh    = dh2       dff_out = dh2
  含义: 残差处梯度"一分为二"，一份直通，一份进入子层

规则② 累加 (汇聚):
  dx 先来自 dh (残差直通)
  又来自 dq·Wqᵀ + dk·Wkᵀ + dv·Wvᵀ (attention反馈)
  → dx 是多个路径梯度的"总和"

规则③ 不覆盖:
  残差连接的两条路径走不同的子层
  它们的梯度天然正交，不会互相覆盖
  这就是 Transformer 能堆几十层不梯度消失的秘密
```

> 💡 **你在代码中反复看到的 `dx`**，正是在残差处不断"分叉→累加"的产物。理解了这三条规则，就理解了整个反向传播。

---

## 三、维度流转全景

```mermaid
flowchart TB
    subgraph DIMS["数据流维度变化 (embed_dim=c=128, hidden_dim=h=512, vocab_size=V=65)"]
        d1["idx<br/>(batch, steps)<br/>例: (2, 256) INT<br/><br/>📌 整数索引, 取值范围 0~V-1"]
        d2["x = tok_emb + pos_emb<br/>(batch, steps, c)<br/>例: (2, 256, 128) FLOAT<br/><br/>📌 加法后维度不变<br/>📌 c=128 是整个管道的宽度"]
        d3["Q, K, V<br/>(batch, steps, c)<br/>例: (2, 256, 128)<br/><br/>📌 x @ (c,c) = (c,c) → 维度保持"]
        d4["scores = Q·Kᵀ/√c<br/>(batch, steps, steps)<br/>例: (2, 256, 256)<br/><br/>📌 唯一一个最后两维都是steps的张量<br/>📌 每个token产生一个steps×steps的注意力图"]
        d5["att_out = att @ V<br/>(batch, steps, c)<br/>例: (2, 256, 128)<br/><br/>📌 加权平均后回到c维<br/>📌 att(steps,steps) @ V(steps,c) = (steps,c)"]
        d6["h = x + proj<br/>(batch, steps, c)<br/>例: (2, 256, 128) 🔗残差①<br/><br/>📌 x是c维, proj是c维 → h也是c维"]
        d7["ff_pre, ff<br/>(batch, steps, h)<br/>例: (2, 256, 512) ↑扩张<br/><br/>📌 唯一维度变化的地方: c→h<br/>📌 扩张比=4, 标准Transformer设计"]
        d8["ff_out, h2<br/>(batch, steps, c)<br/>例: (2, 256, 128) ↓压缩 🔗残差②<br/><br/>📌 必须回到c维才能做残差加法"]
        d9["logits<br/>(batch, steps, V)<br/>例: (2, 256, 65) →词表分布<br/><br/>📌 每个位置预测V个token的概率<br/>📌 取argmax = 模型的首选下一个token"]
        d1 --> d2 --> d3 --> d4 --> d5 --> d6 --> d7 --> d8 --> d9
    end
    style d1 fill:#2d3436,color:#dfe6e9
    style d4 fill:#6c5ce7,color:#fff
    style d7 fill:#e17055,color:#fff
    style d9 fill:#d63031,color:#fff
```

> 📌 **全流程只有两个维度变化点：**
> - `d4` — `scores` 的最后两维变成 `(steps, steps)`（注意力矩阵）
> - `d7` — FFN 中间层 `c → h → c`（扩张再压缩）
>
> 其余所有变量都是 `(batch, steps, c)`，这是残差连接的硬性约束。

---

## 四、参数总览

| # | 层 | 参数名 | 形状 | 参数量 | 占比 | 作用 |
|:--:|:---|:------|:-----|------:|-----:|:-----|
| ① | Emb | `tok_emb` | `(65, 128)` | 8,320 | 3.4% | 每个字符的语义向量，行=token id |
| ① | Emb | `pos_emb` | `(256, 128)` | 32,768 | 13.3% | 每个位置的编码，行=位置索引 |
| ② | Attn | `Wq` | `(128, 128)` | 16,384 | 6.6% | Query 投影：「我要找什么」 |
| ② | Attn | `Wk` | `(128, 128)` | 16,384 | 6.6% | Key 投影：「我是什么标签」 |
| ② | Attn | `Wv` | `(128, 128)` | 16,384 | 6.6% | Value 投影：「我的实际内容」 |
| ④ | Proj | `Wo` | `(128, 128)` | 16,384 | 6.6% | Attention 输出投影 |
| ④ | Proj | `bo` | `(128,)` | 128 | 0.05% | bias |
| ⑤ | FFN | `W1` | `(128, 512)` | 65,536 | 26.5% | 🔥 升维 128→512 (参数最大头) |
| ⑤ | FFN | `b1` | `(512,)` | 512 | 0.2% | bias |
| ⑤ | FFN | `W2` | `(512, 128)` | 65,536 | 26.5% | 🔥 降维 512→128 (参数最大头) |
| ⑤ | FFN | `b2` | `(128,)` | 128 | 0.05% | bias |
| ⑥ | Head | `Wlm` | `(128, 65)` | 8,320 | 3.4% | 映射回词表分布 |
| ⑥ | Head | `blm` | `(65,)` | 65 | 0.03% | bias |
| **∑** | | | | **247,249** | 100% | **≈ 0.25M 参数** |

> 📌 **参数集中在哪里？** FFN 的 `W1 + W2` 占了 53%（一半以上），因为 `(128,512)` 矩阵最大。真正的 GPT 也是这个规律：FFN 层是参数大户。

---

## 五、Causal Mask 工作原理

```
输入序列:  "我" "爱" "吃" "苹果"
位置索引:   0    1    2    3
```

```mermaid
flowchart LR
    subgraph MASK["下三角 Mask 矩阵 (steps=4)"]
        m["<pre>
 pos0:  ✓   ✗   ✗   ✗
 pos1:  ✓   ✓   ✗   ✗
 pos2:  ✓   ✓   ✓   ✗
 pos3:  ✓   ✓   ✓   ✓
</pre>"]
    end
    m --> rule["✓ = score 保留原值<br/>✗ = score 设为 -1e9<br/>　　 → exp(-1e9) ≈ 0<br/>　　 → attention权重 = 0<br/><br/>📌 这叫Causal(因果)Mask<br/>因为预测第N个token时<br/>只能"看到"前面N-1个token<br/>不能偷看答案!"]
```

| 位置 | 能 attend 的范围 | 原因 |
|:----:|:---------------|:-----|
| 0 ("我") | 只能看位置 0 | 前面没有词了 |
| 1 ("爱") | 位置 0, 1 | 看"我"来决定"爱"什么 |
| 2 ("吃") | 位置 0, 1, 2 | 看"我爱"来决定"吃"什么 |
| 3 ("苹果") | 位置 0, 1, 2, 3 | 看"我爱吃"来决定吃什么 |

---

## 六、自监督训练：X 和 Y 来自同一文本

```python
# sample_batch() — mini_transformer_lm.py L407-414
ids = [A, B, C, D, E, F, G, H, ...]    # 整段文本编码

i = 随机起始位置
x = ids[i : i + block_size]             # 前N个token作为输入
y = ids[i+1 : i + block_size + 1]       # x右移一位作为标签

# 例: block_size=3
#   x = [B, C, D]    →  模型要预测
#   y = [C, D, E]    →  正确答案就是x的下一个token
```

> 📌 **这就是"自监督"**：不需要人工标注，文本本身既是教材（x）也是答案（y）。GPT 系列能吞下全网文本训练，就是因为标签是免费的。

---

## 七、正向 / 反向完整公式速查

> `@` = 矩阵乘法 (`np.matmul`)，`ᵀ` = 转置

| 步骤 | 正向 (Forward) | 反向 (Backward) | 关键注解 |
|:----:|:--------------|:----------------|:--------|
| ① Emb | `x = tok[idx] + pos[:steps]` | `add.at(tok_grad, idx, dx)` | `add.at` 处理重复token累加 |
| ② QKV | `q=x@Wq, k=x@Wk, v=x@Wv` | `Wq_grad = xᵀ@dq` 等 | 同一个x, 三个不同投影 |
| ③ Attn | `s=QKᵀ/√c → mask → softmax → a@V` | `ds = a×(da-Σ(da×a))` | softmax反向有闭式解 |
| ④ 残差① | `h = x + proj` | `dx=dh, dproj=dh` | 🔀 梯度复制成两份 |
| ⑤ FFN | `h→W1→ReLU→W2→ff_out` | `dff_pre = dff × (ff_pre>0)` | ReLU: 关掉的神经元梯度=0 |
| ⑤ 残差② | `h2 = h + ff_out` | `dh=dh2, dff_out=dh2` | 🔀 梯度复制成两份 |
| ⑥ Head | `logits = h2@Wlm + blm` | `Wlm_grad = h2ᵀ@dlogits` | ⬆ 反向由此开始回传 |
| ⑦ Loss | `loss = -mean(log(p_target))` | `dlogits = (prob-one_hot)/N` | 🟢 **反向传播的起点** |
| 汇聚 | — | `dx += dq·Wqᵀ+dk·Wkᵀ+dv·Wvᵀ` | 🔀 多路径梯度累加到 dx |

---

## 八、关键设计决策一览

| 设计选择 | 替代方案 | 为什么选这个 |
|:---------|:--------|:------------|
| `tok_emb + pos_emb` (加法) | 拼接 `[tok; pos]` | 加法维度不变, 后续参数不膨胀 |
| 同一个 `x` 做 QKV 投影 | 不同输入做 QKV | 简化架构, Wq≠Wk≠Wv 保证不对称 |
| Causal Mask (下三角) | 双向 Attention | 语言模型是"预测下一个词", 必须因果 |
| 残差连接 `h = x + sublayer(x)` | 直接 `h = sublayer(x)` | 梯度直达底层, 防止深层网络退化 |
| FFN 扩张比 4 (`h/c=4`) | 1:1 (无扩张) | 更多神经元 = 更大容量, 4 是经验最优 |
| `dlogits = (prob - one_hot)/N` | 手动推导链式法则 | softmax+cross_entropy 联合求导的经典简化 |
