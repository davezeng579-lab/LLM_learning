# forward vs generate

> 两个最核心的函数。理解它们的区别，就理解了模型"怎么训练"和"怎么生成"。

## 直觉

```
forward  = "给你一道题，你把解题过程写出来"        → 用于训练
generate = "给你一个开头，你接着往下写"             → 用于推理
```

## `forward` — 一次处理整段文本

```python
# mini_transformer_torch.py L211-222
def forward(self, idx):
    x = self.tok_emb(idx) + self.pos_emb(pos)   # token + 位置编码
    for block in self.blocks:                     # 过 N 层 Transformer
        x = block(x, causal_mask)
    return self.lm_head(self.ln_final(x))         # 投影到词表
```

```
输入: (batch=32, steps=64)   ← 32 句话，每句 64 个字符
  │
  ├─ Embedding:          (32, 64, 128)
  ├─ Block × 3:          (32, 64, 128)   ← 维度不变（残差连接）
  └─ LM Head:            (32, 64, 1185)  ← 每个位置对 1185 个字符的预测分数

loss = CrossEntropy(预测[位置i], 实际[位置i+1])
     = "每个位置都猜对下一个字了吗？"
```

**关键**：训练时每个位置都有"正确答案"（来自训练数据右移一位），所以可以一次性算完所有位置的 loss。

## `generate` — 一个一个 token 生成

```python
# mini_transformer_torch.py L224-245
@torch.no_grad()           # 关掉梯度，省内存
def generate(self, prompt_ids, max_new_tokens, temperature, top_k):
    ids = prompt_ids.clone()
    for _ in range(max_new_tokens):           # 一个字一个字生成
        context = ids[-block_size:]           # 只取最后 64 个 token
        logits = self(context)[0, -1, :]      # ← 调用了 forward！只取最后一个位置
        next_id = sample(logits, temperature, top_k)  # 采样
        ids = torch.cat([ids, next_id])       # 新 token 拼回去
    return ids
```

```
prompt: "用户画像：U1001"
  │
  ├─ forward("用户画像：U1001")               → 预测下一个字是 "基"
  ├─ forward("用户画像：U1001 基")            → 预测下一个字是 "础"
  ├─ forward("用户画像：U1001 基础")          → 预测下一个字是 "属"
  └─ ...重复 50 次...
      → "用户画像：U1001 基础属性：城市=上海..."
```

**关键**：推理时没有"正确答案"，只能把刚生成的 token 拼回去继续预测。所以必须循环。

## 调用位置

```
训练:  train_command() → model(x) → 自动调用 forward()
生成:  train_command() → model.generate(...) → 循环调用 forward()
       generate_command() → model.generate(...)
```

## 为什么 generate 里也要调 forward？

`generate` 不是一个独立的推理算法——它只是对 `forward` 的包装：

- `forward` 只负责"给我序列，我预测每个位置的下一个 token"
- `generate` 负责"我不知道未来，所以我循环地问 forward 下一步是什么"

这就像象棋 AI：
- `forward` = "给定当前棋盘，评估每种走法的好坏"
- `generate` = "从开局开始，每步调用 forward 决定怎么走，直到分出胜负"

## 对应真实 GPT

GPT-4 的推理和你这个 0.9M 参数的模型完全一样——每次只生成一个 token，拼回去，再预测下一个。区别只是：

| | 你的模型 | GPT-4 |
|:--|:--|:--|
| 每次生成长度 | 循环 50-80 次 | 循环几千次 |
| 每次推理耗时 | ~0.01s | ~0.1s |
| 窗口大小 | 64 字符 | 128K tokens |
| 生成质量 | 模仿训练语料 | 逻辑连贯的对话 |

但 generate 循环的逻辑完全一样。
