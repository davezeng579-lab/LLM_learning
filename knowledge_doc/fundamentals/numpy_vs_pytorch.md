# NumPy vs PyTorch 实现对比

> 同一张 Transformer 设计图，两个施工队。NumPy 手写每一块砖，PyTorch 调用预制件。

## 规模

| | `mini_transformer_v2.py` | `mini_transformer_torch.py` |
|:--|:--|:--|
| 行数 | 864 | 629 |
| 依赖 | `numpy` only | `torch` |
| 速度 | ~0.6s/step | ~0.12s/step (5×) |
| 设备 | CPU only | CPU / MPS |

## 核心差异：反向传播

```
NumPy:                            PyTorch:
──────                            ────────
# 手写 200+ 行                    # 1 行
def loss_and_grads(self, ...):    loss = F.cross_entropy(...)
    logits, cache = forward()     loss.backward()
    loss, dlogits = CE(...)       ← 全自动！
    # LM Head 梯度
    grads["Wlm"] = h2.T @ dlogits
    grads["blm"] = sum(dlogits)
    # LN final 梯度
    dx, dgamma, dbeta = ln_backward(...)
    # 逐层反向传播
    for i in reversed(range(L)):
        # Attention 梯度 (~40行)
        ...
        # FFN 梯度 (~20行)
        ...
    return loss, grads
```

**NumPy 版需要 `numerical_gradient_check` 来验证梯度**（54 个参数逐一校验），因为手写容易出错。PyTorch 版不需要——autograd 不会算错。

## forward 对比

```
NumPy 手写每一层                     PyTorch 内置模块
─────────────────                    ────────────────
# Attention (手写 ~60行)             self.attn = nn.MultiheadAttention(...)
q = h_ln1 @ Wq                       → x = x + self.attn(ln(x), ...)
k = h_ln1 @ Wk
v = h_ln1 @ Wv                       # FFN (内置)
qkv = split into heads               self.ffn = Sequential(
scores = q @ k.T / sqrt(d)               Linear→GELU→Linear
mask = tril(ones)                    )
att = softmax(scores + mask)         → x = x + self.ffn(ln(x))
att_out = att @ v
concat heads, proj = att_out @ Wo

# LN (手写)
mean = x.mean()                      self.ln = nn.LayerNorm(...)
var = x.var()                        → x = self.ln(x)
y = gamma * (x-mean)/sqrt(var) + beta

# GELU (手写)
0.5 * x * (1 + tanh(...))           nn.GELU()
```

## 相同点

两个版本的结构**完全一致**：

```
Embedding → [LN → MultiHeadAttn → +x → LN → GELU FFN → +x] × 3 → Final LN → LM Head
```

不是因为巧合——是因为它们建模的是同一个 Transformer 架构。区别仅在于"谁来算"：
- NumPy：你自己写的 Python 循环 + `np.dot`
- PyTorch：C++ 优化的矩阵乘法 + CUDA kernel

## 为什么两个都要有？

| NumPy 版的价值 | PyTorch 版的价值 |
|:--|:--|
| 理解反向传播的每一步 | 快速实验迭代 |
| 理解 softmax 梯度为何简洁 | 接近工业界工作流 |
| 理解残差梯度如何分叉/汇聚 | 可以 focus 在数据/超参 |
| 写一个新层 = 理解一个新概念 | 换一个架构 = 改一行代码 |

> **NumPy 版是教科书，PyTorch 版是工具。先用教科书看懂原理，再用工具高效干活。**
