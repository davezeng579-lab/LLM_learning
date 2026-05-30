"""
ReLU vs GELU vs Swish — 为什么真实 GPT 不用 ReLU？

对照 LEARNING_PLAN.md 话题 3.6
代码位置：mini_transformer_lm.py L199-201 (ReLU)
"""

import numpy as np

# ============================================================
# 1. 定义三种激活函数
# ============================================================

def relu(x):
    """ReLU: max(0, x) — 当前 mini_transformer_lm.py 在用的"""
    return np.maximum(x, 0.0)

def gelu(x):
    """GELU: Gaussian Error Linear Unit — GPT-2/3 用的"""
    # tanh 近似（比 erf 快，误差 < 0.1%）
    return 0.5 * x * (1.0 + np.tanh(
        np.sqrt(2.0 / np.pi) * (x + 0.044715 * x**3)))

def swish(x):
    """Swish / SiLU: x * sigmoid(x) — Llama 等新架构用的"""
    return x / (1.0 + np.exp(-x))

# ============================================================
# 2. 对比：前向传播
# ============================================================
x = np.linspace(-3, 3, 13)  # 13 个样本

print("=" * 60)
print("激活函数对比：前向传播 (Forward)")
print("=" * 60)
print(f"{'x':>7}  {'ReLU':>7}  {'GELU':>7}  {'Swish':>7}")
print("-" * 35)
for xv in x:
    print(f"{xv:+6.2f}  {relu(xv):+7.4f}  {gelu(xv):+7.4f}  {swish(xv):+7.4f}")

print("\n关键观察（看负值区域）:")
print(f"  x=-1.0 → ReLU=0.000  (完全归零! 信号断了)")
print(f"  x=-1.0 → GELU={gelu(-1.0):.4f} (保留微弱信号)")
print(f"  x=-1.0 → Swish={swish(-1.0):.4f} (保留微弱信号)")
print(f"  x=-0.1 → ReLU=0.000  (稍微负就被杀掉)")
print(f"  x=-0.1 → GELU={gelu(-0.1):.5f} (允许通过)")
print(f"  x=-0.1 → Swish={swish(-0.1):.5f} (允许通过)")

# ============================================================
# 3. 对比：梯度（反向传播）
# ============================================================
def relu_grad(x):
    return (x > 0.0).astype(float)

def gelu_grad(x):
    """GELU 梯度的近似（也是光滑的）"""
    c = np.sqrt(2.0 / np.pi)
    tanh_arg = c * (x + 0.044715 * x**3)
    sech2 = 1.0 / np.cosh(tanh_arg)**2
    return 0.5 * (1.0 + np.tanh(tanh_arg)) + \
           0.5 * x * sech2 * c * (1.0 + 3.0 * 0.044715 * x**2)

def swish_grad(x):
    sig = 1.0 / (1.0 + np.exp(-x))
    return sig + x * sig * (1.0 - sig)

print(f"\n{'=' * 60}")
print("激活函数对比：梯度 (Backward)")
print("=" * 60)
print(f"{'x':>7}  {'ReLU_g':>7}  {'GELU_g':>7}  {'Swish_g':>7}")
print("-" * 35)
for xv in x:
    print(f"{xv:+6.2f}  {relu_grad(xv):+7.4f}  {gelu_grad(xv):+7.4f}  {swish_grad(xv):+7.4f}")

# ============================================================
# 4. 量化对比：ReLU 的"死神经元"问题
# ============================================================
print(f"\n{'=' * 60}")
print("ReLU 的「死神经元」问题")
print("=" * 60)

# 模拟：某个神经元的前向激活值随着训练变得总是负的
np.random.seed(42)
dead_neuron_preact = np.random.normal(-0.5, 0.2, size=1000)  # 均值 -0.5，大多负值

relu_out = relu(dead_neuron_preact)
gelu_out = gelu(dead_neuron_preact)
relu_zeros = (relu_out == 0).mean() * 100
print(f"  模拟: 1000 次前向，该神经元的前向激活均值=-0.5")
print(f"    ReLU 输出为 0 的比例: {relu_zeros:.0f}%  ← 这个神经元「死了」! 梯度永远为 0")
print(f"    GELU 输出为 0 的比例: {(gelu_out == 0).mean()*100:.0f}%  ← 始终有微弱信号, 有机会恢复")

# ============================================================
# 5. 为什么这个项目用 ReLU？
# ============================================================
print(f"\n{'=' * 60}")
print("为什么 mini_transformer_lm.py 用 ReLU？")
print("=" * 60)
print("""
  ✅ ReLU = max(0, x) 是最简单的激活函数
  ✅ 求导只用一行: dff_pre = dff * (ff_pre > 0)
  ✅ 教学用途：先搞懂最基础的，再升级到更复杂的
  ✅ 对于这个小模型和少量数据，用 GELU 提升不明显

  真正 GPT 用 GELU 的原因:
    1. 光滑可导 → 梯度流更稳定，训练深层网络不崩溃
    2. 负值区域有非零输出 → 没有「死神经元」
    3. 经验上收敛更快、最终 loss 更低
    4. 代价：计算比 ReLU 慢约 3-5 倍（但 GPU 不在乎这点差距）
""")

# ============================================================
# 6. 如果你想在这个项目试 GELU
# ============================================================
print(f"{'=' * 60}")
print("如果你想在这个项目试试 GELU")
print("=" * 60)
print("""
  只需改两行:

  # forward:  L200 →  ff = gelu(ff_pre)
  # backward: L265 →  dff_pre = dff * gelu_grad(ff_pre)

  def gelu(x):
      return 0.5 * x * (1.0 + np.tanh(
          0.7978845608 * (x + 0.044715 * x**3)))
""")
