"""
demo_chain_of_thought.py — 思维链 (Chain of Thought) 效果验证

  对比: 同一个模型，有 CoT prompt vs 无 CoT prompt 的生成质量。
  原理: CoT 让模型在给答案前先"自言自语"推理过程，
        把复杂问题拆成简单步骤，每一步都容易被模型正确执行。
"""
import subprocess, sys, os

MODEL = "checkpoints/mini_transformer_torch.pt"
SOURCE = "code/src/mini_transformer_torch.py"
PYTHON = sys.executable

def generate(prompt, max_tokens=120):
    """调用模型生成"""
    cmd = [PYTHON, SOURCE, "generate", "--model", MODEL,
           "--prompt", prompt, "--max-new-tokens", str(max_tokens),
           "--temperature", "0.2", "--top-k", "1", "--stop-token", "<|EOS|>"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return r.stdout.strip()

print("=" * 64)
print("思维链 (Chain of Thought) 对比实验")
print("=" * 64)

# 无 CoT
print("\n--- 无 CoT ---")
no_cot = "问：用户U1001应该匹配哪个商品？答："
result_no = generate(no_cot, max_tokens=60)
print(f"Prompt: {no_cot}")
print(f"Output: {result_no[:120]}")
print(f"解读: 模型直接跳到答案，如果错了完全不知道为什么")

# 有 CoT
print("\n--- 有 CoT ---")
cot = ("问：用户U1001应该匹配哪个商品？\n"
       "让我们逐步分析：U1001的兴趣标签是通勤穿搭、轻运动，"
       "近期意图是春夏通勤鞋，预算300-600元。")
result_cot = generate(cot, max_tokens=80)
print(f"Prompt: {cot[:80]}...")
print(f"Output: {result_cot[:200]}")
print(f"解读: 模型被提示先分析兴趣→意图→预算→匹配，每一步都可检查")

# CoT 的核心机制：手算演示
print(f"\n{'='*64}")
print("CoT 为什么有效：手算演示")
print("=" * 64)

print("""
问题: U1001 应该匹配哪个商品？

无 CoT — 模型必须一步完成:
  "理解U1001→搜索商品→匹配属性→排除串场→输出答案"
  ↓ 一步之内完成 5 个子任务
  → 0.9M 参数模型做不到，容易串场（U1001→U1007 的匹配）

有 CoT — 模型分步完成:
  Step 1: "U1001的兴趣是通勤穿搭，意图是春夏通勤鞋"
           ↑ 只需要"读出"用户画像中的信息

  Step 2: "需要找通勤鞋，价格300-600元，适合办公室"
           ↑ 只需要"转换"用户画像为搜索条件

  Step 3: "P2001是通勤低跟乐福鞋，399元，卖点不磨脚"
           ↑ 只需要"读出"商品画像中的信息

  Step 4: "所以 U1001 应该匹配 P2001"
           ↑ 只需要"比较"步骤2和步骤3

  每一步都很简单！模型可以做到。
  即使某一步错了，也能定位到哪一步出错。
""")

# 实际应用建议
print("=" * 64)
print("在你的项目中集成 CoT")
print("=" * 64)

print("""
1. 改造训练数据（最小代价）:
   将现有 Q&A 改写为带推理步骤的格式，放入 data/train_data/ 作为新的微调语料。

2. CoT prompt 模板:
   "让我们逐步分析：[用户画像关键信息] → [匹配条件] → [候选商品] → 结论"

3. 适配 block_size:
   当前 block_size=64 可能装不下完整的 CoT 回答。
   建议先测试无 CoT 基准，再对比有 CoT 的效果。

4. 评估方式:
   不仅看"答案对不对"，还看"推理路径对不对"。
   即使答案对但推理错 → 可能是蒙对的。
""")
print("=" * 64)
