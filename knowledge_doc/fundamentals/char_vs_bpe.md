# 字符级 vs BPE Tokenizer

> Tokenizer 是模型的第一道工序。怎么切文本，决定了模型"看到的"语言长什么样。

## 一句话

```
CharTokenizer: "春夏通勤鞋" → ['春','夏','通','勤','鞋']   每个字一个 token
BPE:           "春夏通勤鞋" → ['春夏','通勤','鞋']         常用词组一个 token
GPT-4:         "春夏通勤鞋" → ['春夏','通','勤鞋']         在大语料上学到的子词
```

## CharTokenizer（项目默认）

```python
# mini_transformer_torch.py L137-166
class CharTokenizer:
    def from_text(cls, text):
        return cls(chars=sorted(set(text)))    # 语料里出现过的所有字

    def encode(self, text):
        return [stoi[ch] for ch in text]       # 一字一 id

    def decode(self, ids):
        return "".join(chars[i] for i in ids)   # 完全可逆
```

**优势**：
- 5 行代码实现，逻辑简单
- 完全可逆：encode → decode 一定得到原文
- OOV 免疫：没见过的新字不会出现（中文字集是闭合的）
- 当前项目已验证稳定，生成无乱码

**劣势**：
- 序列太长！`block_size=64` 只能看 1-2 个中文句子
- "春夏通勤鞋"和"通勤穿搭"没有共享 token，模型需要自己学会"通勤"是一个概念

## BPE (Byte Pair Encoding)

```python
# 算法核心
# 1. 从字符开始
# 2. 反复找最高频的相邻 token 对 → 合并
# 3. 直到词表达到目标大小

"low lower lowest" 
→ ['l','o','w'] 出现 6 次 → 合并 'lo'
→ ['lo','w'] 出现 6 次 → 合并 'low'  
→ 最终: 'low', 'er', 'est' 各自是独立 token
```

**优势**：
- 压缩率 50-60%：同样的 `block_size=64` 能看 2-3 倍内容
- 语义密度高：`用户`、`商品`、`通勤` 是独立 token
- GPT-2/3/4 使用 BPE（词表 50K-100K）

**劣势**：
- 需要充足训练样本（>100K 字符）才能学到好的合并规则
- 纯 Python 实现太慢（O(n_merges × corpus_size)）
- 当前项目小语料上生成乱码，基础 eval 仅 1/8

## 项目实践

```
BPE (v13):     vocab=1940, loss=0.043, eval=1/8  ← loss 低但生成乱码
Char (v14):    vocab=1185, loss=0.072, eval=6/8  ← 稳定可靠
```

**BPE loss 低是因为**：每个 token 承载更多字符，per-token loss 自然更低。但这不代表生成质量好——BPE 在小样本上学错了合并规则，编解码时产生乱码。

## 什么时候该换 BPE？

```
现在（CharTokenizer 够用）:
  - 语料量 < 100K chars
  - 模型 < 1M 参数
  - 还在验证架构和训练策略

将来（考虑 BPE）:
  - 语料量 > 500K chars
  - 模型 > 5M 参数
  - block_size 不够用了（Q&A 太长装不下）
  - 改用 tiktoken (OpenAI) 或 sentencepiece (Google) 等成熟实现
```

## 对应 GPT

| | 你的模型 | GPT-2 | GPT-4 |
|:--|:--|:--|:--|
| Tokenizer | CharTokenizer (1185) | BPE (50K) | cl100k_base (100K) |
| 训练语料 | 255K chars | 40GB WebText | 13TB |
| "推荐理由" | ['推','荐','理','由'] 4 tokens | ['推荐','理由'] 2 tokens | ['推荐','理由'] 2 tokens |
| "transformer" | 11 tokens | ['transform','er'] 2 tokens | ['trans','former'] 2 tokens |
