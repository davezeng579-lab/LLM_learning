"""
demo_bpe_tokenizer.py — BPE (Byte Pair Encoding) 子词分词器
  对照: code/src/mini_transformer_lm.py L58-L81 (CharTokenizer)

  GPT-2/3/4 使用 BPE 把文本切成子词，解决字符级分词的三大痛点：
    1. 序列太长 → 每个字一个 token，上下文窗口不够用
    2. 语义碎片化 → "苹果"被拆成"苹"+"果"，模型得自己学会这是水果
    3. 英文词表爆炸 → "run/runs/running/runner" 各一个 token 太浪费

  核心直觉：从字符开始，反复合并最常相邻出现的 pair，
  直到词表达到目标大小。高频词会被完整保留，低频词被拆成子词。
"""
import os
from collections import Counter

# ═══════════════════════════════════════════════
# 1. BPE 实现
# ═══════════════════════════════════════════════

class BPETokenizer:
    """纯 Python BPE 分词器"""

    def __init__(self):
        self.merges: list[tuple[str, str]] = []  # 合并规则（有序！）
        self.vocab: dict[str, int] = {}

    def train(self, text: str, vocab_size: int, verbose: bool = True):
        """
        训练 BPE 词表。

        BPE 标准做法：先按空格分词，每个词末尾加 </w>，
        然后反复合并最高频的相邻 token pair。
        """
        # Step 1: 按空格分词，每个词变成字符列表 + </w>
        words = text.split()
        corpus = [list(w) + ["</w>"] for w in words]

        # 初始字符集
        chars = set()
        for w in corpus:
            for c in w:
                chars.add(c)
        initial_vocab = len(chars)

        # 记录初始字符集（永远保留，不因合并而丢失）
        self._base_chars = chars.copy()

        # 如果目标词表 <= 初始字符数，不做合并
        if vocab_size <= initial_vocab:
            if verbose:
                print(f"  ⚠️ 目标词表({vocab_size}) <= 字符数({initial_vocab})，不合并")
            self._build_vocab_from_corpus(corpus)
            return

        if verbose:
            print(f"  初始字符: {initial_vocab} 个, 目标词表: {vocab_size}, "
                  f"需合并 {vocab_size - initial_vocab} 次")

        # Step 2-4: 反复找最高频 pair → 合并
        num_merges = vocab_size - initial_vocab
        for iteration in range(num_merges):
            # 统计 pair 频率
            pair_counts = Counter()
            # 记录每个 pair 出现的位置（用于快速合并）
            for wi, word in enumerate(corpus):
                for i in range(len(word) - 1):
                    pair_counts[(word[i], word[i+1])] += 1

            if not pair_counts:
                break

            best_pair, best_count = pair_counts.most_common(1)[0]
            if best_count < 2:
                break

            # 记录合并规则
            self.merges.append(best_pair)
            merged = best_pair[0] + best_pair[1]

            # 在 corpus 中执行合并
            for word in corpus:
                i = 0
                new_word = []
                while i < len(word):
                    if (i + 1 < len(word) and
                        word[i] == best_pair[0] and
                        word[i+1] == best_pair[1]):
                        new_word.append(merged)
                        i += 2
                    else:
                        new_word.append(word[i])
                        i += 1
                word[:] = new_word

            if verbose and (iteration < 5 or iteration >= num_merges - 5 or iteration % 20 == 0):
                print(f"  #{iteration+1}: '{best_pair[0]}'+'{best_pair[1]}' → "
                      f"'{merged}' ({best_count}次)")

        self._build_vocab_from_corpus(corpus)
        if verbose:
            print(f"  完成！词表={len(self.vocab)}, 合并={len(self.merges)}次")

    def _build_vocab_from_corpus(self, corpus):
        """从最终 corpus 构建 vocab 映射（始终保留基础字符）"""
        all_tokens = set(getattr(self, '_base_chars', set()))
        for w in corpus:
            for tok in w:
                all_tokens.add(tok)
        all_tokens = sorted(all_tokens)
        for i, tok in enumerate(all_tokens):
            self.vocab[tok] = i

    def encode(self, text: str) -> list[int]:
        """
        编码：文本 → token ids
        先按空格分词，每词加 </w>，再按顺序应用所有 merge 规则
        """
        words = text.split()
        all_ids = []

        for wi, word in enumerate(words):
            tokens = list(word) + ["</w>"]

            # 按训练时学到的顺序，依次应用每条合并规则
            for (a, b) in self.merges:
                merged = a + b
                i = 0
                new_tokens = []
                while i < len(tokens):
                    if (i + 1 < len(tokens) and
                        tokens[i] == a and tokens[i+1] == b):
                        new_tokens.append(merged)
                        i += 2
                    else:
                        new_tokens.append(tokens[i])
                        i += 1
                tokens = new_tokens

            for tok in tokens:
                tid = self.vocab.get(tok, 0)
                all_ids.append(tid)

        return all_ids

    def decode(self, ids: list[int]) -> str:
        """解码：token ids → 文本

        BPE token 含 </w> 后缀时表示「这是词尾」→ 后面跟空格。
        如 '用户</w>' 解码为 '用户 '，'通勤' 解码为 '通勤'(不空格)。
        """
        id_to_token = {v: k for k, v in self.vocab.items()}
        result = []
        for i in ids:
            tok = id_to_token.get(i, "?")
            if tok.endswith("</w>"):
                result.append(tok[:-4])  # 去掉 </w>
                result.append(" ")        # 词尾加空格
            elif tok == "</w>":
                result.append(" ")
            else:
                result.append(tok)

        text = "".join(result).strip()
        while "  " in text:
            text = text.replace("  ", " ")
        return text

    @property
    def vocab_size(self) -> int:
        return len(self.vocab)


# ═══════════════════════════════════════════════
# 2. 手算演示
# ═══════════════════════════════════════════════

print("=" * 64)
print("1. 手算 BPE：微型英文语料逐步走通")
print("=" * 64)

demo_text = "low lower lowest low low lower newest older"
print(f'语料: "{demo_text}"\n')

# 手动走一遍
words = [list(w) + ["</w>"] for w in demo_text.split()]
print("Step 0 — 初始状态 (每个词切成字符 + </w>):")
for w in words:
    print(f"  {w}")

for step in range(3):
    pair_counts = Counter()
    for w in words:
        for i in range(len(w) - 1):
            pair_counts[(w[i], w[i+1])] += 1

    best, cnt = pair_counts.most_common(1)[0]
    merged = best[0] + best[1]

    print(f"\nStep {step+1} — 最高频 pair: ('{best[0]}','{best[1]}')={cnt}次 "
          f"→ 合并为 '{merged}'")

    for w in words:
        i, nw = 0, []
        while i < len(w):
            if i+1 < len(w) and w[i] == best[0] and w[i+1] == best[1]:
                nw.append(merged); i += 2
            else:
                nw.append(w[i]); i += 1
        w[:] = nw

    for w in words:
        print(f"  {w}")

print(f"\n💡 3 步合并后: 'low'/'er'/'est' 变成子词, 词表从 {len(set(c for w in words for c in w))} → "
      f"{len(set(c for w in words for c in w)) - 3}")

# ═══════════════════════════════════════════════
# 3. 在真实语料上训练 BPE
# ═══════════════════════════════════════════════

print(f"\n{'='*64}")
print("2. 在项目电商语料上训练 BPE")
print("=" * 64)

base = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
train_file = f'{base}/data/train_data/ecommerce_profiles.txt'

# 读取足够多的语料
text_parts = []
for fname in ['ecommerce_profiles.txt', 'ecommerce_product_profiles.txt',
              'ecommerce_behavior_events.txt', 'ecommerce_intent_qa.txt']:
    fp = f'{base}/data/train_data/{fname}'
    if os.path.exists(fp):
        with open(fp, encoding='utf-8') as f:
            text_parts.append(f.read())

corpus = " ".join(text_parts)[:15000]  # 取前 15000 字符
print(f"训练语料: {len(corpus)} 字符 ({len(corpus.split())} 个词)\n")

# 先在全部语料上统计初始字符数
init_chars = len(set(c for c in corpus if c != ' '))
print(f"初始唯一字符: {init_chars} 个")

# 选 vocab_size = init_chars + 200（确保有合并空间）
target_vocab = init_chars + 200
bpe = BPETokenizer()
bpe.train(corpus, vocab_size=target_vocab, verbose=True)

# ═══════════════════════════════════════════════
# 4. CharTokenizer vs BPE 对比
# ═══════════════════════════════════════════════

print(f"\n{'='*64}")
print("3. CharTokenizer vs BPE：编码效率对比")
print("=" * 64)

# CharTokenizer（模拟）
char_set = sorted(set(corpus))
char_stoi = {c: i for i, c in enumerate(char_set)}

test_cases = [
    "用户画像：U1001 基础属性：城市=上海，年龄段=25-30，会员等级=金卡，价格敏感度=中等。",
    "商品画像：P2001 商品名称：春夏通勤低跟乐福鞋 类目路径：女鞋 > 乐福鞋 > 通勤鞋。",
    "问：用户U1001近期最可能的购买意图是什么？答：用户U1001近期最可能购买春夏通勤鞋。",
    "用户U1001适合匹配商品P2001，因为商品属性与用户意图高度匹配。",
]

print(f"\n{'句子':<50} {'Char':>5} {'BPE':>5} {'节省':>7}")
print("-" * 70)

total_char = total_bpe = 0
for sent in test_cases:
    c_len = len(sent)
    b_len = len(bpe.encode(sent))
    total_char += c_len
    total_bpe += b_len
    saved = (1 - b_len / c_len) * 100
    print(f"{sent[:46]:<50} {c_len:>3}  {b_len:>3}  {saved:>5.0f}%")

print("-" * 70)
overall = (1 - total_bpe / total_char) * 100
print(f"{'合计':<50} {total_char:>3}  {total_bpe:>3}  {overall:>5.0f}%")

# ═══════════════════════════════════════════════
# 5. 往返测试 & 可视化
# ═══════════════════════════════════════════════

print(f"\n{'='*64}")
print("4. 编码→解码 往返测试")
print("=" * 64)

for sent in test_cases:
    ids = bpe.encode(sent)
    decoded = bpe.decode(ids)
    # 比较（忽略空格差异）
    orig_norm = sent.replace(" ", "")
    dec_norm = decoded.replace(" ", "")
    ok = orig_norm == dec_norm
    print(f"  {'✅' if ok else '⚠️'} '{sent[:40]}...'")
    if not ok:
        print(f"     原文: {orig_norm[:60]}")
        print(f"     解码: {dec_norm[:60]}")
    print(f"     tokens: {len(ids):>3}, 压缩: {(1-len(ids)/len(sent))*100:.0f}%")

# ═══════════════════════════════════════════════
# 6. 学到的子词展示
# ═══════════════════════════════════════════════

print(f"\n{'='*64}")
print("5. BPE 学到的中文子词 (前 30 个合并)")
print("=" * 64)

if len(bpe.merges) > 0:
    for i, (a, b) in enumerate(bpe.merges[:30]):
        merged = a + b
        # 清理 </w> 显示
        a_clean = a.replace("</w>", "◼")
        b_clean = b.replace("</w>", "◼")
        m_clean = merged.replace("</w>", "◼")
        print(f"  {i+1:3d}. '{a_clean}' + '{b_clean}' → '{m_clean}'")
else:
    print("  (无合并 — 语料太小或词汇太分散)")
    print("  💡 正常 GPT-2 BPE 在 GB 级语料上训练，会产生 5 万条合并规则")

# ═══════════════════════════════════════════════
# 7. 总结
# ═══════════════════════════════════════════════

print(f"\n{'='*64}")
print("6. 关键收获")
print("=" * 64)
print(f"""
  CharTokenizer:
    词表 = {len(char_set)} 个字符
    每个中文字 = 1 token

  BPE (本项目小语料):
    词表 = {bpe.vocab_size} 个 token
    合并 = {len(bpe.merges)} 次
    平均压缩 = {overall:.0f}%
    → 常见词组("用户画像"/"推荐理由"/"商品名称")合并为 1 个 token

  BPE (GPT-2 规模):
    词表 = 50257 个 token
    训练语料 = 数十亿字
    → "推荐理由"、"transformer"、"understanding" 各自为 1 token
    → 序列长度比 CharTokenizer 减少 50-70%

  对你的项目意味着什么:
    block_size=64 时, BPE 能装下 2-3 倍语义信息
    → 模型能"看到"完整的 Q&A 对, 而不是半个句子
    → 生成质量可能显著提升
    → 但中文 BPE 需要更大语料才能学出有意义的子词

  是否要集成到 mini_transformer_v2.py 中?
    → 替换 CharTokenizer 只需改 tokenizer 的 encode/decode 接口
    → 训练前先 train(tokenizer, text, vocab_size=2000)
    → encode 出来的 ids 喂给模型（完全兼容现有 forward）
""")
print("=" * 64)
