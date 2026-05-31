# Test Data — 真实电商测试集

> 独立于训练数据 (`train_data/`)，用于评估模型在未见过的真实数据上的泛化能力。

## 数据来源

| 文件 | 来源 | 规模 | 数据类型 |
|:--|:--|:--|:--|
| `olist_test_qa.txt` | Olist Brazilian E-Commerce | 30 用例 × 8 Q&A | **真实**巴西电商 (99k订单/99k顾客/33k商品) |
| `clickstream_test_qa.txt` | E-Commerce Transactions + Clickstream | 30 用例 × 8 Q&A | 合成电商 (20k顾客/760k事件/1.2k商品) |
| `all_test_qa.txt` | 合并 | 60 用例 × 8 Q&A = **480 个问答** | 混合 |
| `test_curated_18.txt` | 项目 curated 核心测试 | 18 个问答 | 本地用户/商品/生命周期/真实会话核心检查 |
| `real_session_r500x_curated_qa.txt` | UCI Online Shoppers 派生专项测试 | 18 个问答 | R500x 成交状态、运营动作、判断依据和规则问法 |
| `public_ecommerce_api_curated_qa.txt` | DummyJSON / Fake Store API / Platzi Fake Store 保留样本 | 39 个问答块 | 公开商品、价格评分、购物车运营动作 |
| `all_test_extended_qa.txt` | 扩展合集 | Olist + Clickstream + curated + R500x专项 + 公开API保留样本 | 训练后综合评估 |

## 测试格式

与训练集 Q&A 格式一致，`<|EOS|>` 分隔：

```
问：用户T1001-SAO来自哪个城市？
答：Sao Paulo, SP（巴西）。
```

## 与训练集的区别

| 维度 | 训练集 | 测试集 (Olist) | 测试集 (Clickstream) |
|:--|:--|:--|:--|
| 真实性 | 合成中文电商 + 匿名会话 | **真实**商业数据 | 合成英文电商 |
| 语言 | 中文 | 葡萄牙语(评论) + 英文(类目) | 英文 |
| 地域 | 中国城市 | 巴西各州/城市 | 全球(CA/SG/FR/PL/US...) |
| 支付 | 微信/支付宝/银行卡 | boleto/voucher/credit_card | card/PayPal |
| 商品 | 鞋/键盘/猫砂/跑鞋... | housewares/perfumery/sports... | Beauty/Books/Electronics/Fashion... |
| 时间 | 造数据时间 | 2016-2018 真实时间戳 | 2020-2025 |

## 当前专项修正

- 修正 `test_curated_18.txt` 中 R5001 的标签：R5001 在 UCI 源会话中 `是否成交=是`，不应标为跳出风险。
- 新增 `real_session_r500x_curated_qa.txt`，覆盖成交、跳出风险、浏览探索、比较意图强但未成交四类真实会话模式。
- 重新生成 `all_test_extended_qa.txt`，纳入 R500x 专项测试。
- 新增 `public_ecommerce_api_curated_qa.txt`，使用未进入训练语料的公开 API 商品/购物车样本，测试公开商品类目、价格评分和购物车运营动作。

## 使用方式

```bash
# 用 PyTorch checkpoint 估算测试集语言模型 loss
python3 code/src/mini_transformer_torch.py eval \
  --model checkpoints/mini_transformer_torch.pt \
  --test-data data/test_data/all_test_qa.txt

# 手动逐条生成
python3 code/src/mini_transformer_torch.py generate \
  --model checkpoints/mini_transformer_torch.pt \
  --prompt "问：用户T1001-SAO来自哪个城市？答：" \
  --max-new-tokens 30 --temperature 0.2 --top-k 1
```

## 生成脚本

```bash
python3 code/lib/generate_test_data.py
```

---

*最后更新: 2026-05-31*
