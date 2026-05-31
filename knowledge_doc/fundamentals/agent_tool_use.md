# Agent & Tool Use — 模型如何"做事"而不只是"聊天"

> Codex/Claude 不只是打字回复你。它们能读文件、搜网页、执行命令、写代码——像一个有手有脚的程序员，不只一张嘴。

## 普通聊天 vs Agent 模式

```
普通聊天:                          Agent 模式:
User: "1+1等于几？"                User: "帮我查下今天Google的股价"
  │                                  │
模型直接回答: "等于2"                模型: "我需要联网搜索"
                                     → [调用 search_web("Google stock price today")]
                                    系统执行搜索，返回结果
                                    模型: "Google 今天收盘价是..."
                                     │
                                  User: "帮我把这个文件重命名为 backup.txt"
                                    模型: "我需要执行重命名"
                                     → [调用 bash("mv file.txt backup.txt")]
                                    系统执行
                                    模型: "已完成，文件已重命名"
```

**区别**：Agent 模式下，模型的输出不一定是给用户看的文字——可以是给系统执行的**指令**。

## 怎么做到的：三步循环

```
┌──────────────────────────────────────────────────────┐
│                                                      │
│  ① 模型收到用户请求                                    │
│     ↓                                                │
│  ② 模型决定：直接回答？还是调用工具？                    │
│     ↓                                                │
│  ③ 如果要调用工具：                                     │
│     模型输出一个 JSON（函数名+参数）                      │
│     ↓                                                │
│  ④ 系统（不是模型！）执行这个函数                         │
│     ↓                                                │
│  ⑤ 执行结果送回模型                                     │
│     ↓                                                │
│  ⑥ 回到②，模型根据结果决定下一步                         │
│     可能是再调一个工具，或者生成最终回答                    │
│                                                      │
└──────────────────────────────────────────────────────┘
```

**关键**：模型只负责"决策"——我要调哪个工具、传什么参数。真正执行的是外部的系统代码。

## 一个真实的例子

你之前让我"从 Kaggle 下载电商数据集"——完整链路：

```
你: "帮我从互联网上找到更多电商数据"

Claude 的内部循环:

Step 1: 我决定先搜索
  → [WebSearch: "open source ecommerce dataset download 2024"]
  系统返回: [搜索结果列表]

Step 2: 我看到 Kaggle 有合适的数据集，决定下载
  → [Bash: "kagglehub.dataset_download('olistbr/brazilian-ecommerce')"]
  系统返回: "Downloaded to: /Users/mac/.cache/kagglehub/..."

Step 3: 下载完了，检查数据
  → [Bash: "ls -lh /Users/mac/.cache/kagglehub/.../"]
  系统返回: [文件列表]

Step 4: 数据有了，转成项目格式
  → [Write: "code/lib/generate_test_data.py"]
  系统: 文件已创建

Step 5: 执行转换
  → [Bash: "python3 code/lib/generate_test_data.py"]
  系统返回: "✅ 30 test cases generated"

Step 6: 数据转化完成，向你汇报
  → "✅ 已下载 Olist 数据，30 条测试用例已就绪"
```

**每个 `→ [工具名: 参数]` 都是模型输出的一段结构化 JSON**，不是自然语言。系统解析 JSON，执行对应的函数，把结果传给模型。

## 模型怎么知道有哪些工具？

训练时不硬编码工具。**工具是在推理时告诉模型的**——通过 System Prompt：

```
System Prompt (Claude 收到的一部分):
  你可以使用以下工具：

  1. WebSearch(query) — 搜索互联网
  2. Bash(command) — 执行 shell 命令
  3. Read(file_path) — 读取文件内容
  4. Write(file_path, content) — 创建/覆盖文件
  5. Edit(file_path, old, new) — 替换文件中的文本

  当需要使用工具时，输出:
  {"tool": "Bash", "command": "ls -la"}

  当不需要工具时，直接回复用户。
```

**模型训练时见过大量"使用工具的对话"范例**，学会了：看到用户说"帮我搜一下"→ 输出 `WebSearch(...)`，看到"帮我写个文件"→ 输出 `Write(...)`。

## 安全边界

```
工具调用不是"模型为所欲为"——系统在中间做权限控制：

模型决定: "我要删掉这个文件" → Bash("rm -rf /important/")
                                  ↓
系统检查: 这个命令在权限白名单里吗？ → ❌ 不在
                                  ↓
系统拒绝: "需要用户确认" 或直接拒绝执行
```

**模型只有"建议权"，没有"执行权"。** Bash、文件操作最终都是系统执行的，系统可以拦截危险操作。

## 对应你的项目

你的 `eval_generation_cases.py` 已经在用这个小循环了：

```python
# 你的代码在做的事，和 Agent 的 Tools 一样：
def run_case(model, case):
    cmd = ["python3", "generate", "--prompt", case["prompt"]]  # ← 组装指令
    proc = subprocess.run(cmd, capture_output=True)            # ← 系统执行
    output = proc.stdout                                      # ← 拿到结果
    ok = check(output, case["must"])                          # ← 判断结果
    return ok, output
```

如果你把模型的 `generate` 改成支持"调用函数"的模式，你的模型也能变成 Agent——不只是回答 Q&A，还能自己决定"我需要查一下用户画像"、"我需要计算一下预算"。

## 总结

| 层级 | 能力 | 怎么做到的 |
|:--|:--|:--|
| 聊天 | 回答问题 | 纯文本生成 |
| 搜索 | 联网查资料 | 模型输出 `WebSearch(...)` → 系统执行 |
| 操作 | 读写文件、执行命令 | 模型输出 `Bash(...)` / `Write(...)` → 系统执行 |
| 组合 | 搜→下载→转换→报告 | 多步循环：调工具→拿结果→再调下一个→最终回答 |

**核心**：模型不是魔法——它只是一个"决策者"，决定调用什么工具。真正干活的是外部代码。这和人类用计算机一样：大脑决定做什么，手去敲键盘。工具调用就是模型的"手"。
