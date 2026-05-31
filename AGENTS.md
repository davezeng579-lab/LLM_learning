# AGENTS.md — 项目协作规范

> 本文件约束所有在本仓库中工作的 Agent 行为。
> 任何 Agent 在做出变更前，**必须先读取并遵守本文件**。

---

## 一、项目性质

这是一个 **教育用途** 的 LLM 学习项目，核心目标：

- 通过 [`code/src/mini_transformer_lm.py`](code/src/mini_transformer_lm.py)（≈450 行 NumPy 纯手写 GPT）逐层理解大模型内部机制
- 用 Mermaid 流程图 + 配套 Demo + 分阶段追踪器来降低学习门槛
- **仓库所有者是学习者本人**，Agent 的角色是辅助理解和记录

---

## 二、核心规则：变更必须同步

> ⚠️ **这是最关键的规则。任何变更（代码、文档、Demo）都不得孤立存在。**

### 2.1 同步清单

| 变更类型 | 必须同步更新 |
|:---------|:-------------|
| 新增或修改核心代码 (`code/src/mini_transformer_lm.py`) | `tracker/LEARNING_TRACKER.md`（话题/代码链接）+ `README.md`（如有行为变化） |
| 新增 Demo / 文档 | `tracker/LEARNING_TRACKER.md`（话题 + 文件地图） + `README.md`（项目文件列表） |
| 新增学习话题理解 | `tracker/LEARNING_TRACKER.md`（勾选 checkbox + 补充笔记） |
| 新增稳定知识或方法论 | `knowledge_doc/`（知识正文）+ `tracker/LEARNING_TRACKER.md`（索引）+ `README.md`（入口） |
| 新增**基础知识**（forward/generate、三阶段训练、CoT等不涉及推导的概念） | `knowledge_doc/fundamentals/`（独立 .md 文件，一个概念一个文件）+ `KNOWLEDGE_BASE.md §二`（索引表）+ `README.md`（文件树） |
| 新增跨项目经验 | workspace 根 `zzd_memory/` 备份 + Codex memory（如可写）+ 相关 skill（如可复用） |
| 新增/修改训练语料 | `README.md`（文件列表） + `tracker/LEARNING_TRACKER.md`（文件地图） |
| 目录结构调整 | `tracker/LEARNING_TRACKER.md`（文件地图） + `README.md`（项目文件列表） + `AGENTS.md`（文件职责表） |
| 修改 `tracker/model_architecture.md` | `code/lib/model_architecture.py`（如有对应 ASCII 图也需同步） |

### 2.2 同步检查流程

```
变更完成后，Agent 必须自问：
  ✅ tracker/LEARNING_TRACKER.md — 需要新增/勾选/更新话题吗？文件地图还准确吗？
  ✅ knowledge_doc/              — 稳定知识是否已沉淀？基础知识是否写入 fundamentals/？和 tracker/README 是否互链？
  ✅ workspace 根 zzd_memory/     — 跨项目经验是否需要备份？Codex memory 是否需要同步？
  ✅ README.md                   — 项目文件列表还准确吗？代码阅读路线需要调整吗？
  ✅ AGENTS.md                   — 文件职责表还准确吗？
  ✅ model_architecture.md       — 架构有变化吗？
  ✅ 所有交叉引用链接            — 路径还正确吗？
```

---

## 三、文件职责（修改前必须理解）

| 文件 | 角色 | 修改原则 |
|:-----|:-----|:--------|
| `code/src/mini_transformer_lm.py` | 🔥 **核心源码**，不可轻易修改 | 仅在修复 bug 或增强教学 clarity 时动；保持 NumPy 纯手写风格 |
| `README.md` | 📖 **项目入口**，给人类看 | 保持简洁；包含项目说明、运行方式、文件列表、代码阅读路线 |
| `AGENTS.md` | 🤖 **本文件**，Agent 协作规范 | 项目规范或目录结构变更时更新 |
| `tracker/LEARNING_TRACKER.md` | 🗺️ **学习进度追踪器**，分 6 个阶段 | 每次讨论新概念必须新增或勾选话题；保持 checkbox 准确；文件地图保持最新 |
| `tracker/LEARNING_PLAN.md` | 📋 **学习计划** | 分阶段路线图，与 TRACKER 保持同步 |
| `tracker/EXPERIMENTS.md` | 🧪 **实验记录** | 每次训练后新增一行；包含参数、loss、checkpoint 路径 |
| `tracker/model_architecture.md` | 📐 **架构流程图**，Mermaid 图表 | 核心架构有变时更新；注解保持与讨论结论一致 |
| `knowledge_doc/` | 📒 **稳定知识库** | `KNOWLEDGE_BASE.md` 为索引；`fundamentals/` 放不涉及推导的基础知识（一个概念一个 .md） |
| `code/lib/model_architecture.py` | 📐 架构图 ASCII 源码 | 与 model_architecture.md 内容保持一致 |
| `code/lib/convert_kaggle_data.py` | 🔧 Kaggle 数据转换脚本 | 将 Kaggle CSV 转为项目中文模板格式；新增外部数据源时复用 |
| `code/src/mini_transformer_torch.py` | 🔥 PyTorch 版最新架构 | 对照 NumPy 手写版学习 autograd；支持 Char/BPE，当前默认推荐 CharTokenizer |
| `code/test/demo_*.py` | 🧪 **配套 Demo**，独立可运行的 Python 脚本 | 每个 Demo 聚焦一个概念；保持简洁（<150 行）；需有中文注释 + print 输出 |
| `code/test/eval_generation_cases.py` | ✅ **批量评估脚本** | 支持硬编码核心用例 + `--test-file` 加载 Q&A 文件 |
| `code/test/demo_dpo_ppo.py` | 🧪 DPO vs PPO 对齐方法对比 | DPO loss 手算 + RLHF 架构分析 |
| `code/test/demo_lr_schedule.py` | 🧪 学习率调度可视化 | Warmup+Cosine+Constant 三种策略对比 |
| `data/train_data/*.txt` | 📝 **训练语料**，多个源文件 | 新增语料放此目录；`preference_pairs.txt` 为 DPO 偏好数据 |
| `data/test_data/*.txt` | 🧪 **测试语料** | `test_curated_18.txt` 为随机拆分测试集 |
| `run_demo.sh` | 🚀 一键训练+生成脚本 (v1) | 路径指向 `code/src/mini_transformer_lm.py` 和 `data/train_data/` |
| `run_demo_v2.sh` | 🚀 一键训练+生成脚本 (v2) | 三阶段：数据准备 + 商品目录预训练 + 用户意图微调 |
| `run_demo_v3.sh` | 🚀 一键训练+生成脚本 (v3) | v2 架构 + warmup/cosine 学习率 + 更长微调 |
| `run_demo_torch.sh` | 🚀 PyTorch v4 训练脚本 | 两阶段训练：stage1 预训练 + stage2 本地意图微调；默认 CharTokenizer |
| `checkpoints/` | 💾 训练后的模型参数 | 通过训练脚本生成 |
| `logs/` | 🧾 **执行日志**，记录训练/评估过程 | 任何训练、批量评估、长时间实验都必须写入带时间戳的日志文件 |

---

## 四、代码编写规范

### 4.1 所有代码必须中文友好

- 注释用中文
- 打印输出用中文
- 变量名保持英文（与核心源码风格一致）

### 4.2 Demo 文件规范

- 文件名：`demo_<概念名>.py`，放在 `code/test/`
- 可独立运行（`python3 code/test/demo_xxx.py`）
- 开头 docstring 说明对应核心代码的哪几行
- 必须包含：概念解释 + 小例子手算 + 可视化输出
- Demo 不应依赖本项目其他文件（只依赖 numpy）

### 4.3 架构文档规范

- Mermaid 图表优先（VS Code 可直接预览）
- 每个节点附带 `📌` 注解（解释"为什么这样设计"）
- 同步维护 `code/lib/model_architecture.py` 中的 ASCII 版本

### 4.4 训练语料规范

- 所有语料放在 `data/train_data/`
- 文件名描述内容来源（如 `ecommerce_profiles.txt`、`ecommerce_product_profiles.txt`、`ecommerce_intent_qa.txt`）
- 新增语料后通过 `run_demo.sh` 自动生成 `all_train_stage1.txt`、`all_train_stage2.txt` 和 `all_train.txt`
- 训练命令始终指向脚本生成的合并文件

### 4.5 执行日志规范

- 所有训练、批量评估、长时间实验必须写入 `logs/`。
- 日志文件名使用日期归档：`logs/YYYY-MM-DD/train_*.log` 或 `logs/YYYY-MM-DD/eval_*.log`。
- 日志至少包含：执行开始/结束时间、各阶段耗时、数据规模、模型参数、每个记录点的 `step/loss/grad_norm/step_sec/avg_step_sec/elapsed_sec`、checkpoint 路径、最终生成样例、批量测试结果。
- 优先通过 `./run_demo.sh` 执行训练，因为脚本会同时实时打印并用 `tee` 保存日志。
- 如果手动运行训练或评估命令，也必须使用同等日志方式保存输出，例如 `... 2>&1 | tee logs/$(date +%F)/manual_YYYYMMDD_HHMM.log`。
- 训练或评估结束后，需要在回复用户时说明日志路径；如结果会进入实验记录，还要同步更新 `tracker/EXPERIMENTS.md`。

---

## 五、Agent 交互规范

### 5.1 理解用户意图

- 用户是**学习者**，不是项目协作者
- 回答优先解释「为什么」而非「怎么做」
- 每个概念给出：直觉 → 数学公式 → 代码对应 → 可运行 Demo

### 5.2 知识沉淀

- 每次讨论超过 3 轮的概念，必须沉淀到至少一个地方：
  - 进行中任务/待学概念：`tracker/LEARNING_TRACKER.md`
  - 架构关系/流程图：`tracker/model_architecture.md`
  - 稳定结论/方法论/可迁移经验：`knowledge_doc/`
  - **基础知识（不涉及推导的大概念）**：`knowledge_doc/fundamentals/`，一个概念一个 .md 文件，同步更新 `KNOWLEDGE_BASE.md §二` 索引表
- 跨项目实践经验必须备份到 workspace 根 `zzd_memory/`；如果权限允许，也同步到 Codex memory。
- 如果经验能服务未来项目，应同步更新 `$project-practice-capture` skill。
- Demo 如果帮助了理解，立即创建并归档到 `code/test/`

### 5.3 禁止行为

- ❌ 未经确认修改核心源码 `code/src/mini_transformer_lm.py`
- ❌ 创建 Demo 后不更新 Tracker 和 README
- ❌ 讨论完概念后不沉淀到 tracker
- ❌ 稳定结论只留在聊天里，不进入 `knowledge_doc/`
- ❌ 讨论了基础知识概念（forward/generate、训练阶段、CoT等）但不沉淀到 `knowledge_doc/fundamentals/`
- ❌ 跨项目记忆只写一处，不备份到 workspace 根 `zzd_memory/`
- ❌ 移动文件后不修复所有交叉引用链接
- ❌ 使用非 NumPy 的深度学习框架（保持项目纯 NumPy 定位）

---

## 六、Tracker 维护规范

`tracker/LEARNING_TRACKER.md` 是项目的"大脑"，记录了所有学习进度。

### 6.1 新增话题

```markdown
- [ ] **X.Y 话题标题** — 一句话描述
  - 理解：核心要点
  - 📎 代码：[LX-LY](../code/src/mini_transformer_lm.py#LX-LY)
  - 🧪 Demo：[`demo_xxx.py`](../code/test/demo_xxx.py) — 说明（如有）
  - 笔记：[model_architecture.md §X](model_architecture.md#anchor)（如有）
```

### 6.2 勾选话题

当讨论完成一个概念后，将 `- [ ]` 改为 `- [x]`。

### 6.3 更新统计

文件底部的统计数字必须与实际 checkbox 数量一致。

---

## 七、变更前检查清单

```
□  我修改了核心代码吗？
    → 是：同步更新 tracker 话题 + README（如有行为变化）+ model_architecture（如有架构变化）

□  我新增了 Demo 吗？
    → 是：同步更新 tracker（新增话题 + 文件地图）+ README（项目文件列表）

□  我新增/修改了训练语料吗？
    → 是：放 data/train_data/，运行合并命令，更新 README + tracker 文件地图；合成/真实数据边界必须写清楚

□  我执行了训练、批量评估或长时间实验吗？
    → 是：确认输出已写入 logs/，并在回复中给出日志路径；必要时更新 tracker/EXPERIMENTS.md

□  我沉淀了稳定知识或方法论吗？
    → 是：写入 knowledge_doc/，并在 tracker/README 中保留入口
    → 是基础知识吗？写入 knowledge_doc/fundamentals/，更新 KNOWLEDGE_BASE.md §二索引表

□  我形成了跨项目经验吗？
    → 是：写入 workspace 根 zzd_memory/；尝试同步 Codex memory；如可复用则更新 project-practice-capture skill

□  我新增/修改了文档吗？
    → 是：同步更新 tracker 中的交叉引用 + README（如涉及）

□  我移动了文件吗？
    → 是：修复所有文件中的相对路径引用 + 更新 AGENTS.md 文件职责表

□  我讨论了新概念吗？
    → 是：沉淀到 tracker（新增并勾选话题）
```

---

> **核心原则**：代码、文档、Demo、Tracker、README、Knowledge Base、Memory、Skill 是一条链。任何一项变更，都要主动检查其余几项是否需要同步。
>
> 最后更新：2026-06-01
