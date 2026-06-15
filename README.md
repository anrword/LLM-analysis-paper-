# 混合智能论文对比系统

## 文件结构


## 操作流程

1. **添加新论文**：输入你想添加的 arXiv 论文 ID，可以同时添加多篇论文，方法是（输入 arXiv ID，逗号或空格分隔）。
2. 输入 2 篇或以上已在数据库中的论文 ID，系统将自动匹配数据集和指标，调用 LLM 打分排名。或直接在论文列表中点击"一键对比"与所有其他论文对比。
3. 对提取的论文不满意，则直接找到该论文的 arXiv ID，点击"重新提取"。
4. 点击"查看详细"可以看该论文的表格 chunk 和比对结果。

## 每个文件的基本说明

- **config.py**：全局配置中心，存放 API 密钥、模型名称（DeepSeek-V3.2）、请求地址、超时时间、Token 上限及向量化模型等参数，是整个系统的参数开关。
- **models.py**：数据结构定义层，用 dataclass 定义了 TableCard（单张表格卡片，含数据集、指标、LaTeX 源码等字段的原始值和标准化值）和 PaperCard（论文大卡片，含标题、摘要及其下所有表格卡片），是整个系统的数据骨架。
- **db.py**：SQLite 数据库操作层，负责建表、论文与卡片的增删查改、对比运行记录的持久化、结果复用查询等全部存储逻辑，系统所有中间结果和最终排名都经它落盘。
- **llm_client.py**：大语言模型 API 封装层，统一处理 HTTP 请求、超时重试、JSON 解析及 LaTeX 命令的转义修复，供提取和对比模块共用。
- **step1_extract.py**：论文加载流水线，下载 arXiv LaTeX 源码 → 按 `\section` 分块 → 正则提取标题摘要 → LLM 逐章节提取表格卡片 → 去重后写入数据库。
- **step2_normalize.py**：字段标准化模块，用正则规则将原始数据集名（如 sst2）映射为标准名（SST-2），将指标键（如 Acc）映射为标准键（Accuracy），同时清洗方法名中的 LaTeX 残留，标准化后的字段写入 `_norm` 列供后续匹配使用。
- **special.py**：核心对比排名引擎，四阶段流水线——加载论文卡片 → 两两枚举找可比表格对并用 LLM 逐对打分 → 加权积分汇总（含数据覆盖度和指标常见性因子）→ LLM 综合所有证据输出最终排名与分数据集分析报告。
- **web_app.py**：Flask Web 可视化界面，提供仪表盘（论文/卡片统计）、论文详情、两篇论文逐表对比、历史运行记录及单次运行完整结果等页面的后端路由。
- **templates/**：Jinja2 前端模板目录，包含布局基页、仪表盘、论文详情、论文对比、运行列表和运行详情六个页面模板，配合 web_app.py 渲染 Web 界面。
- **papers.db**：SQLite 数据库文件，存储论文元数据、表格卡片、对比运行记录、逐对结果、积分快照和最终排名等全部持久化数据。

    

```
具体的/
├── config.py          # API Key / 模型 / 路径配置
├── models.py          # 数据结构（TableCard, PaperCard）
├── db.py              # SQLite 数据库操作层（含结果持久化）
├── llm_client.py      # LLM API 封装
├── step1_extract.py   # 下载论文 → LLM 提取卡片 → 存库
├── step2_normalize.py # 标准化数据集名 / 指标键
├── special.py         # 多论文综合对比排名（核心）
├── web_app.py         # Web 可视化界面（Flask）
└── templates/         # 前端页面模板
    ├── layout.html
    ├── dashboard.html
    ├── paper.html
    ├── compare.html
    ├── runs.html
    └── run.html
```

## 安装依赖

```bash
pip install flask sentence-transformers requests numpy
```

## 使用流程

### Step 1：加载论文

```bash
# 加载单篇
python step1_extract.py 2310.12345

# 批量加载
python step1_extract.py 2310.12345 2401.67890

# 查看已存储的论文列表
python step1_extract.py --list

# 查看某篇论文的所有表格卡片（含 LaTeX 原始内容）
python step1_extract.py --show 2310.12345

# 强制重新提取（已存在也重新跑 LLM）
python step1_extract.py --force 2310.12345

# 删除论文及其卡片
python step1_extract.py --delete 2310.12345
```

### Step 2：标准化卡片

```bash
# 只处理未标准化的卡片（增量）
python step2_normalize.py

# 强制重新标准化所有卡片
python step2_normalize.py --force

# 查看标准化统计
python step2_normalize.py --show
```

### Step 3：多论文综合对比排名

```bash
# 直接指定 2 篇或以上论文 ID
python special.py 2310.12345 2401.67890 2312.11111

# 交互模式（自动列出已存储论文供选择）
python special.py

# 取数据库最近 N 篇论文
python special.py --top 5

# 显示每对表格的详细 LLM 分析
python special.py 2310.12345 2401.67890 --verbose

# 跳过 Phase 4（只看积分榜，不调用 LLM 做最终排名）
python special.py 2310.12345 2401.67890 --no-final
```

**运行流程说明**：

| 阶段 | 说明 |
|------|------|
| Phase 1 | 从数据库加载 N 篇论文的所有表格卡片 |
| Phase 2 | 两两枚举 C(N,2) 对论文，找可比表格对（数据集+指标均重叠），调用 LLM 逐对打分 |
| Phase 3 | 汇总积分矩阵，加权归一化产出综合评分 |
| Phase 4 | LLM 综合所有证据，给出最终排名 + 分析报告 |

**积分规则**：每对可比表格：
- `High` 胜 +3，`Medium` 胜 +2，`Low` 胜 +1，平局各 +1
- 加权因子：置信度权重 × 数据集覆盖度 × 指标常见性 → 最终归一化到 [0, 1]

**结果持久化**：每次运行自动存入 SQLite，可在 Web 界面查看历史。

### Web 可视化界面

```bash
# 启动 Web 服务
python web_app.py

# 浏览器打开 http://localhost:5000
```

| 页面 | 路由 | 内容 |
|------|------|------|
| 仪表盘 | `/` | 论文/卡片统计、近期对比运行 |
| 论文详情 | `/paper/<id>` | 所有表格卡片、对比历史、历史排名 |
| 论文对比 | `/paper/<a>/vs/<b>` | 两篇论文逐对卡片对比（按数据集分组，含 LLM 分析） |
| 运行历史 | `/runs` | 所有对比运行记录 |
| 运行详情 | `/run/<id>` | 某次运行的完整结果（积分榜 + 排名 + 全部 pairwise） |

## 数据库结构

数据库文件：`papers.db`（SQLite）

### 基础表

| 表名 | 说明 |
|------|------|
| `papers` | 论文基础信息（paper_id, title, abstract） |
| `table_cards` | 表格卡片，含原始字段和标准化字段 |

### 对比结果表（special.py 运行时自动写入）

| 表名 | 说明 |
|------|------|
| `comparison_runs` | 每次对比运行的元数据（时间、参与论文、状态） |
| `pairwise_results` | 每对表格的 LLM 对比结果（胜者、置信度、指标差异、分析） |
| `paper_scores` | Phase 3 积分快照（含数据集覆盖度） |
| `final_rankings` | Phase 4 LLM 最终排名（优劣势、结论、分数据集分析） |

### table_cards 字段

| 字段 | 说明 |
|------|------|
| `card_id` | 唯一 ID（`paper_id__section__tableN`） |
| `paper_id` | 所属论文 |
| `source_section` | 来源章节 |
| `table_caption` | 表格标题 |
| `dataset_raw` | LLM 提取的原始数据集名 |
| `metrics_raw` | LLM 提取的原始指标（JSON） |
| `conditions` | 实验条件 |
| `method` | 方法名 / "Multiple" |
| `table_content` | 完整 LaTeX tabular 代码 |
| `dataset_norm` | 标准化数据集名（step2 写入） |
| `metrics_norm` | 标准化指标键值（step2 写入） |
| `normalized_at` | 标准化时间 |

## 注意事项

- **标准化后才能对比**：对比的匹配条件是数据集名和指标键有交集，请先运行 step2
- **API Key**：在 `config.py` 中修改 `API_KEY`
- **对比结果自动存储**：运行 special.py 后无需手动保存，结果自动写入 SQLite
- **Web 界面依赖对比数据**：若数据库中没有 comparison_run 记录，部分页面会显示为空

