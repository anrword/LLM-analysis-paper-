#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step1_extract.py — 下载论文 LaTeX 源码，提取表格卡片，存入数据库
================================================================

用法：
    python step1_extract.py 2310.12345
    python step1_extract.py 2310.12345 2401.67890   # 批量加载
    python step1_extract.py --list                   # 查看已存储的论文
    python step1_extract.py --show 2310.12345        # 查看论文卡片详情
    python step1_extract.py --delete 2310.12345      # 删除论文

架构：
    Step 1  按章节分块（正则 \\section）
    Step 2  正则提取标题 / 摘要 → PaperCard
    Step 3  LLM 提取包含表格的章节 → N 张 TableCard（LaTeX 格式）
    Step 4  写入 SQLite 数据库
"""

import sys
import re
import argparse
import arxiv

try:
    from arxiv_to_prompt import process_latex_source
except ImportError:
    print("❌ 需要: pip install arxiv-to-prompt")
    sys.exit(1)

import db
import llm_client as llm
from models import TableCard, PaperCard
from config import LLM_MAX_TOKENS_EXTRACT, LLM_TIMEOUT_EXTRACT

# ── LLM Prompt ──────────────────────────────────────────────

_EXTRACTION_PROMPT = """\
你是一个学术论文实验结果提取专家。

任务：从论文章节中提取所有表格，每个完整的表格构建一张卡片。

章节名称：{section_name}

章节内容：
{section_content}

请提取这个章节中的所有表格，以 JSON 格式输出：

```json
{{
  "cards": [
    {{
      "table_caption": "表格标题（完整）",
      "dataset_raw": "数据集名称（保持原文，如 SST2、sst-2、CORA）",
      "metrics_raw": {{
        "Accuracy": 0,
        "F1-Score": 0
      }},
      "conditions": "实验条件/设置（如：无攻击、Clean数据、SFT微调）",
      "method": "本文方法名",
      "table_content": "完整 LaTeX tabular 代码，见规则第 7 条"
    }}
  ]
}}
```

提取规则：
1. **一个表格 = 一张卡片**（不要拆分表格）
2. **跳过数据集统计表**：如果表格内容只有 Train Size / Test Size / Classes / Avg Tokens / Samples 等数据集描述信息，不提取该表格
3. **table_caption**：表格完整标题
4. **dataset_raw**：
   - 提取**这个表格所使用的数据集名称**，保持原文写法
   - 数据集名可以来自两个地方：
     a) 表格本身：列标题中的数据集名（如 MMLU、ARC、BoolQ），行标签中的数据集名
     b) 正文对该表的描述：如 "Table X shows results on XXX and YYY"、"我们在 XXX 上评估"
   - 如果表格对比多个基准数据集（每列一个数据集），提取所有列标题中的数据集名，逗号分隔
   - 章节中有多张表时，每张表独立判断各自的数据集，不要把表A的数据集填到表B上
   - 仅在表本身和正文描述都无法找到任何数据集时填 "N/A"
5. **metrics_raw**：
   - **只提取指标名称，值统一填 0**（具体数值会从 table_content 中读取）
   - 键名尽量规范（Accuracy 而非 acc，F1-Score 而非 F1）
   - 提取表格列名中所有的评估指标，如 Accuracy、Precision、Recall、F1、AUC、BLEU、P-value、Loss 等
   - 不提取标准差、置信区间等辅助信息作为独立指标
6. **conditions**：实验的前提条件或设置,根据论文内容写清楚一点
7. **method**：
   - 如果表格是本文方法的单独结果，写方法名
   - 如果表格对比多个方法，**必须找到本文提出的方法**（标志：行名含 "Ours"、数据加粗 \\textbf、或论文标题中的方法名），填写本文方法名
   - 不要写 "Multiple"，必须明确是哪个方法
8. **table_content**：输出**标准 LaTeX tabular 环境**，示例：
   ```
   \\begin{{tabular}}{{l c c}}
   \\toprule
   Method & Accuracy & F1 \\\\
   \\midrule
   GCN    & 92.3     & 91.8 \\\\
   GAT    & 91.5     & 90.2 \\\\
   \\bottomrule
   \\end{{tabular}}
   ```
   - 保留所有行和列（不要截断）
   - 使用 booktabs 命令（\\toprule / \\midrule / \\bottomrule）
   - 如果原文已有 LaTeX 表格，直接使用原始 tabular 代码
   - 保留 \\pm、\\textbf、$...$ 等 LaTeX 格式

请严格按 JSON 格式输出。\
"""


# ── 结构化分块器 ─────────────────────────────────────────────

def chunk_by_sections(latex: str) -> dict:
    """按 \\section 分割 LaTeX，返回 {section_name: content}。"""
    print(f"\n{'=' * 70}")
    print("📑 [Step 1] 按章节分块")
    print(f"{'=' * 70}")

    all_sections = [
        (m.group(1).strip(), m.start())
        for m in re.finditer(r'\\section\*?\{([^}]+)\}', latex, re.IGNORECASE)
    ]

    sections = {}
    for i, (name, start) in enumerate(all_sections):
        end = all_sections[i + 1][1] if i + 1 < len(all_sections) else len(latex)
        sections[name] = latex[start:end]

    print(f"  找到 {len(sections)} 个章节:")
    for name in sections:
        print(f"    - {name}")
    return sections


def find_table_sections(sections: dict) -> list:
    """找出含 \\begin{table 的章节名称列表。"""
    found = [
        name for name, content in sections.items()
        if re.search(r'\\begin\{table', content, re.IGNORECASE)
    ]
    print(f"\n  包含表格的章节: {found}")
    return found


# ── 简单信息提取器 ───────────────────────────────────────────

def extract_title(latex: str) -> str:
    m = re.search(r'\\title\{([^}]+)\}', latex)
    if not m:
        return "Unknown Title"
    t = m.group(1)
    t = re.sub(r'\\[a-zA-Z]+\{([^}]*)\}', r'\1', t)
    t = re.sub(r'\\[a-zA-Z]+', '', t)
    return t.strip()


def extract_abstract(latex: str) -> str:
    m = re.search(r'\\begin\{abstract\}(.*?)\\end\{abstract\}', latex, re.DOTALL)
    if not m:
        return ""
    a = m.group(1)
    a = re.sub(r'\\[a-zA-Z]+\{([^}]*)\}', r'\1', a)
    a = re.sub(r'\\[a-zA-Z]+', '', a)
    return a.strip()


# ── LLM 卡片提取 ─────────────────────────────────────────────

def extract_cards_from_section(
    paper_id: str,
    section_name: str,
    section_content: str,
    start_index: int = 1,
) -> list[TableCard]:
    """对单个章节调用 LLM，返回 TableCard 列表。start_index 为全局卡片序号起点。"""
    print(f"\n  [LLM 提取] 章节: {section_name}  ({len(section_content)} 字符)")

    prompt = _EXTRACTION_PROMPT.format(
        section_name=section_name,
        section_content=section_content,
    )

    raw = llm.call_llm(
        prompt,
        max_tokens=LLM_MAX_TOKENS_EXTRACT,
        timeout=LLM_TIMEOUT_EXTRACT,
    )
    if not raw:
        return []

    print(f"    [调试] 返回预览: {raw[:300]}...")

    data = llm.parse_json_response(raw)
    if not data:
        return []

    cards = []
    for i, cd in enumerate(data.get("cards", []), start_index):
        card = TableCard(
            card_id=f"{paper_id}__{section_name}__table{i:02d}",
            paper_id=paper_id,
            source_section=section_name,
            table_caption=cd.get("table_caption", ""),
            dataset_raw=cd.get("dataset_raw", "Unknown"),
            metrics_raw=cd.get("metrics_raw", {}),
            conditions=cd.get("conditions", ""),
            method=cd.get("method", ""),
            table_content=cd.get("table_content", ""),
        )
        cards.append(card)
        print(f"      → 卡片{i:02d}: {card.table_caption[:60]}  (数据集: {card.dataset_raw})")

    print(f"    ✓ 提取 {len(cards)} 张卡片")
    return cards


# ── 主流程：加载单篇论文 ──────────────────────────────────────

def load_paper(arxiv_id: str, force: bool = False) -> bool:
    """
    下载 → 分块 → 提取 → 存库。
    force=True 时即使已存在也重新提取。
    """
    arxiv_id = arxiv_id.strip()
    # 提取纯 ID
    m = re.search(r'(\d+\.\d+)', arxiv_id)
    if m:
        arxiv_id = m.group(1)

    print(f"\n{'=' * 70}")
    print(f"📥 加载论文 {arxiv_id}")
    print(f"{'=' * 70}")

    if not force and db.paper_exists(arxiv_id):
        print(f"  ℹ️  数据库中已存在 {arxiv_id}，跳过（使用 --force 强制重新提取）")
        return True

    # 下载
    print("  [下载] LaTeX 源码...")
    try:
        latex = process_latex_source(arxiv_id, use_cache=True)
    except Exception as exc:
        print(f"  ❌ 下载异常: {exc}")
        return False

    if not latex:
        print("  ❌ 无法获取源码")
        return False
    print(f"  ✓  下载完成 ({len(latex)} 字符)")

    # Step 1 分块
    sections = chunk_by_sections(latex)

    # Step 2 提取基础信息
    print(f"\n{'=' * 70}")
    print("📋 [Step 2] 提取大卡片（标题+摘要优先 arXiv API）")
    print(f"{'=' * 70}")

    title = None
    abstract = None

    # 优先从 arXiv API 获取标题和摘要
    try:
        search = arxiv.Search(id_list=[arxiv_id])
        paper = next(search.results())
        title = paper.title
        abstract = paper.summary
        print(f"  ✓ 从 arXiv API 获取标题和摘要成功")
    except Exception as e:
        print(f"  ⚠️ 从 arXiv API 获取失败: {e}，将使用正则提取")

    # 如果 API 获取失败，回退到正则提取
    if not title:
        title = extract_title(latex)
        print(f"  → 使用正则提取标题")
    if not abstract:
        abstract = extract_abstract(latex)
        print(f"  → 使用正则提取摘要")

    # 打印完整内容（无字数限制）
    print(f"  标题: {title}")
    print(f"  摘要: {abstract}")

    # Step 3 LLM 提取小卡片
    print(f"\n{'=' * 70}")
    print("🤖 [Step 3] 提取小卡片（LLM）")
    print(f"{'=' * 70}")
    table_sections = find_table_sections(sections)

    # 跳过附录（Appendix）中的表格
    table_sections = [
        s for s in table_sections
        if not re.search(r'\bappendix\b', s, re.IGNORECASE)
    ]
    if table_sections:
        skipped = set(find_table_sections(sections)) - set(table_sections)
        for s in skipped:
            print(f"  ⏭️  跳过附录章节: {s}")

    all_cards: list[TableCard] = []
    global_idx = 1  # 跨章节全局序号
    for sec_name in table_sections:
        cards = extract_cards_from_section(arxiv_id, sec_name, sections[sec_name],
                                           start_index=global_idx)
        all_cards.extend(cards)
        global_idx += len(cards)

    # 去重：相同 (caption前80字符, dataset_raw, 指标键集合) 视为重复
    seen = set()
    deduped_cards = []
    dup_count = 0
    for card in all_cards:
        key = (card.table_caption[:80], card.dataset_raw,
               tuple(sorted(card.metrics_raw.keys())))
        if key in seen:
            dup_count += 1
            print(f"      ⚠️  跳过重复卡片: {card.card_id}")
            continue
        seen.add(key)
        deduped_cards.append(card)
    if dup_count > 0:
        print(f"      ℹ️  去重: 跳过 {dup_count} 张重复卡片，保留 {len(deduped_cards)} 张")

    # Step 4 写入数据库
    print(f"\n{'=' * 70}")
    print("💾 [Step 4] 写入数据库")
    print(f"{'=' * 70}")
    paper = PaperCard(
        paper_id=arxiv_id,
        title=title,
        abstract=abstract,
        table_cards=deduped_cards,
    )
    db.upsert_paper(paper)
    for card in deduped_cards:
        db.upsert_table_card(card)

    print(f"  ✅ 已写入: 1 篇论文 + {len(deduped_cards)} 张卡片")
    return True


# ── 查看功能 ────────────────────────────────────────────────

def cmd_list():
    """打印已存储的论文列表。"""
    papers = db.list_papers()
    if not papers:
        print("📭 数据库中暂无论文")
        return

    print(f"\n{'=' * 70}")
    print(f"📚 已存储论文（共 {len(papers)} 篇）")
    print(f"{'=' * 70}")
    for i, p in enumerate(papers, 1):
        title_short = (p["title"] or "")[:60]
        print(f"\n  {i}. [{p['paper_id']}]  {title_short}")
        print(f"       卡片数: {p['card_count']}    加载时间: {p['loaded_at'][:19]}")


def cmd_show(paper_id: str):
    """打印单篇论文的所有表格卡片详情（LaTeX 格式）。"""
    paper = db.get_paper(paper_id)
    if not paper:
        print(f"❌ 未找到论文 {paper_id}")
        return

    print(f"\n{'=' * 70}")
    print(f"📊 论文详情 — {paper_id}")
    print(f"{'=' * 70}")
    print(f"标题  : {paper.title}")
    print(f"摘要  : {paper.abstract[:200]}...")
    print(f"卡片数: {len(paper.table_cards)}")

    for i, card in enumerate(paper.table_cards, 1):
        print(f"\n  {'─' * 66}")
        print(f"  📋 卡片 {i}/{len(paper.table_cards)}  [{card.card_id}]")
        print(f"  {'─' * 66}")
        print(f"  来源章节  : {card.source_section}")
        print(f"  表格标题  : {card.table_caption}")
        print(f"  数据集(原): {card.dataset_raw}")
        print(f"  数据集(标): {card.dataset_norm or '（未标准化）'}")
        print(f"  方法      : {card.method}")
        print(f"  实验条件  : {card.conditions}")
        print(f"\n  📈 原始指标:")
        for k, v in card.metrics_raw.items():
            print(f"    • {k}: {v}")
        if card.metrics_norm:
            print(f"\n  📈 标准化指标:")
            for k, v in card.metrics_norm.items():
                print(f"    • {k}: {v}")
        print(f"\n  📄 LaTeX 表格:")
        print(f"  {'·' * 66}")
        for line in card.table_content.splitlines():
            print(f"    {line}")
        print(f"  {'·' * 66}")

    print(f"\n{'=' * 70}")
    print("提示: 运行 step2_normalize.py 对数据集名和指标键进行标准化")


# ── CLI 入口 ────────────────────────────────────────────────

def main():
    db.init_db()

    parser = argparse.ArgumentParser(
        description="step1_extract — 加载 arXiv 论文并存入数据库"
    )
    parser.add_argument("arxiv_ids", nargs="*", help="arXiv ID（可多个）")
    parser.add_argument("--list",   action="store_true", help="列出已存储的论文")
    parser.add_argument("--show",   metavar="ID",        help="查看指定论文的卡片详情")
    parser.add_argument("--delete", metavar="ID",        help="删除指定论文及其卡片")
    parser.add_argument("--force",  action="store_true", help="强制重新提取已存在的论文")
    args = parser.parse_args()

    if args.list:
        cmd_list()
    elif args.show:
        cmd_show(args.show)
    elif args.delete:
        db.delete_paper(args.delete)
    elif args.arxiv_ids:
        for aid in args.arxiv_ids:
            load_paper(aid, force=args.force)
        print("\n✅ 全部完成")
        cmd_list()
    else:
        # 交互模式
        while True:
            print("\n" + "=" * 70)
            print("菜单: 1.加载论文  2.查看列表  3.查看卡片详情  4.删除论文  5.退出")
            print("=" * 70)
            choice = input("选择: ").strip()

            if choice == "1":
                raw = input("arXiv ID（多个用空格或逗号分隔）: ").strip()
                if raw:
                    ids = [x.strip() for x in re.split(r"[,\s]+", raw) if x.strip()]
                    force = input("强制重新提取？(y/N): ").strip().lower() == "y"
                    for aid in ids:
                        load_paper(aid, force=force)
            elif choice == "2":
                cmd_list()
            elif choice == "3":
                cmd_list()
                pid = input("\n论文 ID: ").strip()
                if pid:
                    cmd_show(pid)
            elif choice == "4":
                cmd_list()
                pid = input("\n要删除的论文 ID: ").strip()
                if pid:
                    confirm = input(f"确认删除 {pid}？(y/N): ").strip().lower()
                    if confirm == "y":
                        db.delete_paper(pid)
            elif choice == "5":
                print("👋 再见！")
                break
            else:
                print("❌ 无效选择")


if __name__ == "__main__":
    main()
