#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step2_normalize.py — 读取数据库中的卡片，标准化数据集名和指标键
================================================================

用法：
    python step2_normalize.py             # 只处理未标准化的卡片
    python step2_normalize.py --force     # 强制重新标准化所有卡片
    python step2_normalize.py --show      # 查看标准化统计信息

标准化内容：
    dataset_raw  → dataset_norm  （规范数据集名称，如 "sst2" → "SST-2"）
    metrics_raw  → metrics_norm  （规范指标键名，如 "Acc" → "Accuracy"）
"""

import argparse
import re
from typing import Dict, List

import db
from models import TableCard

# ── 数据集名称标准化映射 ──────────────────────────────────────
# 格式：正则模式（忽略大小写） → 标准名
_DATASET_RULES: List[tuple] = [
    # 情感分析
    (r"sst[-_\s]?2",            "SST-2"),
    (r"sst[-_\s]?5",            "SST-5"),
    (r"\bimdb\b",               "IMDB"),
    (r"yelp[-_\s]?review",      "Yelp Review"),
    (r"\byelp\b",               "Yelp"),
    (r"\bamaz[a-z]*[-_\s]?review", "Amazon Review"),

    # 邮件 / 垃圾检测
    (r"\benron\b",              "Enron"),
    (r"\blingu?spam\b",         "LingSpam"),
    (r"\bspambase\b",           "SpamBase"),

    # 图数据集
    (r"\bcora\b",               "Cora"),
    (r"\bciteseer\b",           "CiteSeer"),
    (r"\bpubmed\b",             "PubMed"),
    (r"\bogbn[-_]arxiv\b",      "OGBN-Arxiv"),
    (r"\bogbn[-_]product",      "OGBN-Products"),
    (r"\bogbg[-_]molhiv\b",     "OGBG-MolHIV"),

    # NLI / 文本推理
    (r"\bsnli\b",               "SNLI"),
    (r"\bmnli\b",               "MNLI"),
    (r"\bqnli\b",               "QNLI"),
    (r"\brte\b",                "RTE"),

    # 问答
    (r"\bsquad[-_]?v?2\b",     "SQuAD v2"),
    (r"\bsquad\b",              "SQuAD"),
    (r"\bnaturalq",             "NaturalQuestions"),

    # 机器翻译
    (r"wmt[-_]?(\d{2})",        lambda m: f"WMT{m.group(1)}"),
    (r"\bbluert\b",             "BLEU-RT"),

    # 对话 / 摘要
    (r"\bcnn[-_]?dailymail\b",  "CNN/DailyMail"),
    (r"\bxsum\b",               "XSum"),

    (r"^(?:Δ|delta)[-_]?cos(?:ine)?$", "Delta Cosine"),

    # 医疗
    (r"\bmimic[-_]?iii\b",      "MIMIC-III"),
    (r"\bi2b2\b",               "i2b2"),

    # 通用兜底（保留大写后原文）
]


def _normalize_single_dataset(raw: str) -> str:
    """
    对单个数据集名称做规则匹配。
    本函数不处理逗号/分号分隔的多数据集字符串，请先拆分再调用。
    """
    s = raw.strip()
    # 先清洗 LaTeX 残留
    s = _clean_latex(s)
    # 无意义占位符 → 返回空
    if s.lower() in _MEANINGLESS_DATASETS:
        return ""
    if not s:
        return ""
    for pattern, replacement in _DATASET_RULES:
        if callable(replacement):
            m = re.search(pattern, s, re.IGNORECASE)
            if m:
                return replacement(m)
        else:
            if re.search(pattern, s, re.IGNORECASE):
                return replacement
    # 无匹配：全大写原文保持，否则 Title Case
    return s.upper() if s.isupper() else s.title()


# 无意义数据集名（占位符），标准化后返回空字符串
_MEANINGLESS_DATASETS = {
    "n/a", "n.a.", "n.a", "na", "none", "unknown", "n/a.", "n a",
    "null", "nil", "todo", "tbd", "tba",
}

# 常见分隔符：逗号、分号、斜杠、竖线，可选前后空格
_SPLIT_RE = re.compile(r'\s*[,;/|]\s*')


def _clean_latex(text: str) -> str:
    """移除 LaTeX 命令和括号残留。"""
    # 先去掉花括号
    text = text.replace('{', '').replace('}', '')
    # \command → 保留命令名（去掉反斜杠），如 \enron → enron
    text = re.sub(r'\\([a-zA-Z]+)', r'\1', text)
    # 去掉多余空格
    text = re.sub(r'\s+', ' ', text).strip()
    return text


def normalize_dataset(raw: str) -> str:
    """
    将原始数据集字段标准化为逗号分隔的标准名称列表字符串。

    支持原始字段包含多个数据集（如 "SST2, MIND, AGNews"），
    会拆分后分别标准化，再拼接回来，例如：
        "SST2, MIND, AGNews, Enron Spam"
        → "SST-2, MIND, AGNews, Enron"

    下游比较时请调用 dataset_norm_set() 做集合交集匹配。
    """
    # 整体检测是否为无意义占位符
    if raw.strip().lower() in _MEANINGLESS_DATASETS:
        return ""
    parts = _SPLIT_RE.split(raw.strip())
    seen: list[str] = []
    seen_set: set[str] = set()
    for part in parts:
        part = part.strip()
        if not part:
            continue
        normed = _normalize_single_dataset(part)
        if normed and normed not in seen_set:  # 去重，跳过空串
            seen_set.add(normed)
            seen.append(normed)
    return ", ".join(seen) if seen else ""


def dataset_norm_set(dataset_norm: str) -> set:
    """
    将 dataset_norm 字段（逗号分隔字符串）解析为规范化的 token 集合，
    用于 step3 的集合交集匹配。

    规范化 token：大写 + 去掉空格/连字符/下划线，例如：
        "SST-2"  → "SST2"
        "Enron"  → "ENRON"
    """
    if not dataset_norm:
        return set()

    tokens = set()
    for part in dataset_norm.split(","):
        t = part.strip().upper().replace(" ", "").replace("-", "").replace("_", "")
        if t:
            tokens.add(t)
    return tokens


# ── 指标键名标准化映射 ────────────────────────────────────────
# 格式：正则模式（全词，忽略大小写） → 标准键名

_METRIC_RULES: List[tuple] = [
    # 准确率
    (r"^acc(?:uracy)?$",                    "Accuracy"),
    (r"^top[-_]?1[-_]?acc(?:uracy)?$",     "Top-1 Accuracy"),
    (r"^top[-_]?5[-_]?acc(?:uracy)?$",     "Top-5 Accuracy"),
    (r"^macro[-_]?acc(?:uracy)?$",         "Macro Accuracy"),

    # F1
    (r"^f[-_]?1(?:[-_]score)?$",           "F1-Score"),
    (r"^macro[-_]?f[-_]?1$",              "Macro F1"),
    (r"^micro[-_]?f[-_]?1$",              "Micro F1"),
    (r"^weighted[-_]?f[-_]?1$",           "Weighted F1"),

    # Precision / Recall
    (r"^prec(?:ision)?$",                   "Precision"),
    (r"^rec(?:all)?$",                      "Recall"),
    (r"^macro[-_]?prec(?:ision)?$",        "Macro Precision"),
    (r"^macro[-_]?rec(?:all)?$",           "Macro Recall"),

    # AUC / ROC
    (r"^auc(?:[-_]roc)?$",                 "AUC-ROC"),
    (r"^roc[-_]?auc$",                     "AUC-ROC"),
    (r"^auc[-_]?pr$",                      "AUC-PR"),

    # 文本生成
    (r"^bleu(?:[-_]?(\d+))?$",             lambda m: f"BLEU-{m.group(1)}" if m.group(1) else "BLEU"),
    (r"^rouge[-_]?([12l])?$",              lambda m: f"ROUGE-{(m.group(1) or '').upper()}" if m.group(1) else "ROUGE"),
    (r"^meteor$",                          "METEOR"),
    (r"^bert[-_]?score$",                  "BERTScore"),

    # 节点分类（图）
    (r"^node[-_]?acc(?:uracy)?$",          "Node Accuracy"),
    (r"^link[-_]?pred(?:iction)?$",        "Link Prediction"),

    # 损失 / 困惑度
    (r"^(?:test[-_]?)?loss$",              "Loss"),
    (r"^(?:test[-_]?)?perpl(?:exity)?$",   "Perplexity"),

    # 鲁棒性
    (r"^(?:attack[-_]?)?asr$",             "ASR"),  # Attack Success Rate
    (r"^ca(?:lean[-_]?acc(?:uracy)?)?$",   "Clean Accuracy"),
    (r"^ra(?:(?:bust[-_]?)?acc(?:uracy)?)?$", "Robust Accuracy"),

    # 通用 mAP / AP
    (r"^m?ap(?:[@\d.]*)?$",               "mAP"),
    (r"^ap(?:[@\d.]*)?$",                 "AP"),
]


def normalize_metric_key(raw_key: str) -> str:
    """将原始指标键名映射为标准键名。"""
    k = raw_key.strip()
    for pattern, replacement in _METRIC_RULES:
        if callable(replacement):
            m = re.match(pattern, k, re.IGNORECASE)
            if m:
                return replacement(m)
        else:
            if re.match(pattern, k, re.IGNORECASE):
                return replacement
    # 无匹配：首字母大写
    return k[0].upper() + k[1:] if k else k


def normalize_metrics(metrics_raw: Dict[str, float]) -> Dict[str, float]:
    """对整个指标字典进行键名标准化。"""
    result = {}
    for k, v in metrics_raw.items():
        norm_key = normalize_metric_key(k)
        # 如果出现重名（如 Acc 和 Accuracy 同时存在），保留较大值
        if norm_key in result:
            result[norm_key] = max(result[norm_key], float(v))
        else:
            result[norm_key] = float(v)
    return result


def normalize_method(raw_method: str) -> str:
    """
    清洗方法名字段中的 LaTeX 残留。
    如 \\ourattack → ourattack，{\\espew} → espew。
    """
    if not raw_method or raw_method.strip().lower() == "multiple":
        return raw_method.strip() if raw_method else ""
    cleaned = _clean_latex(raw_method.strip())
    return cleaned if cleaned else raw_method.strip()


# ── 主流程 ──────────────────────────────────────────────────

def run_normalization():
    """读取所有卡片 → 重新标准化 → 写回数据库（每次全量运行，确保最新规则生效）。"""
    db.init_db()

    cards = db.get_all_cards()
    print(f"  全量标准化，共 {len(cards)} 张卡片")

    if not cards:
        print("  ⚠️  数据库中暂无卡片，请先运行 step1_extract.py 加载论文")
        return

    changed = 0
    for card in cards:
        d_norm = normalize_dataset(card.dataset_raw)
        m_norm = normalize_metrics(card.metrics_raw)
        method_clean = normalize_method(card.method)

        db.update_normalization(card.card_id, d_norm, m_norm)
        if method_clean and method_clean != card.method:
            db.update_method(card.card_id, method_clean)
        changed += 1

        # 只在有变化时打印
        d_changed = d_norm != card.dataset_raw
        m_changed = list(m_norm.keys()) != list(card.metrics_raw.keys())
        if d_changed or m_changed or (method_clean and method_clean != card.method):
            print(f"\n  卡片: {card.card_id}")
            if d_changed:
                # 展示拆分后每个子数据集的映射
                raw_parts  = [p.strip() for p in _SPLIT_RE.split(card.dataset_raw.strip()) if p.strip()]
                norm_parts = [p.strip() for p in d_norm.split(",") if p.strip()]
                if len(raw_parts) > 1:
                    print(f"    数据集 (多值): {card.dataset_raw!r}")
                    for rp, np_ in zip(raw_parts, norm_parts):
                        mark = "→" if rp != np_ else " "
                        print(f"      {mark} {rp!r:<30} → {np_!r}")
                else:
                    print(f"    数据集: {card.dataset_raw!r}  →  {d_norm!r}")
            if m_changed:
                old_keys = list(card.metrics_raw.keys())
                new_keys = list(m_norm.keys())
                for o, n in zip(old_keys, new_keys):
                    if o != n:
                        print(f"    指标键: {o!r}  →  {n!r}")
            if method_clean and method_clean != card.method:
                print(f"    方法名: {card.method!r}  →  {method_clean!r}")

    # ── 去重 ──────────────────────────────────────────
    # 对每篇论文去重
    from collections import Counter as _Counter
    paper_ids = set(c.paper_id for c in cards)
    total_dup = 0
    for pid in paper_ids:
        removed = db.deduplicate_cards(pid)
        if removed > 0:
            total_dup += removed
            print(f"  🧹 [{pid}] 去重: 删除 {removed} 张重复卡片")
    if total_dup > 0:
        print(f"  ℹ️  共删除 {total_dup} 张重复卡片")

    print(f"\n  ✅ 标准化完成，共更新 {changed} 张卡片")


def cmd_show_stats():
    """打印标准化统计信息。"""
    db.init_db()
    all_cards  = db.get_all_cards()
    normalized = [c for c in all_cards if c.dataset_norm]

    print(f"\n{'=' * 70}")
    print("📊 标准化统计")
    print(f"{'=' * 70}")
    print(f"  总卡片数       : {len(all_cards)}")
    print(f"  已标准化       : {len(normalized)}")
    print(f"  未标准化       : {len(all_cards) - len(normalized)}")

    # 按标准化数据集名统计
    if normalized:
        from collections import Counter
        ds_counter = Counter(c.dataset_norm for c in normalized)
        print(f"\n  数据集分布（标准化后）:")
        for ds, cnt in ds_counter.most_common(20):
            print(f"    {ds:<30} {cnt} 张")


# ── CLI 入口 ────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="step2_normalize — 标准化数据库中的卡片字段"
    )
    parser.add_argument("--show", action="store_true", help="查看标准化统计信息")
    args = parser.parse_args()

    if args.show:
        cmd_show_stats()
    else:
        print(f"\n{'=' * 70}")
        print("🔧 step2_normalize — 标准化卡片字段（全量）")
        print(f"{'=' * 70}")
        run_normalization()


if __name__ == "__main__":
    main()
