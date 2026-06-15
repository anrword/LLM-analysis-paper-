#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
step_rank.py — 多论文综合对比与排名
================================================================

功能：
    接受 N 篇论文的 arXiv ID，两两枚举所有论文对，
    复用 step3 的匹配逻辑找到可比表格对，调用 LLM 逐对打分，
    最后汇总积分并给出带置信度的论文排名。

用法：
    python step_rank.py 2310.12345 2401.67890 2312.11111
    python step_rank.py                          # 交互模式（从数据库选择）
    python step_rank.py --top 5                  # 只取数据库前5篇
    python step_rank.py --no-fincxsal               # 跳过最终 LLM 总结

积分规则：
    每对可比表格，LLM 输出 winner + confidence：
        High   win → 胜者 +3 分，败者 +0 分
        Medium win → 胜者 +2 分，败者 +0 分
        Low    win → 胜者 +1 分，败者 +0 分
        Tie        → 双方各 +1 分
    confidence 越高、指标数越多，该局权重越大。
    最终得分 = 加权积分 / 参与对比次数（归一化），产出 [0,1] 综合评分。

架构：
    ┌─────────────────────────────────────────────────────────┐
    │ Phase 1  从数据库加载 N 篇论文的所有卡片                 │
    ├─────────────────────────────────────────────────────────┤
    │ Phase 2  两两枚举 C(N,2) 对论文                          │
    │          → 复用 step3 匹配逻辑找到可比表格对             │
    │          → LLM 逐对打分（winner + confidence）           │
    ├─────────────────────────────────────────────────────────┤
    │ Phase 3  汇总积分矩阵 → 归一化评分 → 初步排名            │
    ├─────────────────────────────────────────────────────────┤
    │ Phase 4  LLM 综合所有证据 → 最终排名 + 分析报告          │
    └─────────────────────────────────────────────────────────┘
"""

import sys
import re
import argparse
import itertools
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional, Set

import numpy as np

import db
import llm_client as llm
from models import TableCard, PaperCard
from config import (
    LLM_MAX_TOKENS_COMPARE, LLM_TIMEOUT_COMPARE,
    LLM_MAX_TOKENS_EXTRACT, LLM_TIMEOUT_EXTRACT,
)

# ── sentence-transformers（可选）──────────────────────────────

try:
    from sentence_transformers import SentenceTransformer
    _USE_ST = False
    #找机会恢复
except ImportError:
    _USE_ST = False

_st_model = None


def _get_model():
    global _st_model
    if _st_model is None and _USE_ST:
        from config import EMBEDDING_MODEL
        print(f"  [向量化] 加载 {EMBEDDING_MODEL}...")
        _st_model = SentenceTransformer(EMBEDDING_MODEL)
        print("  [向量化] ✓")
    return _st_model


def encode(text: str) -> np.ndarray:
    m = _get_model()
    if m:
        return m.encode(text, convert_to_numpy=True)
    return np.random.randn(384).astype(np.float32)


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


# ──────────────────────────────────────────────────────────────
# 数据结构
# ──────────────────────────────────────────────────────────────

# 置信度 → 基础分值映射
_CONF_SCORE = {"High": 3.0, "Medium": 2.0, "Low": 1.0}
# 置信度 → 权重映射（用于归一化时区分可信度）
_CONF_WEIGHT = {"High": 1.0, "Medium": 0.67, "Low": 0.33}


@dataclass
class TableMatchResult:
    """单对表格的 LLM 对比结果。"""
    paper_id_a: str
    paper_id_b: str
    card_a: TableCard
    card_b: TableCard
    dataset: str                # 命中的数据集名
    shared_metrics: List[str]   # 共同指标键
    sim: float                  # 向量余弦相似度

    winner: str                 # "A" / "B" / "Tie"
    confidence: str             # "High" / "Medium" / "Low"
    confidence_reason: str
    summary: str
    metric_comparison: Dict     # {metric: {value_a, value_b, difference, winner}}
    analysis: str
    is_fallback: bool = False
    is_comparable: bool = True  # LLM 判断为真正可比

    # 质量加权因子
    coverage_factor: float = 1.0         # 数据集覆盖度 [0,1]
    metric_commonality_factor: float = 1.0  # 指标常见性 [0,1]


@dataclass
class PaperScore:
    """论文的综合积分。"""
    paper_id: str
    title: str

    raw_points: float = 0.0
    max_points: float = 0.0
    match_count: int = 0        # 真正可比的对数（comparable=true）
    skipped_count: int = 0      # 被拒绝的不可比对
    win: int = 0
    lose: int = 0
    tie: int = 0
    high_conf_wins: int = 0
    dataset_coverage: float = 0.0
    total_datasets: Set[str] = field(default_factory=set)
    compared_datasets: Set[str] = field(default_factory=set)
    # 按数据集归一化
    per_dataset_points: Dict[str, float] = field(default_factory=dict)
    per_dataset_count: Dict[str, int] = field(default_factory=dict)

    @property
    def score(self) -> float:
        """按数据集归一化的综合评分 [0, 1]。
        每个数据集贡献相等：先算该数据集的得分率，再取所有数据集均值。
        """
        if not self.per_dataset_points:
            return self.raw_points / self.max_points if self.max_points > 0 else 0.0
        ds_scores = []
        for ds, pts in self.per_dataset_points.items():
            cnt = self.per_dataset_count.get(ds, 1)
            ds_scores.append(pts / cnt)
        return sum(ds_scores) / len(ds_scores) if ds_scores else 0.0

    @property
    def win_rate(self) -> float:
        total = self.win + self.lose + self.tie
        return self.win / total if total > 0 else 0.0


# ──────────────────────────────────────────────────────────────
# Phase 2 — 匹配逻辑（复用 step3）
# ──────────────────────────────────────────────────────────────

# 常见指标集（用于评估指标代表性）
_COMMON_METRICS = {
    "Accuracy", "F1-Score", "F1", "Precision", "Recall",
    "BLEU", "ROUGE", "ROUGE-1", "ROUGE-2", "ROUGE-L",
    "AUC", "AUC-ROC", "Loss", "Perplexity",
    "MSE", "RMSE", "MAE", "R²", "Pearson",
    "ARI", "NMI", "Silhouette Score",
    "Exact Match", "EM", "TSS", "AER",
}


def _compute_quality_factors(
    ca: TableCard, cb: TableCard,
    shared_metrics: List[str],
    common_ds: Set[str],
) -> Tuple[float, float]:
    """计算数据集覆盖度和指标常见性因子，均 ∈ [0, 1]。"""
    # ── 数据集覆盖度因子 ──
    # 比较双方各自有多少数据集，共同覆盖了多少
    ds_a = _ds_token_set(ca)
    ds_b = _ds_token_set(cb)
    max_ds = max(len(ds_a), len(ds_b))
    if max_ds == 0:
        coverage = 1.0
    else:
        coverage = len(common_ds) / max_ds

    # ── 指标常见性因子 ──
    # 共同指标中常见指标的比例
    if not shared_metrics:
        commonality = 1.0
    else:
        common_count = sum(1 for m in shared_metrics if m in _COMMON_METRICS)
        commonality = (common_count / len(shared_metrics)) if shared_metrics else 1.0
        # 平滑：避免全是非常见指标时权重为 0
        commonality = 0.3 + 0.7 * commonality

    return coverage, commonality

def _ds_token_set(card: TableCard) -> Set[str]:
    raw = (card.dataset_norm or card.dataset_raw or "").strip()
    tokens = set()
    for part in re.split(r"\s*[,;/|]\s*", raw):
        t = part.strip().upper().replace(" ", "").replace("-", "").replace("_", "")
        # 过滤无意义 token：单字母（N/A 拆分产物）、空串
        if t and len(t) > 1:
            tokens.add(t)
    return tokens


def _pick_display_ds(ca: TableCard, cb: TableCard, common: Set[str]) -> str:
    for ds_str in (ca.dataset_norm or ca.dataset_raw,
                   cb.dataset_norm or cb.dataset_raw):
        for part in re.split(r"\s*[,;/|]\s*", ds_str or ""):
            tok = part.strip().upper().replace(" ", "").replace("-", "").replace("_", "")
            if tok in common:
                return part.strip()
    return ", ".join(sorted(common))


def find_comparable_pairs(
    paper_a: PaperCard,
    paper_b: PaperCard,
) -> List[Tuple[TableCard, TableCard, float, List[str], str]]:
    """
    返回 (ca, cb, sim, shared_metrics, display_dataset) 五元组，
    逻辑与 step3_compare.find_comparable_pairs 完全一致。
    """
    # 无意义数据集占位符
    _meaningless = {"n/a", "n.a.", "n.a", "na", "none", "unknown", "null",
                    "nil", "todo", "tbd", "tba", ""}

    all_cards = paper_a.table_cards + paper_b.table_cards
    for card in all_cards:
        if card.vector is None:
            card.vector = encode(card.get_search_text())

    pairs = []
    for ca in paper_a.table_cards:
        # 跳过无意义数据集的卡片
        if (ca.dataset_norm or ca.dataset_raw or "").strip().lower() in _meaningless:
            continue
        for cb in paper_b.table_cards:
            if (cb.dataset_norm or cb.dataset_raw or "").strip().lower() in _meaningless:
                continue
            ds_a = _ds_token_set(ca)
            ds_b = _ds_token_set(cb)
            common_ds = ds_a & ds_b
            if not common_ds:
                continue

            keys_a = set((ca.metrics_norm or ca.metrics_raw).keys())
            keys_b = set((cb.metrics_norm or cb.metrics_raw).keys())
            shared = sorted(keys_a & keys_b)
            if not shared:
                continue

            sim = cosine_sim(ca.vector, cb.vector)
            mds = _pick_display_ds(ca, cb, common_ds)
            pairs.append((ca, cb, sim, shared, mds))

    # 按共享指标数量降序排序（指标多的优先）
    pairs.sort(key=lambda x: len(x[3]), reverse=True)

    # 同一数据集 + 同一指标组合只保留一对，避免同质表重复对比
    MAX_PAIRS_PER_DATASET = 3
    seen_ds = {}
    seen_metrics = set()
    filtered = []
    for p in pairs:
        ds = p[4]
        metrics_key = (ds, tuple(sorted(p[3])))  # (dataset, shared_metrics)
        if metrics_key in seen_metrics:
            continue  # 同数据集同指标组合已有一对，跳过
        cnt = seen_ds.get(ds, 0)
        if cnt < MAX_PAIRS_PER_DATASET:
            filtered.append(p)
            seen_ds[ds] = cnt + 1
            seen_metrics.add(metrics_key)
    return filtered


# ──────────────────────────────────────────────────────────────
# 两篇论文对比（锚定式，仅供 web 一键对比使用）
# ──────────────────────────────────────────────────────────────

def compare_two_papers(
    paper_a: PaperCard,
    paper_b: PaperCard,
    skip_existing: bool = True,
) -> List[TableMatchResult]:
    """
    对比两篇论文，返回所有可比表格对的 LLM 结果。
    skip_existing=True 时，跳过数据库中已有结果的对。
    """
    import db as _db
    matched = find_comparable_pairs(paper_a, paper_b)

    results = []
    for m_idx, (ca, cb, sim, shared, mds) in enumerate(matched, 1):
        # 语义级复用：同论文对 + 同数据集 + 同指标组合 已有结果就跳过
        if skip_existing:
            if _db.check_pairwise_exists(
                paper_a.paper_id, paper_b.paper_id, mds, shared
            ):
                print(f"  │  {m_idx}/{len(matched)} ⏭️  复用已有结果: {mds} | {','.join(shared[:3])}")
                continue

        # 质量因子
        ds_a = _ds_token_set(ca)
        ds_b = _ds_token_set(cb)
        common_ds = ds_a & ds_b
        cov, comm = _compute_quality_factors(ca, cb, shared, common_ds)

        result_raw = llm_compare_pair(ca, cb, shared, mds)
        is_fb = result_raw.pop("_is_fallback", False)

        result = TableMatchResult(
            paper_id_a=paper_a.paper_id,
            paper_id_b=paper_b.paper_id,
            card_a=ca, card_b=cb,
            dataset=mds,
            shared_metrics=shared,
            sim=sim,
            winner=result_raw.get("winner", "Tie"),
            confidence=result_raw.get("confidence", "Low"),
            confidence_reason=result_raw.get("confidence_reason", ""),
            summary=result_raw.get("summary", ""),
            metric_comparison=result_raw.get("metric_comparison", {}),
            analysis=result_raw.get("analysis", ""),
            is_fallback=is_fb,
            is_comparable=result_raw.get("comparable", True),
            coverage_factor=cov,
            metric_commonality_factor=comm,
        )
        results.append(result)
        print_match_result(result, m_idx, len(matched))

    return results


# ──────────────────────────────────────────────────────────────
# Phase 2 — LLM 单对表格对比
# ──────────────────────────────────────────────────────────────

_PAIR_PROMPT = """\
你是学术论文实验结果对比专家，请对比下面两张表格并给出客观评价所有结论必须基于表格内的精确数字与显式实验条件，禁止依赖作者的主观描述、写作风格或模型内部知识进行推断。。

════════════════════════════════════════════════════
【表格 A】来自论文 {paper_a}
════════════════════════════════════════════════════
表格标题 : {caption_a}
数据集   : {dataset_a}
方法     : {method_a}
实验条件 : {conditions_a}

完整 LaTeX 表格:
{table_a}

════════════════════════════════════════════════════
【表格 B】来自论文 {paper_b}
════════════════════════════════════════════════════
表格标题 : {caption_b}
数据集   : {dataset_b}
方法     : {method_b}
实验条件 : {conditions_b}

完整 LaTeX 表格:
{table_b}

════════════════════════════════════════════════════
共同指标: {shared_metrics}

请从两张表中找到 {method_a} 和 {method_b} 的数据，对两个表格中可比较的性能指标进行逐项对比，明确指出哪篇论文在哪些任务或数据集上表现更优,对比后输出 JSON：

```json
{{
  "comparable": true,
  "winner": "A",
  "confidence": "High",
  "confidence_reason": "",
  "summary": "",
  "metric_comparison": {{
    "指标名": {{
      "value_a": 0,
      "value_b": 0,
      "difference": 0,
      "winner": "A"
    }}
  }},
  "analysis": ""
}}
```

comparable: 两张表完全不可比才填 false。winner: A/B/Tie。confidence: High/Medium/Low。数值不带百分号、不带 ±，只取均值。
\
"""


def llm_compare_pair(
    ca: TableCard, cb: TableCard,
    shared_metrics: List[str],
    display_ds: str,
) -> Dict:
    """调用 LLM 对比单对表格，返回结果字典。"""

    prompt = _PAIR_PROMPT.format(
        paper_a=ca.paper_id,
        caption_a=ca.table_caption,
        dataset_a=ca.dataset_norm or ca.dataset_raw,
        method_a=ca.method,
        conditions_a=ca.conditions,
        table_a=ca.table_content[:3000],

        paper_b=cb.paper_id,
        caption_b=cb.table_caption,
        dataset_b=cb.dataset_norm or cb.dataset_raw,
        method_b=cb.method,
        conditions_b=cb.conditions,
        table_b=cb.table_content[:3000],

        dataset=display_ds,
        shared_metrics=", ".join(shared_metrics),
    )

    raw = llm.call_llm(prompt, max_tokens=LLM_MAX_TOKENS_COMPARE,
                       timeout=LLM_TIMEOUT_COMPARE)
    if not raw:
        return _fallback_compare(ca, cb, shared_metrics)

    data = llm.parse_json_response(raw)
    if not data:
        return _fallback_compare(ca, cb, shared_metrics)

    # 如果 LLM 判断不可比，强制为 Tie + Low 置信度
    if not data.get("comparable", True):
        data["winner"] = "Tie"
        data["confidence"] = "Low"
    return data


def _fallback_compare(ca: TableCard, cb: TableCard, shared: List[str]) -> Dict:
    """LLM 失败时的数值兜底。"""
    ma = ca.metrics_norm or ca.metrics_raw
    mb = cb.metrics_norm or cb.metrics_raw
    delta = sum(float(ma.get(k, 0)) - float(mb.get(k, 0)) for k in shared)
    winner = "A" if delta > 0.01 else ("B" if delta < -0.01 else "Tie")
    return {
        "winner": winner,
        "confidence": "Low",
        "confidence_reason": "LLM 调用失败，使用指标数值差兜底",
        "summary": f"[兜底] {winner} 累计差值 {abs(delta):.3f}",
        "metric_comparison": {},
        "analysis": "LLM 失败，无详细分析",
        "comparable": True,
        "_is_fallback": True,
    }


# ──────────────────────────────────────────────────────────────
# Phase 3 — 积分汇总
# ──────────────────────────────────────────────────────────────

def accumulate_score(
    scores: Dict[str, PaperScore],
    result: TableMatchResult,
):
    """将单对表格的结果计入双方积分。不可比对直接跳过。"""
    sa = scores[result.paper_id_a]
    sb = scores[result.paper_id_b]

    # 追踪数据集覆盖
    sa.compared_datasets.add(result.dataset)
    sb.compared_datasets.add(result.dataset)

    # 不可比对 → 不计分，只记录跳过
    if not result.is_comparable:
        sa.skipped_count += 1
        sb.skipped_count += 1
        return

    conf = result.confidence
    conf_weight = _CONF_WEIGHT.get(conf, 0.33)
    max_pts = _CONF_SCORE.get(conf, 1.0)

    # 置信度权重 → 该局得分
    quality_mult = result.coverage_factor * result.metric_commonality_factor
    effective_max = max_pts * quality_mult

    sa.match_count += 1
    sb.match_count += 1
    sa.max_points += effective_max
    sb.max_points += effective_max

    # 按数据集追踪
    ds = result.dataset
    sa.per_dataset_count[ds] = sa.per_dataset_count.get(ds, 0) + 1
    sb.per_dataset_count[ds] = sb.per_dataset_count.get(ds, 0) + 1

    if result.winner == "A":
        sa.raw_points += effective_max
        sa.per_dataset_points[ds] = sa.per_dataset_points.get(ds, 0.0) + effective_max
        sa.win += 1
        sb.lose += 1
        if conf == "High":
            sa.high_conf_wins += 1
    elif result.winner == "B":
        sb.raw_points += effective_max
        sb.per_dataset_points[ds] = sb.per_dataset_points.get(ds, 0.0) + effective_max
        sb.win += 1
        sa.lose += 1
        if conf == "High":
            sb.high_conf_wins += 1
    else:  # Tie
        half = effective_max * 0.5
        sa.raw_points += half
        sb.raw_points += half
        sa.per_dataset_points[ds] = sa.per_dataset_points.get(ds, 0.0) + half
        sb.per_dataset_points[ds] = sb.per_dataset_points.get(ds, 0.0) + half
        sa.tie += 1
        sb.tie += 1


# ──────────────────────────────────────────────────────────────
# Phase 4 — LLM 最终综合排名
# ──────────────────────────────────────────────────────────────

_FINAL_RANK_PROMPT = """\
你是学术论文综合评估专家。

以下是 {n} 篇论文的两两表格对比结果，请综合所有证据给出最终排名。

════════════════════════════
【论文列表】
{paper_list}

════════════════════════════
【积分统计】
{score_table}

════════════════════════════
【两两对比详情摘要】
{pair_summaries}

════════════════════════════
输出 JSON：

```json
{{
  "ranking": [
    {{
      "rank": 0,
      "paper_id": "",
      "score": 0,
      "confidence": "",
      "strengths": "",
      "weaknesses": "",
      "verdict": ""
    }}
  ],
  "analysis": ""
}}
```

score 在 0~1 之间，ranking 按 score 降序。无可比表格时 analysis 中说明。
\
"""


def llm_final_ranking(
    papers: List[PaperCard],
    scores: Dict[str, PaperScore],
    all_results: List[TableMatchResult],
) -> Optional[Dict]:
    """调用 LLM 给出最终综合排名。"""

    # 论文列表
    paper_list = "\n".join(
        f"  [{p.paper_id}] {p.title[:80]}" for p in papers
    )

    # 积分统计表
    sorted_scores = sorted(scores.values(), key=lambda s: s.score, reverse=True)
    score_rows = []
    for s in sorted_scores:
        score_rows.append(
            f"  [{s.paper_id}] "
            f"得分={s.score:.3f}  "
            f"胜/负/平={s.win}/{s.lose}/{s.tie}  "
            f"高置信胜={s.high_conf_wins}  "
            f"参与={s.match_count}对"
        )
    score_table = "\n".join(score_rows)

    # 对比摘要（每对只取核心信息，避免超长）
    pair_lines = []
    seen_pairs: Set[Tuple[str, str]] = set()
    for r in all_results:
        key = (r.paper_id_a, r.paper_id_b)
        pair_lines.append(
            f"  {r.paper_id_a} vs {r.paper_id_b} | "
            f"数据集:{r.dataset} | "
            f"指标:{','.join(r.shared_metrics[:3])} | "
            f"胜:{r.winner} | 置信:{r.confidence} | {r.summary[:60]}"
        )
    pair_summaries = "\n".join(pair_lines[:40])  # 最多40条避免超token
    if len(all_results) > 40:
        pair_summaries += f"\n  ...（共 {len(all_results)} 对，已截断）"

    prompt = _FINAL_RANK_PROMPT.format(
        n=len(papers),
        paper_list=paper_list,
        score_table=score_table,
        pair_summaries=pair_summaries,
    )

    raw = llm.call_llm(prompt, max_tokens=3000, timeout=180)
    if not raw:
        return None

    return llm.parse_json_response(raw)


# ──────────────────────────────────────────────────────────────
# 打印函数
# ──────────────────────────────────────────────────────────────

def _bar(score: float, width: int = 20) -> str:
    filled = round(score * width)
    return "█" * filled + "░" * (width - filled)


def _conf_tag(c: str) -> str:
    return {"High": "🟢高", "Medium": "🟡中", "Low": "🔴低"}.get(c, c)


def print_phase2_progress(
    idx: int, total: int,
    pa: PaperCard, pb: PaperCard,
    pair_count: int,
):
    print(f"\n  ┌─ 论文对 {idx}/{total} "
          f"[{pa.paper_id}] vs [{pb.paper_id}] "
          f"── {pair_count} 对可比表格")


def print_match_result_simple(i: int, total: int, ds: str, metrics: list, skipped: bool = False):
    tag = "⏭️ 复用" if skipped else "  "
    print(f"  │  {i}/{total} {tag} {ds:<15} "
          f"共同指标:{','.join(metrics[:3]):<30}")


def print_match_result(r: TableMatchResult, i: int, total: int):
    if not r.is_comparable:
        print(f"  │  {i}/{total} ⛔ {r.dataset:<15} "
              f"共同指标:{','.join(r.shared_metrics[:3]):<30} "
              f"不可比 — 跳过，不计分")
        return
    tag = "🏆" if r.winner != "Tie" else "🤝"
    fb  = " [兜底]" if r.is_fallback else ""
    print(f"  │  {i}/{total} {tag} {r.dataset:<15} "
          f"共同指标:{','.join(r.shared_metrics[:3]):<30} "
          f"胜:{r.winner}  置信:{_conf_tag(r.confidence)}{fb}")


def print_score_board(scores: Dict[str, PaperScore]):
    print(f"\n{'═' * 72}")
    print("  📊 Phase 3 — 积分排行榜（初步）")
    print(f"{'═' * 72}")
    print(f"  {'排名':<4} {'ID':>12}  {'综合评分':>8}  {'进度条':<22}  "
          f"{'胜/负/平':>10}  {'高置信胜':>6}  {'比对/跳过':>8}")
    print(f"  {'─' * 72}")

    sorted_s = sorted(scores.values(), key=lambda s: s.score, reverse=True)
    for rank, s in enumerate(sorted_s, 1):
        medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(rank, f"  {rank}.")
        wlt = f"{s.win}/{s.lose}/{s.tie}"
        print(
            f"  {medal:<4} {s.paper_id:>12}  "
            f"{s.score:>8.3f}  "
            f"[{_bar(s.score)}]  "
            f"{wlt:>10}  "
            f"{s.high_conf_wins:>6}  "
            f"{s.match_count:>4}/{s.skipped_count:<4}"
        )
        print(f"         {s.title[:65]}")

    if all(s.match_count == 0 for s in sorted_s):
        print(f"\n  ⚠️  所有论文均无可比表格对，请先运行 step2_normalize.py 标准化字段")


def print_final_ranking(ranking_data: Dict, papers: List[PaperCard]):
    print(f"\n{'═' * 72}")
    print("  🏆 Phase 4 — LLM 最终综合排名")
    print(f"{'═' * 72}")

    reliability = ranking_data.get("reliability", "?")
    print(f"  排名可信度: {_conf_tag(reliability)}  "
          f"— {ranking_data.get('reliability_reason', '')}")

    ranking = ranking_data.get("ranking", [])
    print()
    for item in ranking:
        rank = item.get("rank", "?")
        pid  = item.get("paper_id", "?")
        s    = item.get("overall_score", 0)
        conf = item.get("confidence", "?")
        medal = {1: "🥇", 2: "🥈", 3: "🥉"}.get(rank, f"  #{rank}")

        # 找到论文标题
        title = next((p.title[:60] for p in papers if p.paper_id == pid), pid)

        print(f"  {medal}  [{pid}]")
        print(f"     {title}")
        print(f"     综合评分: {s:.3f}  [{_bar(s)}]  置信: {_conf_tag(conf)}")
        print(f"     优势: {item.get('strengths', '')[:70]}")
        print(f"     劣势: {item.get('weaknesses', '')[:70]}")
        print(f"     结论: {item.get('verdict', '')[:80]}")
        print()

    overall = ranking_data.get("overall_analysis", "")
    if overall:
        print(f"  📝 总体分析:")
        for line in overall.strip().splitlines():
            print(f"     {line}")

    ds_breakdown = ranking_data.get("dataset_breakdown", {})
    if ds_breakdown:
        print(f"\n  📂 分数据集分析:")
        for ds, desc in ds_breakdown.items():
            print(f"     [{ds}] {desc[:80]}")

    print(f"\n{'═' * 72}")


def print_pair_detail(r: TableMatchResult):
    """打印单对表格的完整对比详情。"""
    print(f"\n    {'·' * 66}")
    print(f"    表格A: {r.card_a.table_caption[:60]}")
    print(f"    表格B: {r.card_b.table_caption[:60]}")
    print(f"    数据集: {r.dataset}   共同指标: {', '.join(r.shared_metrics)}")
    print(f"    胜者: {r.winner}  置信度: {_conf_tag(r.confidence)}")
    print(f"    摘要: {r.summary[:80]}")

    mc = r.metric_comparison
    if mc:
        print(f"    指标详情:")
        for metric, data in mc.items():
            va   = data.get("value_a", "?")
            vb   = data.get("value_b", "?")
            diff = data.get("difference", 0)
            w    = data.get("winner", "?")
            try:
                diff_str = f"{float(diff):+.3f}"
            except (TypeError, ValueError):
                diff_str = str(diff)
            print(f"      {metric:<22} A={va}  B={vb}  差={diff_str}  胜={w}")

    if r.analysis:
        print(f"    分析:")
        for line in r.analysis.strip().splitlines()[:6]:
            print(f"      {line}")


# ──────────────────────────────────────────────────────────────
# 主流程
# ──────────────────────────────────────────────────────────────

def run_ranking(
    paper_ids: List[str],
    no_final: bool = False,
    verbose: bool = False,
) -> Optional[Dict]:
    """
    主入口：加载论文 → 两两对比 → 积分排名 → LLM 综合排名。
    返回最终 ranking_data 字典（供外部调用），None 表示失败。
    """
    db.init_db()

    # ── Phase 1: 加载论文 ─────────────────────────────────────
    print(f"\n{'═' * 72}")
    print("  📥 Phase 1 — 从数据库加载论文")
    print(f"{'═' * 72}")

    papers: List[PaperCard] = []
    for pid in paper_ids:
        p = db.get_paper(pid)
        if not p:
            print(f"  ❌ 未找到 {pid}，请先运行 step1_extract.py")
            continue
        if not p.table_cards:
            print(f"  ⚠️  [{pid}] 无表格卡片，跳过")
            continue
        _meaningless = {"n/a", "n.a.", "n.a", "na", "none", "unknown", "null",
                        "nil", "todo", "tbd", "tba", ""}
        no_norm = sum(1 for c in p.table_cards
                      if not c.dataset_norm
                      and (c.dataset_raw or "").strip().lower() not in _meaningless)
        if no_norm > 0:
            print(f"  ⚠️  [{pid}] 有 {no_norm} 张卡片未标准化，建议先运行 step2_normalize.py")
        papers.append(p)
        print(f"  ✓  [{pid}] {p.title[:60]}  ({len(p.table_cards)} 张卡片)")

    if len(papers) < 2:
        print("\n❌ 至少需要 2 篇有效论文")
        return None

    # 初始化积分板
    scores: Dict[str, PaperScore] = {
        p.paper_id: PaperScore(paper_id=p.paper_id, title=p.title)
        for p in papers
    }

    # ── Phase 2: 两两对比 ────────────────────────────────────
    all_results: List[TableMatchResult] = []
    paper_pairs = list(itertools.combinations(papers, 2))
    total_pairs = len(paper_pairs)

    print(f"\n{'═' * 72}")
    print(f"  ⚖️  Phase 2 — 两两对比（共 {total_pairs} 对论文）")
    print(f"{'═' * 72}")

    if not _USE_ST:
        print("  ⚠️  sentence-transformers 未安装，向量匹配使用随机向量")

    for pair_idx, (pa, pb) in enumerate(paper_pairs, 1):
        # 找可比表格对
        matched = find_comparable_pairs(pa, pb)
        print_phase2_progress(pair_idx, total_pairs, pa, pb, len(matched))

        if not matched:
            print(f"  │  ⚠️  无可比表格对（数据集/指标不重叠），跳过")
            continue

        # 逐对 LLM 评分
        for m_idx, (ca, cb, sim, shared, mds) in enumerate(matched, 1):
            # 语义复用：已有结果就跳过
            if db.check_pairwise_exists(pa.paper_id, pb.paper_id, mds, shared):
                print_match_result_simple(m_idx, len(matched), mds, shared, skipped=True)
                continue

            ds_a = _ds_token_set(ca)
            ds_b = _ds_token_set(cb)
            common_ds = ds_a & ds_b
            cov, comm = _compute_quality_factors(ca, cb, shared, common_ds)

            result_raw = llm_compare_pair(ca, cb, shared, mds)
            is_fb = result_raw.pop("_is_fallback", False)

            result = TableMatchResult(
                paper_id_a=pa.paper_id,
                paper_id_b=pb.paper_id,
                card_a=ca,
                card_b=cb,
                dataset=mds,
                shared_metrics=shared,
                sim=sim,
                winner=result_raw.get("winner", "Tie"),
                confidence=result_raw.get("confidence", "Low"),
                confidence_reason=result_raw.get("confidence_reason", ""),
                summary=result_raw.get("summary", ""),
                metric_comparison=result_raw.get("metric_comparison", {}),
                analysis=result_raw.get("analysis", ""),
                is_fallback=is_fb,
                is_comparable=result_raw.get("comparable", True),
                coverage_factor=cov,
                metric_commonality_factor=comm,
            )

            all_results.append(result)
            accumulate_score(scores, result)
            print_match_result(result, m_idx, len(matched))

            if verbose:
                print_pair_detail(result)

        print(f"  └─ 完成")

    # ── 计算各论文数据集覆盖度 ──────────────────────────────
    for s in scores.values():
        if paper := next((p for p in papers if p.paper_id == s.paper_id), None):
            s.total_datasets = set()
            for c in paper.table_cards:
                s.total_datasets |= _ds_token_set(c)
            total = len(s.total_datasets)
            if total > 0:
                s.dataset_coverage = len(s.compared_datasets & s.total_datasets) / total

    # ── 持久化：创建 run 并写入 pairwise + scores ──────────────
    run_id = db.create_comparison_run(
        paper_ids=paper_ids,
        total_pairs=len(all_results),
        has_final=False,
    )
    for r in all_results:
        db.save_pairwise_result(run_id, r)
    for s in scores.values():
        db.save_paper_score(run_id, s)

    # ── Phase 3: 初步排名 ────────────────────────────────────
    print_score_board(scores)

    if not all_results:
        print("\n⚠️  没有任何可比表格对，无法排名")
        print("   建议：运行 step2_normalize.py，或使用 step3_match_debug.py 诊断")
        return None

    # ── Phase 4: LLM 综合排名 ────────────────────────────────
    if no_final:
        print(f"\n{'═' * 72}")
        print("  ⏭️  已跳过 Phase 4（--no-final）")
        return None

    print(f"\n{'═' * 72}")
    print("  🤖 Phase 4 — LLM 综合排名分析（可能需要 30-60 秒）")
    print(f"{'═' * 72}")

    ranking_data = llm_final_ranking(papers, scores, all_results)
    if ranking_data:
        print_final_ranking(ranking_data, papers)
        db.save_final_ranking(run_id, ranking_data)
        return ranking_data
    else:
        print("  ⚠️  LLM 综合排名失败，仅展示积分结果")
        db.update_run_final(run_id)  # 仍标记 has_final（方便查询）
        return None


# ──────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────

def _extract_id(raw: str) -> str:
    """从 URL 或纯 ID 字符串提取 arXiv ID。"""
    m = re.search(r"(\d{4}\.\d{4,5})", raw)
    return m.group(1) if m else raw.strip()


def main():
    parser = argparse.ArgumentParser(
        description="step_rank — 多论文综合对比排名",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python step_rank.py 2310.12345 2401.67890 2312.11111
  python step_rank.py 2310.12345 2401.67890 --verbose
  python step_rank.py --top 5
  python step_rank.py --no-final 2310.12345 2401.67890
        """
    )
    parser.add_argument("paper_ids", nargs="*",
                        help="arXiv ID（2个或以上）")
    parser.add_argument("--top", type=int, metavar="N",
                        help="从数据库中取最近加载的 N 篇论文参与排名")
    parser.add_argument("--no-final", action="store_true",
                        help="跳过 Phase 4 的 LLM 综合排名（只看积分榜）")
    parser.add_argument("--verbose", "-v", action="store_true",
                        help="打印每对表格的详细对比结果")
    args = parser.parse_args()

    db.init_db()

    # ── 确定参与论文列表 ──────────────────────────────────────
    if args.top:
        all_papers = db.list_papers()
        ids = [p["paper_id"] for p in all_papers[:args.top]]
        if len(ids) < 2:
            print(f"❌ 数据库中只有 {len(ids)} 篇论文，需要至少 2 篇")
            sys.exit(1)
        print(f"  [--top {args.top}] 选取: {ids}")

    elif args.paper_ids:
        ids = [_extract_id(x) for x in args.paper_ids]

    else:
        # 交互模式
        all_papers = db.list_papers()
        if not all_papers:
            print("❌ 数据库为空，请先运行 step1_extract.py")
            sys.exit(1)

        print(f"\n{'═' * 72}")
        print(f"  📚 已存储论文（共 {len(all_papers)} 篇）")
        print(f"{'═' * 72}")
        for i, p in enumerate(all_papers, 1):
            print(f"  {i:3d}. [{p['paper_id']}]  {(p['title'] or '')[:55]}")
            print(f"        卡片: {p['card_count']}  加载: {p['loaded_at'][:10]}")

        print()
        raw = input("请输入要参与排名的论文 ID（空格或逗号分隔，留空则全选）: ").strip()
        if raw:
            ids = [_extract_id(x) for x in re.split(r"[,\s]+", raw) if x.strip()]
        else:
            ids = [p["paper_id"] for p in all_papers]

        if len(ids) < 2:
            print("❌ 至少需要 2 篇论文")
            sys.exit(1)

        v = input("显示每对表格详情？(y/N): ").strip().lower()
        args.verbose = (v == "y")
        nf = input("跳过最终 LLM 综合排名？(y/N): ").strip().lower()
        args.no_final = (nf == "y")

    run_ranking(ids, no_final=args.no_final, verbose=args.verbose)


if __name__ == "__main__":
    main()