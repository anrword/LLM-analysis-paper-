# models.py — 数据结构定义
# ============================================================

from dataclasses import dataclass, field
from typing import Optional, Dict, List
import numpy as np


@dataclass
class TableCard:
    """
    实验小卡片 — 每个完整表格一张卡片。

    *_raw  字段：LLM 原始提取值（不修改）
    *_norm 字段：step2_normalize 写入的标准化值
    """
    # ── 标识 ──────────────────────────────────────────────────
    card_id:        str
    paper_id:       str
    source_section: str          # 来源章节 (Results, Experiments …)

    # ── 原始提取（LLM 输出，不修改）──────────────────────────
    table_caption:  str          # 表格标题
    dataset_raw:    str          # 数据集原始名（如 "SST2", "sst-2"）
    metrics_raw:    Dict[str, float]  # 指标原始键值（如 {"Acc": 92.3}）
    conditions:     str          # 实验条件
    method:         str          # 方法名 / "Multiple"
    table_content:  str          # 完整 LaTeX tabular 代码

    # ── 标准化字段（step2 写入）──────────────────────────────
    dataset_norm:   str = ""               # 标准化数据集名（如 "SST-2"）
    metrics_norm:   Dict[str, float] = field(default_factory=dict)  # 标准化指标键值

    # ── 运行时（不持久化）────────────────────────────────────
    vector: Optional[np.ndarray] = field(default=None, repr=False)

    # ─────────────────────────────────────────────────────────
    def get_search_text(self) -> str:
        """生成向量化文本（优先用标准化字段）。"""
        ds      = self.dataset_norm or self.dataset_raw
        metrics = self.metrics_norm or self.metrics_raw
        return (
            f"表格:{self.table_caption} "
            f"数据集:{ds} "
            f"指标:{','.join(metrics.keys())}"
        )


@dataclass
class PaperCard:
    """论文大卡片 — 包含论文基础信息和所有表格卡片。"""
    paper_id:    str
    title:       str
    abstract:    str
    table_cards: List[TableCard] = field(default_factory=list)
