# db.py — SQLite 数据库操作层
# ============================================================
# 表结构：
#   papers      — 论文基础信息
#   table_cards — 表格卡片（含标准化字段）
# ============================================================

import sqlite3
import json
from datetime import datetime
from typing import List, Optional, Dict
from config import DB_PATH
from models import TableCard, PaperCard


# ── Schema ──────────────────────────────────────────────────

_DDL = """
PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS papers (
    paper_id    TEXT PRIMARY KEY,
    title       TEXT NOT NULL,
    abstract    TEXT,
    loaded_at   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS table_cards (
    card_id        TEXT PRIMARY KEY,
    paper_id       TEXT NOT NULL REFERENCES papers(paper_id),
    source_section TEXT,
    table_caption  TEXT,

    -- 原始提取字段
    dataset_raw    TEXT,
    metrics_raw    TEXT,          -- JSON
    conditions     TEXT,
    method         TEXT,
    table_content  TEXT,          -- LaTeX tabular

    -- 标准化字段（step2 写入）
    dataset_norm   TEXT DEFAULT '',
    metrics_norm   TEXT DEFAULT '{}',  -- JSON
    normalized_at  TEXT DEFAULT NULL
);

CREATE INDEX IF NOT EXISTS idx_cards_paper
    ON table_cards(paper_id);

CREATE INDEX IF NOT EXISTS idx_cards_dataset_norm
    ON table_cards(dataset_norm);

-- ── 对比结果持久化 ──────────────────────────────────────

CREATE TABLE IF NOT EXISTS comparison_runs (
    run_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at   TEXT NOT NULL,
    paper_ids    TEXT NOT NULL,          -- JSON: ["id1","id2",...]
    total_pairs  INTEGER DEFAULT 0,
    has_final    INTEGER DEFAULT 0,      -- 是否有 Phase 4 结果
    status       TEXT DEFAULT 'done'
);

CREATE TABLE IF NOT EXISTS pairwise_results (
    id               INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id           INTEGER REFERENCES comparison_runs(run_id),
    paper_id_a       TEXT NOT NULL,
    paper_id_b       TEXT NOT NULL,
    card_id_a        TEXT NOT NULL,
    card_id_b        TEXT NOT NULL,
    dataset          TEXT NOT NULL,
    shared_metrics   TEXT NOT NULL,       -- JSON array
    sim              REAL,
    winner           TEXT NOT NULL,
    confidence       TEXT NOT NULL,
    confidence_reason TEXT,
    summary          TEXT,
    metric_comparison TEXT,               -- JSON
    analysis         TEXT,
    is_fallback      INTEGER DEFAULT 0,
    caption_a        TEXT,
    caption_b        TEXT,
    card_data_a      TEXT,               -- JSON: 卡片A简化数据
    card_data_b      TEXT                -- JSON: 卡片B简化数据
);

CREATE INDEX IF NOT EXISTS idx_pairwise_run
    ON pairwise_results(run_id);
CREATE INDEX IF NOT EXISTS idx_pairwise_paper_a
    ON pairwise_results(paper_id_a);
CREATE INDEX IF NOT EXISTS idx_pairwise_paper_b
    ON pairwise_results(paper_id_b);

CREATE TABLE IF NOT EXISTS paper_scores (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id          INTEGER REFERENCES comparison_runs(run_id),
    paper_id        TEXT NOT NULL,
    raw_points      REAL DEFAULT 0,
    max_points      REAL DEFAULT 0,
    score           REAL DEFAULT 0,
    match_count     INTEGER DEFAULT 0,
    win             INTEGER DEFAULT 0,
    lose            INTEGER DEFAULT 0,
    tie             INTEGER DEFAULT 0,
    high_conf_wins  INTEGER DEFAULT 0,
    dataset_coverage REAL DEFAULT 0     -- 数据集覆盖度 [0,1]
);

CREATE INDEX IF NOT EXISTS idx_scores_run ON paper_scores(run_id);
CREATE INDEX IF NOT EXISTS idx_scores_paper ON paper_scores(paper_id);

CREATE TABLE IF NOT EXISTS final_rankings (
    id                INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id            INTEGER REFERENCES comparison_runs(run_id),
    paper_id          TEXT NOT NULL,
    rank              INTEGER,
    overall_score     REAL,
    confidence        TEXT,
    strengths         TEXT,
    weaknesses        TEXT,
    verdict           TEXT,
    overall_analysis  TEXT,
    dataset_breakdown TEXT,              -- JSON
    reliability       TEXT,
    reliability_reason TEXT
);

CREATE INDEX IF NOT EXISTS idx_rankings_run ON final_rankings(run_id);
CREATE INDEX IF NOT EXISTS idx_rankings_paper ON final_rankings(paper_id);
"""


# ── 连接 / 初始化 ────────────────────────────────────────────

def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    """初始化数据库（建表）。"""
    with get_conn() as conn:
        conn.executescript(_DDL)


# ── 写入 ────────────────────────────────────────────────────

def upsert_paper(paper: PaperCard):
    """插入或更新论文记录（不覆盖 loaded_at）。"""
    sql = """
        INSERT INTO papers (paper_id, title, abstract, loaded_at)
        VALUES (?, ?, ?, ?)
        ON CONFLICT(paper_id) DO UPDATE SET
            title    = excluded.title,
            abstract = excluded.abstract
    """
    with get_conn() as conn:
        conn.execute(sql, (
            paper.paper_id,
            paper.title,
            paper.abstract,
            datetime.utcnow().isoformat(),
        ))


def upsert_table_card(card: TableCard):
    """插入或替换表格卡片（不清除标准化字段，除非已提供）。"""
    sql = """
        INSERT INTO table_cards
            (card_id, paper_id, source_section, table_caption,
             dataset_raw, metrics_raw, conditions, method, table_content)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(card_id) DO UPDATE SET
            source_section = excluded.source_section,
            table_caption  = excluded.table_caption,
            dataset_raw    = excluded.dataset_raw,
            metrics_raw    = excluded.metrics_raw,
            conditions     = excluded.conditions,
            method         = excluded.method,
            table_content  = excluded.table_content
    """
    with get_conn() as conn:
        conn.execute(sql, (
            card.card_id,
            card.paper_id,
            card.source_section,
            card.table_caption,
            card.dataset_raw,
            json.dumps(card.metrics_raw, ensure_ascii=False),
            card.conditions,
            card.method,
            card.table_content,
        ))


def update_normalization(card_id: str, dataset_norm: str, metrics_norm: dict):
    """step2 专用：更新标准化字段。"""
    sql = """
        UPDATE table_cards
        SET dataset_norm  = ?,
            metrics_norm  = ?,
            normalized_at = ?
        WHERE card_id = ?
    """
    with get_conn() as conn:
        conn.execute(sql, (
            dataset_norm,
            json.dumps(metrics_norm, ensure_ascii=False),
            datetime.utcnow().isoformat(),
            card_id,
        ))


def update_method(card_id: str, method: str):
    """更新卡片的方法名（清洗后）。"""
    sql = "UPDATE table_cards SET method = ? WHERE card_id = ?"
    with get_conn() as conn:
        conn.execute(sql, (method, card_id))


# ── 查询 ────────────────────────────────────────────────────

def paper_exists(paper_id: str) -> bool:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT 1 FROM papers WHERE paper_id = ?", (paper_id,)
        ).fetchone()
        return row is not None


def list_papers() -> List[dict]:
    """返回所有论文摘要列表。"""
    sql = """
        SELECT p.paper_id, p.title, p.loaded_at,
               COUNT(c.card_id) AS card_count
        FROM   papers p
        LEFT JOIN table_cards c ON c.paper_id = p.paper_id
        GROUP BY p.paper_id
        ORDER BY p.loaded_at DESC
    """
    with get_conn() as conn:
        rows = conn.execute(sql).fetchall()
        return [dict(r) for r in rows]


def get_paper(paper_id: str) -> Optional[PaperCard]:
    """读取一篇论文及其所有卡片。"""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM papers WHERE paper_id = ?", (paper_id,)
        ).fetchone()
        if not row:
            return None

        paper = PaperCard(
            paper_id=row["paper_id"],
            title=row["title"],
            abstract=row["abstract"] or "",
        )

        cards = conn.execute(
            "SELECT * FROM table_cards WHERE paper_id = ? ORDER BY card_id",
            (paper_id,),
        ).fetchall()

        for c in cards:
            paper.table_cards.append(TableCard(
                card_id=c["card_id"],
                paper_id=c["paper_id"],
                source_section=c["source_section"] or "",
                table_caption=c["table_caption"] or "",
                dataset_raw=c["dataset_raw"] or "",
                metrics_raw=json.loads(c["metrics_raw"] or "{}"),
                conditions=c["conditions"] or "",
                method=c["method"] or "",
                table_content=c["table_content"] or "",
                dataset_norm=c["dataset_norm"] or "",
                metrics_norm=json.loads(c["metrics_norm"] or "{}"),
            ))

        return paper


def get_unnormalized_cards() -> List[TableCard]:
    """返回尚未标准化的卡片（normalized_at IS NULL）。"""
    return _fetch_cards("WHERE normalized_at IS NULL")


def get_all_cards() -> List[TableCard]:
    """返回所有卡片。"""
    return _fetch_cards("")


def _fetch_cards(where_clause: str) -> List[TableCard]:
    sql = f"SELECT * FROM table_cards {where_clause} ORDER BY paper_id, card_id"
    with get_conn() as conn:
        rows = conn.execute(sql).fetchall()
        result = []
        for c in rows:
            result.append(TableCard(
                card_id=c["card_id"],
                paper_id=c["paper_id"],
                source_section=c["source_section"] or "",
                table_caption=c["table_caption"] or "",
                dataset_raw=c["dataset_raw"] or "",
                metrics_raw=json.loads(c["metrics_raw"] or "{}"),
                conditions=c["conditions"] or "",
                method=c["method"] or "",
                table_content=c["table_content"] or "",
                dataset_norm=c["dataset_norm"] or "",
                metrics_norm=json.loads(c["metrics_norm"] or "{}"),
            ))
        return result


def deduplicate_cards(paper_id: str) -> int:
    """
    删除论文内内容重复的卡片（相同 caption、dataset_raw、metrics_raw）。
    保留 card_id 最小的那张，返回删除的数量。
    """
    with get_conn() as conn:
        # 找出每个 paper 内的重复组
        rows = conn.execute("""
            SELECT card_id, table_caption, dataset_raw, metrics_raw
            FROM table_cards
            WHERE paper_id = ?
            ORDER BY card_id
        """, (paper_id,)).fetchall()

        seen = {}
        to_delete = []
        for row in rows:
            key = (row["table_caption"][:80], row["dataset_raw"], row["metrics_raw"])
            if key in seen:
                to_delete.append(row["card_id"])
            else:
                seen[key] = row["card_id"]

        for cid in to_delete:
            conn.execute("DELETE FROM table_cards WHERE card_id = ?", (cid,))

        return len(to_delete)


def delete_paper_cards(paper_id: str):
    """只删除论文的所有卡片，不删除论文记录。"""
    with get_conn() as conn:
        conn.execute("DELETE FROM table_cards WHERE paper_id = ?", (paper_id,))


def delete_paper(paper_id: str):
    """删除论文及其卡片。"""
    with get_conn() as conn:
        conn.execute("DELETE FROM table_cards WHERE paper_id = ?", (paper_id,))
        conn.execute("DELETE FROM papers WHERE paper_id = ?", (paper_id,))
    print(f"  ✅ 已删除 {paper_id} 及其所有卡片")


# ── 对比结果持久化 ──────────────────────────────────────────

def create_comparison_run(paper_ids: List[str], total_pairs: int = 0,
                          has_final: bool = False,
                          status: str = "done") -> int:
    sql = """
        INSERT INTO comparison_runs (created_at, paper_ids, total_pairs, has_final, status)
        VALUES (?, ?, ?, ?, ?)
    """
    with get_conn() as conn:
        cur = conn.execute(sql, (
            datetime.utcnow().isoformat(),
            json.dumps(paper_ids, ensure_ascii=False),
            total_pairs,
            1 if has_final else 0,
            status,
        ))
        return cur.lastrowid


def save_pairwise_result(run_id: int, result) -> None:
    """保存单对表格的 LLM 对比结果。接收 TableMatchResult。"""
    sql = """
        INSERT INTO pairwise_results (
            run_id, paper_id_a, paper_id_b, card_id_a, card_id_b,
            dataset, shared_metrics, sim, winner, confidence,
            confidence_reason, summary, metric_comparison, analysis,
            is_fallback, caption_a, caption_b, card_data_a, card_data_b
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    def _card_snapshot(card):
        return json.dumps({
            "dataset_norm": card.dataset_norm or card.dataset_raw or "",
            "metrics_norm": card.metrics_norm or card.metrics_raw,
            "method": card.method,
            "conditions": card.conditions,
        }, ensure_ascii=False)

    with get_conn() as conn:
        conn.execute(sql, (
            run_id,
            result.paper_id_a, result.paper_id_b,
            result.card_a.card_id, result.card_b.card_id,
            result.dataset,
            json.dumps(result.shared_metrics, ensure_ascii=False),
            result.sim,
            result.winner, result.confidence,
            result.confidence_reason, result.summary,
            json.dumps(result.metric_comparison, ensure_ascii=False),
            result.analysis,
            1 if result.is_fallback else 0,
            result.card_a.table_caption, result.card_b.table_caption,
            _card_snapshot(result.card_a), _card_snapshot(result.card_b),
        ))


def save_paper_score(run_id: int, score) -> None:
    """保存单篇论文的 Phase 3 积分。接收 PaperScore。"""
    sql = """
        INSERT INTO paper_scores (
            run_id, paper_id, raw_points, max_points, score,
            match_count, win, lose, tie, high_conf_wins, dataset_coverage
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    with get_conn() as conn:
        conn.execute(sql, (
            run_id,
            score.paper_id,
            score.raw_points,
            score.max_points,
            score.score,
            score.match_count,
            score.win, score.lose, score.tie,
            score.high_conf_wins,
            getattr(score, "dataset_coverage", 0.0),
        ))


def update_run_final(run_id: int) -> None:
    with get_conn() as conn:
        conn.execute(
            "UPDATE comparison_runs SET has_final = 1 WHERE run_id = ?",
            (run_id,),
        )


def save_final_ranking(run_id: int, ranking_data: Dict) -> None:
    """保存 Phase 4 LLM 最终排名。"""
    overall = ranking_data.get("overall_analysis", "")
    ds_breakdown = json.dumps(ranking_data.get("dataset_breakdown", {}),
                              ensure_ascii=False)
    reliability = ranking_data.get("reliability", "")
    reliability_reason = ranking_data.get("reliability_reason", "")

    sql = """
        INSERT INTO final_rankings (
            run_id, paper_id, rank, overall_score, confidence,
            strengths, weaknesses, verdict,
            overall_analysis, dataset_breakdown, reliability, reliability_reason
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    with get_conn() as conn:
        for item in ranking_data.get("ranking", []):
            conn.execute(sql, (
                run_id,
                item.get("paper_id", ""),
                item.get("rank"),
                item.get("overall_score"),
                item.get("confidence", ""),
                item.get("strengths", ""),
                item.get("weaknesses", ""),
                item.get("verdict", ""),
                overall,
                ds_breakdown,
                reliability,
                reliability_reason,
            ))

    update_run_final(run_id)


# ── Web 查询函数 ─────────────────────────────────────────────

def get_comparison_runs(limit: int = 20) -> List[dict]:
    """返回最近的对比运行记录。"""
    sql = """
        SELECT * FROM comparison_runs ORDER BY run_id DESC LIMIT ?
    """
    with get_conn() as conn:
        return [dict(r) for r in conn.execute(sql, (limit,)).fetchall()]


def get_run_detail(run_id: int) -> Optional[dict]:
    """获取单次运行的全部详情。"""
    with get_conn() as conn:
        run = conn.execute(
            "SELECT * FROM comparison_runs WHERE run_id = ?", (run_id,)
        ).fetchone()
        if not run:
            return None

        pairwise = conn.execute(
            "SELECT * FROM pairwise_results WHERE run_id = ? ORDER BY id",
            (run_id,),
        ).fetchall()

        scores = conn.execute(
            """SELECT s.*, p.title FROM paper_scores s
               LEFT JOIN papers p ON p.paper_id = s.paper_id
               WHERE s.run_id = ? ORDER BY s.score DESC""",
            (run_id,),
        ).fetchall()

        rankings = conn.execute(
            """SELECT f.*, p.title FROM final_rankings f
               LEFT JOIN papers p ON p.paper_id = f.paper_id
               WHERE f.run_id = ? ORDER BY f.rank""",
            (run_id,),
        ).fetchall()

        return {
            "run": dict(run),
            "pairwise": [dict(r) for r in pairwise],
            "scores": [dict(r) for r in scores],
            "rankings": [dict(r) for r in rankings],
        }


def get_paper_comparisons(paper_id: str) -> List[dict]:
    """获取某论文参与的所有 pairwise 对比（最新的 run 优先）。"""
    sql = """
        SELECT pw.*, cr.created_at AS run_time
        FROM pairwise_results pw
        JOIN comparison_runs cr ON cr.run_id = pw.run_id
        WHERE pw.paper_id_a = ? OR pw.paper_id_b = ?
        ORDER BY cr.run_id DESC, pw.id
    """
    with get_conn() as conn:
        return [dict(r) for r in conn.execute(sql, (paper_id, paper_id)).fetchall()]


def get_paper_rankings(paper_id: str) -> List[dict]:
    """获取某论文的历史排名记录。"""
    sql = """
        SELECT f.*, cr.created_at AS run_time
        FROM final_rankings f
        JOIN comparison_runs cr ON cr.run_id = f.run_id
        WHERE f.paper_id = ?
        ORDER BY cr.run_id DESC
    """
    with get_conn() as conn:
        return [dict(r) for r in conn.execute(sql, (paper_id,)).fetchall()]


def get_paper_scores_history(paper_id: str) -> List[dict]:
    """获取某论文的历史积分记录。"""
    sql = """
        SELECT s.*, cr.created_at AS run_time
        FROM paper_scores s
        JOIN comparison_runs cr ON cr.run_id = s.run_id
        WHERE s.paper_id = ?
        ORDER BY cr.run_id DESC
    """
    with get_conn() as conn:
        return [dict(r) for r in conn.execute(sql, (paper_id,)).fetchall()]


def get_pairwise_for_cards(card_id_a: str, card_id_b: str) -> Optional[dict]:
    """检查两张卡片是否已有对比结果（最新的一条）。"""
    sql = """
        SELECT * FROM pairwise_results
        WHERE (card_id_a = ? AND card_id_b = ?)
           OR (card_id_a = ? AND card_id_b = ?)
        ORDER BY id DESC LIMIT 1
    """
    with get_conn() as conn:
        row = conn.execute(sql, (card_id_a, card_id_b, card_id_b, card_id_a)).fetchone()
        return dict(row) if row else None


def check_pairwise_exists(
    paper_id_a: str, paper_id_b: str,
    dataset: str, shared_metrics: list,
) -> bool:
    """
    语义级检查：两篇论文在同一数据集 + 相同指标组合是否已有对比结果。
    不依赖 card_id，重新提取后仍能复用。
    """
    metrics_str = json.dumps(sorted(shared_metrics), ensure_ascii=False)
    sql = """
        SELECT 1 FROM pairwise_results
        WHERE dataset = ?
          AND ((paper_id_a = ? AND paper_id_b = ?)
               OR (paper_id_a = ? AND paper_id_b = ?))
          AND shared_metrics = ?
        LIMIT 1
    """
    with get_conn() as conn:
        row = conn.execute(sql, (
            dataset,
            paper_id_a, paper_id_b,
            paper_id_b, paper_id_a,
            metrics_str,
        )).fetchone()
        return row is not None


def get_pairwise_between(paper_id_a: str, paper_id_b: str) -> List[dict]:
    """获取两篇论文之间的所有 pairwise 对比（最新 run 优先）。"""
    sql = """
        SELECT pw.*, cr.created_at AS run_time
        FROM pairwise_results pw
        JOIN comparison_runs cr ON cr.run_id = pw.run_id
        WHERE (pw.paper_id_a = ? AND pw.paper_id_b = ?)
           OR (pw.paper_id_a = ? AND pw.paper_id_b = ?)
        ORDER BY cr.run_id DESC, pw.id
    """
    with get_conn() as conn:
        return [dict(r) for r in conn.execute(sql,
            (paper_id_a, paper_id_b, paper_id_b, paper_id_a)).fetchall()]


def get_paper_pairs_in_run(run_id: int) -> List[dict]:
    """获取某个 run 中所有论文对的摘要信息。"""
    sql = """
        SELECT DISTINCT
            CASE WHEN paper_id_a < paper_id_b THEN paper_id_a ELSE paper_id_b END AS id_a,
            CASE WHEN paper_id_a < paper_id_b THEN paper_id_b ELSE paper_id_a END AS id_b
        FROM pairwise_results
        WHERE run_id = ?
    """
    with get_conn() as conn:
        return [dict(r) for r in conn.execute(sql, (run_id,)).fetchall()]
