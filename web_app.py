#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Web 可视化界面 — 论文对比系统
用法: python web_app.py  →  浏览器打开 http://localhost:8080
"""

import json
import re
import sys
import threading
import queue
from flask import Flask, render_template, abort, request, redirect, url_for, flash, Response

import db
import step1_extract
import step2_normalize
import special

app = Flask(__name__)
app.secret_key = "paper-compare-secret-key"
db.init_db()

# ── 后台任务管理 ─────────────────────────────────────────────

_extraction_tasks = {}   # paper_id → task
_comparison_tasks = {}   # task_id → task (task_id = "compare_<n>")


class _QueueWriter:
    def __init__(self, q):
        self.q = q
    def write(self, s):
        if s and s.strip():
            self.q.put(s.rstrip())
    def flush(self):
        pass


# ── 自定义 Jinja 过滤器 ─────────────────────────────────────

@app.template_filter("json_loads")
def json_loads_filter(s):
    try:
        return json.loads(s)
    except (json.JSONDecodeError, TypeError):
        return {}


# ═══════════════════════════════════════════════════════════════
# 仪表盘
# ═══════════════════════════════════════════════════════════════

@app.route("/")
def dashboard():
    papers_list = db.list_papers()

    total_papers = len(papers_list)
    total_cards = sum(p["card_count"] for p in papers_list)
    normalized = sum(
        1 for p in papers_list
        if p["card_count"] > 0
        and db.get_paper(p["paper_id"])
        and all(c.dataset_norm for c in db.get_paper(p["paper_id"]).table_cards)
    )

    recent_runs = db.get_comparison_runs(limit=5)
    for r in recent_runs:
        try:
            r["paper_ids_parsed"] = json.loads(r["paper_ids"])
        except (json.JSONDecodeError, KeyError):
            r["paper_ids_parsed"] = []

    return render_template(
        "dashboard.html",
        papers=papers_list,
        total_papers=total_papers,
        total_cards=total_cards,
        normalized_count=normalized,
        recent_runs=recent_runs,
    )


# ═══════════════════════════════════════════════════════════════
# 论文详情
# ═══════════════════════════════════════════════════════════════

@app.route("/paper/<paper_id>")
def paper_detail(paper_id):
    paper = db.get_paper(paper_id)
    if not paper:
        abort(404)

    comparisons_all = db.get_paper_comparisons(paper_id)
    rankings = db.get_paper_rankings(paper_id)
    scores_history = db.get_paper_scores_history(paper_id)

    # 优先展示高置信度，不足 5 对时依次补充中、低置信度
    MIN_DISPLAY = 5
    high_list   = [c for c in comparisons_all if c["confidence"] == "High"]
    medium_list = [c for c in comparisons_all if c["confidence"] == "Medium"]
    low_list    = [c for c in comparisons_all if c["confidence"] == "Low"]

    comparisons = []
    supplement = {"Medium": 0, "Low": 0}
    for c in high_list:
        comparisons.append(c)
    if len(comparisons) < MIN_DISPLAY:
        need = MIN_DISPLAY - len(comparisons)
        for c in medium_list[:need]:
            comparisons.append(c)
            supplement["Medium"] += 1
    if len(comparisons) < MIN_DISPLAY:
        need = MIN_DISPLAY - len(comparisons)
        for c in low_list[:need]:
            comparisons.append(c)
            supplement["Low"] += 1

    high_count = len(high_list)
    total_count = len(comparisons_all)

    opponent_papers = set()
    datasets_involved = set()
    for c in comparisons:
        other = c["paper_id_a"] if c["paper_id_b"] == paper_id else c["paper_id_b"]
        opponent_papers.add(other)
        datasets_involved.add(c["dataset"])

    # 按数据集 + 对手分组匹配结果
    match_by_dataset = {}
    for c in comparisons:
        ds = c["dataset"]
        other = c["paper_id_a"] if c["paper_id_b"] == paper_id else c["paper_id_b"]
        my_side = "A" if c["paper_id_a"] == paper_id else "B"
        if ds not in match_by_dataset:
            match_by_dataset[ds] = {}
        if other not in match_by_dataset[ds]:
            match_by_dataset[ds][other] = {"wins": 0, "losses": 0, "ties": 0, "high": 0, "total": 0}
        entry = match_by_dataset[ds][other]
        entry["total"] += 1
        if c["winner"] == my_side:
            entry["wins"] += 1
        elif c["winner"] == "Tie":
            entry["ties"] += 1
        else:
            entry["losses"] += 1
        if c["confidence"] == "High":
            entry["high"] += 1

    extracting = (
        paper_id in _extraction_tasks
        and _extraction_tasks[paper_id]["status"] == "running"
    )

    return render_template(
        "paper.html",
        paper=paper,
        comparisons=comparisons,
        match_by_dataset=match_by_dataset,
        high_count=high_count,
        total_count=total_count,
        supplement=supplement,
        rankings=rankings,
        scores_history=scores_history,
        opponent_count=len(opponent_papers),
        opponent_papers=sorted(opponent_papers),
        datasets_involved=sorted(datasets_involved),
        extracting=extracting,
        len=len,
    )


# ═══════════════════════════════════════════════════════════════
# 两篇论文对比详情
# ═══════════════════════════════════════════════════════════════

@app.route("/paper/<paper_id_a>/vs/<paper_id_b>")
def paper_compare(paper_id_a, paper_id_b):
    pa = db.get_paper(paper_id_a)
    pb = db.get_paper(paper_id_b)
    if not pa or not pb:
        abort(404)

    pairwise = db.get_pairwise_between(paper_id_a, paper_id_b)

    by_dataset = {}
    for pw in pairwise:
        ds = pw["dataset"]
        if ds not in by_dataset:
            by_dataset[ds] = []
        by_dataset[ds].append(pw)

    a_wins = sum(1 for pw in pairwise if pw["winner"] == "A")
    b_wins = sum(1 for pw in pairwise if pw["winner"] == "B")
    ties = sum(1 for pw in pairwise if pw["winner"] == "Tie")
    high_conf = sum(1 for pw in pairwise if pw["confidence"] == "High")

    return render_template(
        "compare.html",
        paper_a=pa, paper_b=pb,
        pairwise=pairwise,
        by_dataset=by_dataset,
        a_wins=a_wins, b_wins=b_wins, ties=ties,
        high_conf=high_conf,
        total=len(pairwise),
        len=len,
    )


# ═══════════════════════════════════════════════════════════════
# 重新提取论文
# ═══════════════════════════════════════════════════════════════

@app.route("/paper/<paper_id>/reload", methods=["POST"])
def paper_reload(paper_id):
    paper = db.get_paper(paper_id)
    if not paper:
        abort(404)

    if paper_id in _extraction_tasks and _extraction_tasks[paper_id]["status"] == "running":
        flash(f"论文 {paper_id} 正在提取中，请等待完成", "warning")
        return redirect(url_for("paper_detail", paper_id=paper_id))

    q = queue.Queue()
    _extraction_tasks[paper_id] = {"queue": q, "status": "running"}

    def _run():
        old_stdout = sys.stdout
        sys.stdout = _QueueWriter(q)
        try:
            step1_extract.load_paper(paper_id, force=True)
            q.put("")
            q.put("─" * 50)
            q.put("🔧 自动标准化...")
            step2_normalize.run_normalization()
            q.put("[DONE] 提取并标准化完成")
        except Exception as e:
            q.put(f"[ERROR] {e}")
        finally:
            sys.stdout = old_stdout
            if paper_id in _extraction_tasks:
                _extraction_tasks[paper_id]["status"] = "done"

    t = threading.Thread(target=_run, daemon=True)
    _extraction_tasks[paper_id]["thread"] = t
    t.start()

    return redirect(url_for("paper_detail", paper_id=paper_id))


@app.route("/paper/<paper_id>/reload/stream")
def paper_reload_stream(paper_id):
    return _sse_stream(_extraction_tasks.get(paper_id))


# ═══════════════════════════════════════════════════════════════
# 添加新论文
# ═══════════════════════════════════════════════════════════════

@app.route("/add", methods=["POST"])
def add_papers():
    raw = request.form.get("arxiv_ids", "").strip()
    if not raw:
        flash("请输入 arXiv ID", "error")
        return redirect(url_for("dashboard"))

    ids = _parse_ids(raw)
    if not ids:
        flash("未识别到有效的 arXiv ID", "error")
        return redirect(url_for("dashboard"))

    task_id = f"add_{len(_comparison_tasks) + len(_extraction_tasks)}"
    q = queue.Queue()
    _comparison_tasks[task_id] = {"queue": q, "status": "running", "paper_ids": ids}

    def _run():
        old_stdout = sys.stdout
        sys.stdout = _QueueWriter(q)
        try:
            for aid in ids:
                if db.paper_exists(aid):
                    q.put(f"  [SKIP] [{aid}] 已存在，跳过（如需重新提取请在论文详情页操作）")
                    continue
                step1_extract.load_paper(aid, force=False)
            q.put("")
            q.put("─" * 50)
            q.put("🔧 自动标准化...")
            step2_normalize.run_normalization()
            q.put("[DONE] 全部完成")
        except Exception as e:
            q.put(f"[ERROR] {e}")
        finally:
            sys.stdout = old_stdout
            if task_id in _comparison_tasks:
                _comparison_tasks[task_id]["status"] = "done"

    t = threading.Thread(target=_run, daemon=True)
    _comparison_tasks[task_id]["thread"] = t
    t.start()

    return render_template(
        "compare_progress.html",
        task_id=task_id,
        paper_ids=ids,
    )


# ═══════════════════════════════════════════════════════════════
# 手动标准化
# ═══════════════════════════════════════════════════════════════

@app.route("/normalize", methods=["POST"])
def normalize_all():
    try:
        step2_normalize.run_normalization()
        flash("标准化完成", "success")
    except Exception as e:
        flash(f"标准化失败: {e}", "error")
    return redirect(url_for("dashboard"))


# ═══════════════════════════════════════════════════════════════
# 多论文对比排名（后台 + SSE 进度）
# ═══════════════════════════════════════════════════════════════

def _parse_ids(raw: str) -> list:
    """从逗号/空格分隔的字符串中提取 arXiv ID 列表。"""
    ids = []
    for part in re.split(r"[,\s]+", raw.strip()):
        part = part.strip()
        if not part:
            continue
        m = re.search(r"(\d{4}\.\d{4,5})", part)
        ids.append(m.group(1) if m else part)
    return ids


@app.route("/compare", methods=["POST"])
def start_comparison():
    raw = request.form.get("paper_ids", "").strip()
    verbose = request.form.get("verbose") == "1"
    no_final = request.form.get("no_final") == "1"

    if not raw:
        flash("请输入至少 2 个 arXiv ID", "error")
        return redirect(url_for("dashboard"))

    ids = _parse_ids(raw)
    if len(ids) < 2:
        flash("至少需要 2 篇论文才能对比", "error")
        return redirect(url_for("dashboard"))

    # 验证论文是否存在
    missing = [pid for pid in ids if not db.paper_exists(pid)]
    if missing:
        flash(f"以下论文不在数据库中: {', '.join(missing)}，请先提取", "error")
        return redirect(url_for("dashboard"))

    task_id = f"compare_{len(_comparison_tasks)}"
    q = queue.Queue()
    _comparison_tasks[task_id] = {"queue": q, "status": "running", "paper_ids": ids}

    def _run():
        old_stdout = sys.stdout
        sys.stdout = _QueueWriter(q)
        try:
            special.run_ranking(ids, no_final=no_final, verbose=verbose)
            q.put("[DONE] 对比完成")
        except Exception as e:
            q.put(f"[ERROR] {e}")
        finally:
            sys.stdout = old_stdout
            if task_id in _comparison_tasks:
                _comparison_tasks[task_id]["status"] = "done"

    t = threading.Thread(target=_run, daemon=True)
    _comparison_tasks[task_id]["thread"] = t
    t.start()

    return render_template(
        "compare_progress.html",
        task_id=task_id,
        paper_ids=ids,
    )


@app.route("/paper/<paper_id>/compare-all", methods=["POST"])
def compare_all_against(paper_id):
    """将指定论文与数据库中所有其他论文逐一对比（仅 n-1 对）。"""
    if not db.paper_exists(paper_id):
        abort(404)

    anchor = db.get_paper(paper_id)
    all_papers = db.list_papers()
    other_ids = [p["paper_id"] for p in all_papers if p["paper_id"] != paper_id]

    if len(other_ids) < 1:
        flash("数据库中至少需要 2 篇论文才能对比", "error")
        return redirect(url_for("paper_detail", paper_id=paper_id))

    task_id = f"compare_{len(_comparison_tasks)}"
    q = queue.Queue()
    _comparison_tasks[task_id] = {"queue": q, "status": "running", "paper_ids": [paper_id] + other_ids}

    def _run():
        old_stdout = sys.stdout
        sys.stdout = _QueueWriter(q)
        try:
            # 创建一个 run 用于归组本次所有比对结果
            run_id = db.create_comparison_run(
                paper_ids=[paper_id] + other_ids,
                total_pairs=0, has_final=False,
            )
            total_pairs = 0
            scores = {paper_id: special.PaperScore(paper_id=paper_id, title=anchor.title)}

            for idx, other_id in enumerate(other_ids, 1):
                other = db.get_paper(other_id)
                if not other or not other.table_cards:
                    q.put(f"  ⚠️  [{other_id}] 无卡片，跳过")
                    continue
                if other_id not in scores:
                    scores[other_id] = special.PaperScore(paper_id=other_id, title=other.title)

                q.put(f"\n{'─' * 50}")
                q.put(f"  📊 [{idx}/{len(other_ids)}] {paper_id} vs {other_id}")

                results = special.compare_two_papers(anchor, other, skip_existing=True)
                if not results:
                    q.put(f"  ⚠️  无可比表格对")
                    continue

                for r in results:
                    db.save_pairwise_result(run_id, r)
                    special.accumulate_score(scores, r)
                    total_pairs += 1

            # 存储积分
            for s in scores.values():
                if s.match_count > 0:
                    db.save_paper_score(run_id, s)

            # 更新 run 统计
            with db.get_conn() as conn:
                conn.execute(
                    "UPDATE comparison_runs SET total_pairs = ? WHERE run_id = ?",
                    (total_pairs, run_id),
                )

            q.put(f"\n{'─' * 50}")
            q.put(f"✅ 对比完成: {total_pairs} 对可比表格，{len(other_ids)} 篇对手论文")
            q.put("[DONE] 对比完成")
        except Exception as e:
            q.put(f"[ERROR] {e}")
        finally:
            sys.stdout = old_stdout
            if task_id in _comparison_tasks:
                _comparison_tasks[task_id]["status"] = "done"

    t = threading.Thread(target=_run, daemon=True)
    _comparison_tasks[task_id]["thread"] = t
    t.start()

    return render_template(
        "compare_progress.html",
        task_id=task_id,
        paper_ids=[paper_id] + other_ids,
        anchor_paper=paper_id,
    )


@app.route("/compare/stream/<task_id>")
def compare_stream(task_id):
    return _sse_stream(_comparison_tasks.get(task_id))


# ═══════════════════════════════════════════════════════════════
# 通用 SSE 流
# ═══════════════════════════════════════════════════════════════

def _sse_stream(task):
    def generate():
        if not task:
            yield "data: {\"status\": \"not_found\"}\n\n"
            return
        q = task["queue"]
        while True:
            try:
                line = q.get(timeout=30)
                if line.startswith("[DONE]"):
                    yield f"data: {{\"status\": \"done\", \"line\": {json.dumps(line)}}}\n\n"
                    break
                elif line.startswith("[ERROR]"):
                    yield f"data: {{\"status\": \"error\", \"line\": {json.dumps(line)}}}\n\n"
                    break
                else:
                    yield f"data: {{\"status\": \"running\", \"line\": {json.dumps(line)}}}\n\n"
            except queue.Empty:
                yield "data: {\"status\": \"heartbeat\"}\n\n"
    return Response(generate(), mimetype="text/event-stream")


# ═══════════════════════════════════════════════════════════════
# 对比运行历史
# ═══════════════════════════════════════════════════════════════

@app.route("/runs")
def runs_list():
    runs = db.get_comparison_runs(limit=50)
    for r in runs:
        try:
            r["paper_ids_parsed"] = json.loads(r["paper_ids"])
        except (json.JSONDecodeError, KeyError):
            r["paper_ids_parsed"] = []
    return render_template("runs.html", runs=runs, len=len)


@app.route("/run/<int:run_id>")
def run_detail(run_id):
    detail = db.get_run_detail(run_id)
    if not detail:
        abort(404)

    for pw in detail["pairwise"]:
        try:
            pw["shared_metrics_parsed"] = json.loads(pw["shared_metrics"])
        except (json.JSONDecodeError, KeyError):
            pw["shared_metrics_parsed"] = []
        try:
            pw["metric_comparison_parsed"] = json.loads(pw["metric_comparison"])
        except (json.JSONDecodeError, KeyError):
            pw["metric_comparison_parsed"] = {}

    for r in detail["rankings"]:
        try:
            r["dataset_breakdown_parsed"] = json.loads(r.get("dataset_breakdown", "{}"))
        except (json.JSONDecodeError, KeyError):
            r["dataset_breakdown_parsed"] = {}

    return render_template(
        "run.html",
        detail=detail,
        len=len, str=str, enumerate=enumerate,
    )


# ═══════════════════════════════════════════════════════════════
# 启动
# ═══════════════════════════════════════════════════════════════

if __name__ == "__main__":
    print("\n" + "=" * 50)
    print("  论文对比系统 Web 界面")
    print("  浏览器打开: http://localhost:8080")
    print("=" * 50 + "\n")
    app.run(host="127.0.0.1", port=8080, debug=False)
