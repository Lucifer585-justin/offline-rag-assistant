"""V1.1 evidence checks, live retrieval or deterministic replay."""
from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import Config
from evidence_gate import assess
from neural_rank import REVISION, DEPTH
from rag_engine import RAGEngine, RAGError
from evidence_eval import compare, corpus_id, evaluate_one, load_set, summarize


def chat_coverage(cfg, items):
    """Optional, separate HTTP probe. Only legacy questions carry keyword labels."""
    import urllib.request
    from evidence_eval import canonical
    scores = {}
    for it in items:
        words = it.get("keywords")
        if it["expect"] != "hit" or not words:
            continue
        body = json.dumps({"message": it["q"]}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{cfg.port}/api/chat", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=300) as r:
            text = canonical(r.read().decode())
        scores[it["id"]] = sum(canonical(w) in text for w in words) / len(words)
    return scores


def pct(value):
    return "—" if value is None else f"{value:.1%}"


def restore_hits(rows, data, k, baseline):
    """Resolve V0.2 locations to original chunks. Reject stale or ambiguous data."""
    metadata = {key: val for key, val in data.items() if key != "items"}
    if (baseline.get("schema") != 2 or baseline.get("dataset") != metadata or
            baseline.get("k") != k or baseline.get("corpus") != corpus_id(rows)):
        raise ValueError("回放文件与题库、版本、语料或 K 不匹配")
    lookup = {(r["source"], r["page"], r["char_start"]): r for r in rows}
    if len(lookup) != len(rows):
        raise ValueError("同一页存在重复起点，无法唯一还原片段")
    results = baseline["results"]
    if [r["id"] for r in results] != [it["id"] for it in data["items"]]:
        raise ValueError("回放题号或顺序与题库不一致")
    for item, r in zip(data["items"], results):
        locs = r.get("candidates", r["locations"])
        if len(locs) > k or r["q"] != item["q"]:
            raise ValueError("回放候选数量或问题错误")
        hits = []
        for loc in locs:
            row = lookup.get((loc["source"], loc["page"], loc["start"]))
            if row is None or not math.isfinite(float(loc["score"])):
                raise ValueError("回放位置或分数无效")
            hit = dict(row, score=float(loc["score"]))
            if loc.get("bilingual"):
                hit["bilingual"] = True
                hit["doc_terms"] = loc.get("doc_terms", [])
            if r.get("subquestions"):
                hit.update(subquestions=r["subquestions"], part_ids=loc["part_ids"])
            hits.append(hit)
        yield hits


def run(engine, data, k, *, baseline=None, enabled=None):
    cfg = engine.cfg
    enabled = getattr(cfg, "evidence_gate", True) if enabled is None else enabled
    replay = restore_hits(engine._rows, data, k, baseline) if baseline is not None else None
    rows, elapsed = [], []
    for item in data["items"]:
        trace = {}
        if replay is not None:
            hits = next(replay)
        start = time.perf_counter()
        if replay is None:
            params = {"trace": trace} if getattr(cfg, "rerank", False) else {}
            hits, _ = engine.search(item["q"], top_k=k, **params)
            if trace.get("state") == "fallback":
                raise ValueError("重排运行失败，评测已停止，请核对模型文件和依赖")
        gate = assess(item["q"], hits, enabled)
        dt = (time.perf_counter() - start) * 1000
        elapsed.append(dt)
        raw = evaluate_one(item, hits, k)
        for h, loc in zip(hits, raw["locations"]):
            if "logit" in h:
                loc["logit"] = h["logit"]
            if h.get("bilingual"):
                loc["bilingual"] = True
                loc["doc_terms"] = h.get("doc_terms", [])
            if h.get("part_ids"):
                loc["part_ids"] = h["part_ids"]
        checked = evaluate_one(item, [], k) if gate.blocked else raw
        rows.append(dict(checked, latency_ms=round(dt, 4), candidates=raw["locations"],
                         rerank=trace,
                         subquestions=hits[0].get("subquestions", []) if hits else [],
                         gate=gate.state, reason=gate.reason, detail=gate.detail))
    settings = (dict(baseline["settings"]) if baseline is not None else
                {field: getattr(cfg, field) for field in ("embed_model", "min_score", "min_margin", "bm25_min")})
    settings["evidence_gate"] = enabled
    if baseline is None:
        settings["multi_query"] = getattr(cfg, "multi_query", False)
        settings["bilingual"] = getattr(cfg, "bilingual", False)
        settings["rerank"] = getattr(cfg, "rerank", False)
        if settings["rerank"]:
            settings.update(revision=REVISION, depth=DEPTH)
    return {
        "schema": 2, "dataset": {key: val for key, val in data.items() if key != "items"},
        "k": k, "corpus": corpus_id(engine._rows), "chunks": len(engine._rows),
        "settings": settings, "mode": "replay" if replay is not None else "live",
        "summary": summarize(rows),
        "by_kind": {kind: summarize([r for r in rows if r["kind"] == kind])
                    for kind in sorted({r["kind"] for r in rows})},
        "latency_ms": {"p50": round(statistics.median(elapsed), 4),
                       "p95": round(sorted(elapsed)[math.ceil(.95 * len(elapsed))-1], 4)},
        "results": rows,
    }


def main():
    parser = argparse.ArgumentParser(description="评测检索层，指标不表示回答正确率")
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--questions", type=Path)
    choice.add_argument("--split", choices=["dev", "test", "legacy"])
    parser.add_argument("--k", type=int, help="默认沿用应用的 RAG_TOP_K")
    parser.add_argument("--json", type=Path)
    parser.add_argument("--html", type=Path)
    parser.add_argument("--replay", type=Path, help="按原始候选回放并对比，不调用模型")
    parser.add_argument("--no-gate", action="store_true", help="仅评测原始检索")
    parser.add_argument("--compare", type=Path, help="读取同题库、同语料、同 K 的基线 JSON")
    parser.add_argument("--llm", action="store_true", help="另测旧题库回答要点，要求本地 Web 服务")
    parser.add_argument("--check", action="store_true", help="未达到 80%% 证据召回或 90%% 负例拦截时返回 1")
    args = parser.parse_args()
    if args.replay and (args.compare or args.llm):
        parser.error("回放会自动对比，不能同时使用 --compare 或 --llm")
    if args.llm and args.no_gate:
        parser.error("--no-gate 不能控制独立运行的 Web 服务")
    if args.json and args.html and args.json.resolve() == args.html.resolve():
        parser.error("JSON 和 HTML 必须使用不同输出文件")
    for src in (args.replay, args.compare, args.questions):
        if src and any(dst and src.resolve() == dst.resolve() for dst in (args.json, args.html)):
            parser.error("输出文件不能覆盖输入")
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = Config.load()
    k = args.k if args.k is not None else cfg.top_k
    if k < 1:
        parser.error("K 必须为正整数")
    if not cfg.kb_path.is_file():
        parser.error("尚未建立默认知识库")
    engine = RAGEngine(cfg)
    if not engine.ready:
        raise ValueError(engine.stats().get("error") or "知识库尚未就绪")
    with engine._conn() as conn:
        model = conn.execute("SELECT value FROM meta WHERE key='embed_model'").fetchone()
    if model and model[0] != cfg.embed_model:
        raise ValueError("当前向量模型与建库模型不一致")
    split = args.split or ("legacy" if args.llm or not any(
        r["source"] == "computer-organization-zh.pdf" for r in engine._rows) else "dev")
    filename = "questions.json" if split == "legacy" else split + ".json"
    dataset = load_set(args.questions or ROOT / "data" / "eval" / filename, engine._rows)
    if args.llm and dataset["version"] != 1:
        parser.error("--llm 只支持带关键词的旧版题库")
    baseline = json.loads(args.replay.read_text("utf8")) if args.replay else None
    report = run(engine, dataset, k, baseline=baseline, enabled=cfg.evidence_gate and not args.no_gate)
    if args.replay:
        report["comparison"] = compare(baseline, report)
    if args.compare:
        report["comparison"] = compare(json.loads(args.compare.read_text("utf8")), report)
    if args.llm:
        scores = chat_coverage(cfg, dataset["items"])
        report["answer_keyword_coverage"] = scores
        if scores:
            print("回答要点平均覆盖", pct(statistics.mean(scores.values())))
    s = report["summary"]
    print(f"V1.1 | {report['mode']} | {dataset['split']} | {s['questions']} 题 | {report['chunks']} 块 | K={k}")
    print(f"正题有返回 {s['returned_positive']}/{s['positive']}   负题拦截 {s['rejected_negative']}/{s['negative']}")
    for label, group in [("总计", s), *report["by_kind"].items()]:
        print(f"{label:8} n={group['questions']}  Hit {pct(group['hit_at_k'])}  "
              f"Recall {pct(group['recall_at_k'])}  完整 {pct(group['full_at_k'])}  "
              f"MRR {pct(group['mrr_at_k'])}  nDCG {pct(group['ndcg_at_k'])}  "
              f"拦截 {pct(group['rejection_rate'])}")
    if dataset["version"] == 1:
        print("旧题无证据标注，仅统计返回情况和关键词覆盖", pct(s["keyword_coverage"]))
    print("仅检查耗时 ms" if args.replay else "检索与检查耗时 ms", report["latency_ms"])
    if "comparison" in report:
        changes = report["comparison"]["changes"]
        print("逐题变化", len(changes), "其中退步", sum(c["direction"] == "退步" for c in changes))
    if args.json:
        args.json.write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf8")
    if args.html:
        from eval_report import render
        args.html.write_text(render(report), "utf8")
    if args.check:
        metric = s["recall_at_k"] if dataset["version"] == 2 else s["return_rate"]
        return int(metric is None or metric < .8 or s["rejection_rate"] is None or s["rejection_rate"] < .9)
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (RAGError, ValueError, KeyError, OSError) as exc:
        sys.exit(f"评测未完成 | {exc}")
