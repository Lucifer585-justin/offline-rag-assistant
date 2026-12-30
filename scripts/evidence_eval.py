"""Offline retrieval evaluation. Evidence is (source, PDF page, short anchor)."""
from __future__ import annotations

import hashlib
import json
import math
import statistics
import unicodedata
from collections import defaultdict
from pathlib import Path


def canonical(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def digest(value):
    encoded = json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()


def corpus_id(rows):
    return digest(sorted((r["source"], r["page"], r["text"]) for r in rows))


def load_set(path: Path, rows: list[dict]):
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, list):
        raw = {"items": raw}
    version = raw.get("version", 1)
    if version not in (1, 2) or not raw.get("items"):
        raise ValueError("题库为空或版本不支持")
    index = defaultdict(list)
    for row in rows:
        index[row["source"], row["page"]].append(canonical(row["text"]))
    seen, questions = set(), set()
    items = []
    for i, it in enumerate(raw["items"], 1):
        item = dict(it)
        key = item.setdefault("id", f"legacy-{i}")
        q = canonical(item["q"])
        if not key or key in seen or not q or q in questions:
            raise ValueError(f"题号或题目为空或重复 {key}")
        seen.add(key)
        questions.add(q)
        if item["expect"] not in ("hit", "miss"):
            raise ValueError(f"无效标签 {key}")
        item.setdefault("kind", "legacy")
        if version == 2:
            evs = item["evidence"]
            if not isinstance(evs, list) or bool(evs) != (item["expect"] == "hit"):
                raise ValueError(f"证据与标签不符 {key}")
            pages = set()
            for ev in evs:
                src = ev.setdefault("source", raw.get("source"))
                loc = (src, ev["page"])
                anchor = canonical(ev["anchor"])
                if loc in pages or not anchor or not any(anchor in t for t in index[loc]):
                    raise ValueError(f"{key} 证据重复或不在当前索引中 {loc}，请核对语料版本")
                pages.add(loc)
        items.append(item)
    return {"version": version, "split": raw.get("split", "legacy"),
            "fingerprint": digest(items), "items": items}


def evaluate_one(it, hits, k):
    """Macro retrieval scores. Duplicate chunks consume ranks but earn no extra gain."""
    if k < 1:
        raise ValueError("K 必须大于 0")
    hits = hits[:k]
    out = {key: it[key] for key in ("id", "q", "expect", "kind")}
    out["returned"] = bool(hits)
    out["locations"] = [{"source": h["source"], "page": h["page"],
                         "start": h.get("char_start"), "score": h.get("score")} for h in hits]
    if it["expect"] == "miss":
        out["status"] = "误放行" if hits else "正确拦截"
        return out
    if "evidence" not in it:
        words = it.get("keywords", [])
        if words:
            text = canonical(hits[0]["text"]) if hits else ""
            out["keyword_coverage"] = sum(canonical(w) in text for w in words) / len(words)
        out["status"] = "有返回" if hits else "误拒"
        return out
    expected = it["evidence"]
    found = {}
    for rank, h in enumerate(hits, 1):
        for j, ev in enumerate(expected):
            if j in found or (ev["source"], ev["page"]) != (h["source"], h["page"]):
                continue
            if canonical(ev["anchor"]) in canonical(h["text"]):
                found[j] = rank
                break
    out["evidence"] = [dict(ev, rank=found.get(j)) for j, ev in enumerate(expected)]
    n = len(expected)
    out["recall"] = len(found) / n
    out["rr"] = 1 / min(found.values()) if found else 0.0
    dcg = sum(1 / math.log2(1 + rank) for rank in found.values())
    out["ndcg"] = dcg / sum(1 / math.log2(1 + rank) for rank in range(1, min(n, k)+1))
    out["status"] = ("误拒" if not hits else "未命中标注" if not found else
                     "部分命中" if len(found) < n else "完整命中")
    return out


def average(xs):
    return statistics.mean(xs) if xs else None


def summarize(results):
    pos = [r for r in results if r["expect"] == "hit"]
    neg = [r for r in results if r["expect"] == "miss"]
    scored = [r for r in pos if "recall" in r]
    return {
        "questions": len(results), "positive": len(pos), "negative": len(neg),
        "returned_positive": sum(r["returned"] for r in pos),
        "rejected_negative": sum(not r["returned"] for r in neg),
        "return_rate": average([int(r["returned"]) for r in pos]),
        "rejection_rate": average([int(not r["returned"]) for r in neg]),
        "keyword_coverage": average([r["keyword_coverage"] for r in pos if "keyword_coverage" in r]),
        "hit_at_k": average([int(r["recall"] > 0) for r in scored]),
        "full_at_k": average([int(r["recall"] == 1) for r in scored]),
        "recall_at_k": average([r["recall"] for r in scored]),
        "mrr_at_k": average([r["rr"] for r in scored]),
        "ndcg_at_k": average([r["ndcg"] for r in scored]),
    }


def compare(previous, report):
    for field in ("schema", "dataset", "corpus", "k"):
        if report[field] != previous.get(field):
            raise ValueError(f"基线 {field} 不一致，不能直接比较")
    old = {r["id"]: r for r in previous["results"]}
    changes = []
    for r in report["results"]:
        before = old[r["id"]]
        def utility(x):
            if x["expect"] == "miss":
                return (int(not x["returned"]),)
            return (x.get("recall", int(x["returned"])), x.get("ndcg", 0))
        if utility(before) != utility(r):
            changes.append({"id": r["id"], "q": r["q"],
                            "direction": "提升" if utility(r) > utility(before) else "退步",
                            "before": before["status"], "after": r["status"]})
    return {"previous": previous["summary"], "settings": previous["settings"],
            "previous_by_kind": previous.get("by_kind", {}),
            "previous_latency_ms": previous.get("latency_ms", {}), "changes": changes}
