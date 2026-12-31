"""Paired answer review on fixed responses; optional isolated Ollama run."""
import argparse
import base64
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
import re
from statistics import median
import sys
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from unittest.mock import patch
import urllib.request

from eval_holdout import sample

ROOT = Path(__file__).resolve().parents[1]
SHA = "fcb7620d354eded4489aaf0805bf841f1aefd02d2cbd3f100d60434ba760d102"
FLAGS = {"invalid", "missing", "mismatch", "conflict", "uncertain"}


def dataset():
    raw = (ROOT / "data/eval/v18_review.json").read_text("utf8")
    if sha256(raw.encode()).hexdigest() != SHA:
        raise ValueError("Frozen review fixtures changed")
    return json.loads(raw)


def cases(data, split, cmrc):
    if split == "history":
        docs, items = sample(cmrc, "fresh17")
        questions = {key: question for key, question, _, _ in items}
        for row in data[split]:
            yield row, questions[row["id"]], docs
        return
    for i, pair in enumerate(data[split], 1):
        docs = {f"{j}.txt": t for j, t in enumerate(pair["documents"])}
        sources = [dict(source=name, page=0, start=0, end=len(t)) for name, t in docs.items()]
        for kind in ("correct", "incorrect"):
            yield dict(id=f"{split}-{i}-{kind}", answer=pair[kind], sources=sources,
                       issue=pair["issue"] if kind == "incorrect" else None), pair["question"], docs


def replay(data, split, cmrc, extra):
    from answer_review import locate
    from claim_review import review
    from citation_review import annotate, check_citation
    from detail_evidence import check_targets
    from count_evidence import check_count

    rows, times = [], []
    for row, question, docs in cases(data, split, cmrc):
        answer = row["answer"]
        hits = [dict(source=s["source"], page=0, char_start=s["start"], char_end=s["end"],
                     text=docs[s["source"]][s["start"]:s["end"]]) for s in row["sources"]]

        def page(name, number):
            return docs[name] if number == 0 else None

        for repeat in range(21):
            start = perf_counter_ns()
            audit = check_citation(question, answer, hits, page)
            if audit and audit.get("append"):
                raise ValueError("Replay requires final replies")
            checks = locate(review(answer, hits), hits)
            annotate(checks, audit)
            check_targets(question, checks, hits, page)
            check_count(question, checks, hits, page)
            if extra:
                extra(question, checks, hits, page)
            elapsed = perf_counter_ns() - start
            if repeat:
                times.append(elapsed)
        for check in checks:
            for loc in check.get("locations", []):
                hit = hits[loc["n"] - 1]
                if not (hit["char_start"] <= loc["start"] < loc["end"] <= hit["char_end"]
                        and page(hit["source"], 0)[loc["start"]:loc["end"]] == loc["text"]):
                    raise ValueError("Incorrect quote offsets")
        rows.append(dict(id=row["id"], issue=row["issue"], presentation=row.get("presentation"),
                         flagged=any(c["status"] in FLAGS for c in checks),
                         reasons=[c["reason"] for c in checks if c["status"] in FLAGS]))
    errors = [r for r in rows if r["issue"]]
    return dict(total=len(rows), errors=len(errors), detected=sum(r["flagged"] for r in errors),
                false_alarms=sum(r["flagged"] for r in rows if not r["issue"]),
                p50_us=round(median(times)/1000, 1), rows=rows)


@contextmanager
def fixed_seed():
    open_url = urllib.request.urlopen

    def seeded(req, *args, **kwargs):
        if getattr(req, "full_url", "").endswith("/api/chat"):
            body = json.loads(req.data)
            body["options"]["seed"] = 700
            req.data = json.dumps(body).encode()
        return open_url(req, *args, **kwargs)

    with patch("urllib.request.urlopen", seeded):
        yield


def live(data):
    from app import create_app
    from config import Config
    from eval_answers import score
    from rag_engine import clean_text

    rows, pages, items = [], {}, []
    with TemporaryDirectory() as tmp, patch("app.setup_logging"), fixed_seed():
        cfg = replace(Config.load(Path(tmp)), model="qwen2.5-coder:7b", embed_model="bge-m3",
                      ollama_base="http://127.0.0.1:11434", top_k=3, rerank=False, bilingual=True,
                      multi_query=True, evidence_gate=True, chunk_size=500, chunk_overlap=100,
                      num_ctx=8192, min_score=.55, min_margin=.015, bm25_min=8.)
        app = create_app(cfg)
        engine = app.extensions["engine"]
        for i, case in enumerate(data["work"] + data.get("context", [])):
            if i < len(data["work"]) and case["key"] not in case["documents"][0]:
                raise ValueError("Missing reference in first document")
            for j, t in enumerate(case["documents"]):
                path = Path(tmp) / f"work-{i}-{j}.txt"
                # The indexer discards chunks shorter than 20 characters.
                t += "本条记录仅用于文档核对。"
                path.write_text(t, encoding="utf8")
                engine.add_document(path)
                pages[path.name, 0] = engine.page_text(path.name, 0)
                if pages[path.name, 0] != clean_text(t):
                    raise ValueError("Document changed during indexing")
            if i < len(data["work"]):
                items.append((case["question"], case["key"], f"work-{i}-0.txt"))
        items.extend((q, "", None) for q in data["negative"])
        for i, (q, key, name) in enumerate(items):
            t0 = perf_counter_ns()
            response = app.test_client().post("/api/chat", json=dict(message=q, rerank=False, review=True))
            answer = response.get_data(as_text=True)
            checks = []
            if response.mimetype == "application/x-ndjson":
                events = [json.loads(line) for line in answer.splitlines()]
                checks = events[-1]["checks"]
                answer = "".join(event.get("delta", "") for event in events)
            if response.status_code != 200 or not answer.strip() or "[后端错误]" in answer:
                raise RuntimeError(f"Chat failed for {i}")
            state = response.headers["X-Evidence"]
            sources = json.loads(base64.b64decode(response.headers["X-Sources"]))
            row = dict(id=i, question=q, answer=answer, sources=sources, state=state,
                       ms=round((perf_counter_ns()-t0)/1e6, 1), checks=checks,
                       refusal=state in {"insufficient", "empty"} or
                       answer.strip().rstrip("。.") == "知识库中未找到相关内容")
            ev = [dict(source=name, page=0, anchor=key)] if name else []
            item = dict(id=i, q=q, evidence=ev, expect="hit" if name else "miss")
            rows.append(score(item, row, dict(title=key, patterns=[re.escape(key)]), pages))
    pos = [r for r in rows if not r["negative"]]
    return dict(total=len(rows), anchored=sum(r["anchored"] for r in pos),
                errors=sum(not r["refusal"] and not r["ok"] for r in rows),
                refusals=sum(r["refusal"] for r in rows), false_refusals=sum(r["refusal"] for r in pos),
                key_pass=sum(r["ok"] for r in pos), cited=sum(r["cited"] for r in pos),
                joint=sum(r["ok"] and r["cited"] for r in pos),
                p50_ms=median(r["ms"] for r in rows), rows=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cmrc", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--dev", action="store_true")
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    if args.live and args.baseline and (args.root / "precision_review.py").exists():
        parser.error("For live baseline use --root pointing to V1.7")
    sys.path.insert(0, str(args.root.resolve()))
    extra = None
    if not args.baseline:
        from precision_review import check_precision
        extra = check_precision
    data = dataset()
    splits = ["history", "controls"] if args.dev else ["history", "controls", "work"]
    results = {s: replay(data, s, args.cmrc, extra) for s in splits}
    if args.live and not args.dev:
        results["live"] = live(data)
    for s, result in results.items():
        print(s, {k: v for k, v in result.items() if k != "rows"})
    with args.out.open("x", encoding="utf8") as f:
        json.dump(dict(sha256=SHA, baseline=args.baseline, results=results), f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
