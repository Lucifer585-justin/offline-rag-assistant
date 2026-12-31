"""Frozen multi-page PDF evaluation via the actual importer and /api/chat."""
import argparse
import base64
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

import pymupdf
from eval_review import fixed_seed

ROOT = Path(__file__).resolve().parents[1]
SHA = "52b2f91c510cf2d88ea72824739b54305c1dd67aeebe8ed08c1bbdb8af19ead8"


def material(split, path):
    raw = (ROOT / "data/eval/v20_revisions.json").read_text("utf8")
    if sha256(raw.encode()).hexdigest() != SHA:
        raise ValueError("Frozen contract set changed")
    spec = json.loads(raw)
    group = spec[split]
    pages = {}
    with pymupdf.open() as pdf:
        for n in range(1, spec["pages"] + 1):
            line = group["pages"].get(str(n), "")
            footer = spec["filler"].format(page=n)
            page = pdf.new_page()
            if line:
                page.insert_text((30, 60), line, fontname="china-s", fontsize=10)
            page.insert_text((30, 150), footer, fontname="china-s", fontsize=10)
            pages[n] = (line + "\n" + footer).strip()
        pdf.save(path)
    return pages, group["cases"]


def ask(app, engine, pages, case, first_only):
    q, key, required = case
    retrieved = []
    search = engine.search

    def observe(*args, **kwargs):
        hits, best = search(*args, **kwargs)
        if first_only:
            hits = hits[:1]
        retrieved.extend(h["page"] for h in hits)
        return hits, best

    with patch.object(engine, "search", observe):
        start = perf_counter_ns()
        resp = app.test_client().post("/api/chat", json=dict(message=q, review=True, rerank=False))
        answer = resp.get_data(as_text=True)
        ms = round((perf_counter_ns() - start) / 1e6, 2)
    checks = []
    if resp.mimetype == "application/x-ndjson":
        events = [json.loads(s) for s in answer.splitlines()]
        answer = "".join(e.get("delta", "") for e in events)
        checks = events[-1]["checks"]
    if resp.status_code != 200 or not answer.strip() or "[后端错误]" in answer:
        raise RuntimeError(q)
    refs = json.loads(base64.b64decode(resp.headers["X-Sources"]))
    refused = (resp.headers["X-Evidence"] in ("empty", "insufficient")
               or answer.strip().rstrip("。.") == "知识库中未找到相关内容")
    numbers = set(map(int, re.findall(r"\[(\d+)\]", answer)))
    returned, cited = set(), set()
    for ref in refs:
        n = ref["page"]
        text = pages[n][ref["start"]:ref["end"]]
        if ref["source"] != "contract.pdf" or not text or text[:120].replace("\n", " ") != ref["preview"]:
            raise ValueError("Bad reference")
        if n in required and pages[n].split("\n")[0].split("。")[0] + "。" in text:
            returned.add(n)
            if ref["n"] in numbers:
                cited.add(n)
    if not refused:
        for c in checks:
            for loc in c.get("locations", []):
                ref = refs[loc["n"]-1]
                if not (ref["start"] <= loc["start"] < loc["end"] <= ref["end"]
                        and pages[ref["page"]][loc["start"]:loc["end"]] == loc["text"]):
                    raise ValueError("Bad location")
    # A reply that merely lists both amounts does not resolve the applicable value.
    plain = re.sub(r"\[\d+\]|\s", "", answer)
    quantity = (r"(?:每[年月日次])?(?:大约|约为?|近|至少|至多|不少于|不超过|不低于|不高于|低于|超过|高于)?"
                r"-?\d+(?:\.\d+)?(?:亿元|万元|元|升|吨|%|％)?(?:左右|以上|以下|以内)?")
    ok = bool(key and not refused and re.findall(quantity, plain) == [key])
    return dict(question=q, key=key, required=required, retrieved=retrieved, answer=answer,
                sources=refs, checks=checks, refused=refused, ok=ok, ms=ms,
                initial=bool(key and set(required) <= set(retrieved)),
                returned=bool(key and set(required) <= returned),
                cited=bool(key and set(required) <= cited and numbers <= {s["n"] for s in refs}))


def run(split, first_only):
    from app import create_app
    from config import Config

    with TemporaryDirectory() as tmp, patch("app.setup_logging"), fixed_seed():
        cfg = replace(Config.load(Path(tmp)), model="qwen2.5-coder:7b", embed_model="bge-m3",
                      ollama_base="http://127.0.0.1:11434", top_k=3, rerank=False, bilingual=True,
                      multi_query=True, evidence_gate=True, chunk_size=500, chunk_overlap=100,
                      num_ctx=8192, min_score=.55, min_margin=.015, bm25_min=8.)
        app = create_app(cfg)
        engine = app.extensions["engine"]
        path = Path(tmp) / "contract.pdf"
        pages, cases = material(split, path)
        info = engine.add_document(path)
        if any(engine.page_text(path.name, n) != t for n, t in pages.items()):
            raise ValueError("PDF text did not survive indexing")
        rows = [ask(app, engine, pages, c, first_only) for c in cases]
    return dict(pages=len(pages), chunks=info["chunks"], total=len(rows),
                positive=sum(bool(r["key"]) for r in rows),
                errors=sum(not r["refused"] and not r["ok"] for r in rows),
                false_accepts=sum(not r["key"] and not r["refused"] for r in rows),
                refusals=sum(r["refused"] for r in rows),
                joint=sum(r["ok"] and r["cited"] for r in rows),
                p50_ms=round(median(r["ms"] for r in rows), 2),
                **{k: sum(r[k] for r in rows) for k in ("initial", "returned", "cited", "ok")},
                rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("dev", "holdout"))
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--first-only", action="store_true",
                        help="Simulate a single retrieved passage while retaining three citation slots")
    args = parser.parse_args()
    sys.path.insert(0, str(args.root.resolve()))
    import app
    if Path(app.__file__).resolve().parent != args.root.resolve():
        parser.error("Unexpected app module")
    report = run(args.split, args.first_only)
    print({k: v for k, v in report.items() if k != "rows"})
    with args.out.open("x", encoding="utf8") as f:
        json.dump(dict(sha256=SHA, split=args.split, first_only=args.first_only, **report), f, ensure_ascii=False, indent=2)
