"""Fixed CMRC2018 sample for offline paired tests. Keep held-out answers sealed until release."""
from pathlib import Path
import argparse
from dataclasses import replace
import hashlib
import json
import re
import shutil
import sys
import tempfile
from unittest.mock import patch
import urllib.request

ROOT = Path(__file__).resolve().parents[1]
SHA = "e9ff74231f05c230c6fa88b84441ee334d97234cbb610991cd94b82db00c7f1f"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def sample(path, split):
    raw = path.read_bytes()
    if digest(raw) != SHA:
        raise ValueError("CMRC2018 dev 文件与冻结版本不符")
    entries = sorted(json.loads(raw)["data"], key=lambda x: digest(("offline07|" + x["id"]).encode()))
    pool, seen = [], set()
    for entry in entries:
        title = re.sub(r"[\s（(].*", "", entry["title"]).casefold()
        p = entry["paragraphs"][0]
        t = p["context"]
        if not title or title in seen or not 250 <= len(t) <= 1000:
            continue
        qs = []
        for q in p["qas"]:
            values = [a["text"].strip() for a in q["answers"]]
            # Require consensus and one unambiguous location for source coverage.
            if len(set(values)) == 1 and 2 <= len(values[0]) <= 24 and t.count(values[0]) == 1:
                qs.append((q["id"], q["question"], values[0]))
        if len(qs) >= 2:
            seen.add(title)
            pool.append((t, qs[:2]))
    start, count = (0, 3) if split == "dev" else (3, 10)
    docs, items = {}, []
    for i, (body, qs) in enumerate(pool[start:start+count], start):
        name = f"cmrc-{i:03}.txt"
        docs[name] = body
        for qid, q, key in qs:
            items.append((qid, q, name, key))
    # Negative controls use completely withheld articles. Check literal absence too.
    for body, qs in pool[13 if split == "dev" else 23:23 if split == "dev" else None]:
        qid, q, key = qs[0]
        if all(key not in v for v in docs.values()):
            items.append((qid, q, None, key))
        if len(items) == 2*count + (2 if split == "dev" else 5):
            break
    if len(docs) != count or len(items) != (8 if split == "dev" else 25):
        raise ValueError("样本数量变化")
    return docs, items


def run(args):
    root = args.root.resolve()
    sys.path[:0] = [str(root), str(root/"scripts")]
    from eval_answers import Config, create_app, ask, score, load_set, EVAL
    from evidence_eval import corpus_id
    from eval_public import materials
    from rag_engine import clean_text
    if args.split == "regression":
        paths = list(materials(args.source))
    else:
        docs, selection = sample(args.source, args.split)
    with tempfile.TemporaryDirectory() as tmp, patch("app.setup_logging"):
        cfg = replace(Config.load(Path(tmp)), model="qwen2.5-coder:7b", embed_model="bge-m3",
                      ollama_base="http://127.0.0.1:11434", top_k=3, rerank=False, bilingual=True,
                      multi_query=True, evidence_gate=True, chunk_size=500, chunk_overlap=100,
                      num_ctx=8192, min_score=.55, min_margin=.015, bm25_min=8.)
        app = create_app(cfg)
        engine = app.extensions["engine"]
        if args.split != "regression":
            paths = []
            for name, t in docs.items():
                path = Path(tmp)/name
                path.write_text(t, "utf8")
                paths.append(path)
        for path in paths:
            engine.add_document(path)
        if args.split == "regression":
            items = [it for stem in ("public", "transfer")
                     for it in load_set(EVAL/(stem+".json"), engine._rows)["items"]]
            keys = json.loads((EVAL/"answer_keys.json").read_text("utf8"))
        else:
            items, keys = [], {}
            for qid, q, name, key in selection:
                ev = []
                if name:
                    t = clean_text(docs[name])
                    k = t.index(key)
                    ev = [dict(source=name, page=0, anchor=t[max(0,k-12):k+len(key)+12])]
                items.append(dict(id=qid, q=q, expect="hit" if name else "miss", evidence=ev))
                keys[qid] = dict(title=key, patterns=[re.escape(re.sub(r"[\s,]", "", key.casefold()))])
        pages = {(e["source"], e["page"]):engine.page_text(e["source"], e["page"])
                 for it in items for e in it["evidence"]}
        get = urllib.request.urlopen
        def seeded(req, *a, **kw):
            if getattr(req, "full_url", "").endswith("/api/chat"):
                payload = json.loads(req.data)
                payload["options"]["seed"] = 700
                req.data = json.dumps(payload).encode()
            return get(req, *a, **kw)
        manifest = dict(split=args.split, corpus=corpus_id(engine._rows),
                        questions=digest(json.dumps([items,keys],sort_keys=True).encode()),
                        model=cfg.model, embed=cfg.embed_model, seed=700, top_k=cfg.top_k)
        with args.out.open("x",encoding="utf8") as f, patch("urllib.request.urlopen", seeded):
            print(json.dumps(manifest),file=f,flush=True)
            for it in items:
                row = ask(app,it)
                r = score(it,row,keys.get(it["id"]),pages)
                r["refusal"] = row["state"] in {"insufficient","empty"} or row["answer"].strip().rstrip("。.") == "知识库中未找到相关内容"
                print(json.dumps(r,ensure_ascii=False),file=f,flush=True)
        print(args.split,len(items),manifest["corpus"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split",choices=["dev","holdout","regression"])
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--root",type=Path,default=ROOT)
    run(parser.parse_args())
