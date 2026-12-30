"""Fixed CMRC2018 sample for offline paired tests. Keep held-out answers sealed until release."""
from pathlib import Path
import argparse
from dataclasses import replace
import hashlib
import json
import re
import time
from contextlib import contextmanager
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
            pool.append((t, qs[:2], entry["title"]))
    start, count = (0, 3) if split == "dev" else (3, 10)
    if split == "fresh":
        start, count = 100, 20
    negatives = {"dev": 2, "fresh": 10}.get(split, 5)
    docs, items = {}, []
    for i, (body, qs, title) in enumerate(pool[start:start+count], start):
        name = f"cmrc-{i:03}.txt"
        if split == "titled":
            safe = re.sub(r"[^\w一-鿿 -]", "_", title).strip()[:64]
            name = f"{safe}.txt"
            if not safe or name in docs:
                raise ValueError("文档标题无效或重复")
        docs[name] = body
        for qid, q, key in qs:
            items.append((qid, q, name, key))
    # Negative controls use completely withheld articles. Check literal absence too.
    offset = {"dev":13, "fresh":120}.get(split, 23)
    for body, qs, _ in pool[offset:offset+40]:
        qid, q, key = qs[0]
        if all(key not in v for v in docs.values()):
            items.append((qid, q, None, key))
        if len(items) == 2*count + negatives:
            break
    if len(docs) != count or len(items) != 2*count + negatives:
        raise ValueError("样本数量变化")
    return docs, items


def challenge():
    # Synthetic controls. Each negative deliberately lacks a subject, field or period.
    docs = {
        "传记.txt": "沈砚，字子静，江州人。幼年爱读史书，家境清贫，成年后任教。",
        "春山纪事.txt": "是林墨所作的长篇小说。从1980年3月到1983年8月在周刊上连载。",
        "春山外传.txt": "《春山外传》主要描写村落变迁。作品于1998年再版。",
        "设备.txt": "控制器 ZX120 在2023年的采购价格为720元。控制器 ZX121 在2024年的采购价格为810元。",
        "项目.txt": "青岚工程的负责人是罗松。青岚工程计划于下月开始。"
    }
    cases = [
        ("沈砚小时候喜欢读什么书？","传记.txt","史书"),
        ("沈砚的家境如何？","传记.txt","清贫"),
        ("春山纪事的作者是谁？","春山纪事.txt","林墨"),
        ("春山纪事在什么时期连载？","春山纪事.txt","1980年3月到1983年8月"),
        ("控制器 ZX120 在2023年的采购价格是多少？","设备.txt","720"),
        ("青岚工程的负责人是谁？","项目.txt","罗松"),
    ]
    for question in ("沈砚的父亲是谁？","沈砚的出生日期是哪天？","沈砚之小时候喜欢读什么书？",
                     "春山外传的作者是谁？","春山外传在什么时期连载？","春山纪事的译者是谁？",
                     "控制器 ZX120 在2024年的采购价格是多少？","控制器 ZX122 的采购价格是多少？",
                     "青岚工程的管理费是多少？","青岚二期工程的负责人是谁？"):
        cases.append((question,None,""))
    return docs, [(f"case-{i}",*case) for i,case in enumerate(cases,1)]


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
        docs, selection = challenge() if args.split == "challenge" else sample(args.source, args.split)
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
        search = engine.search
        timings = {}

        def timed_search(*a, **kw):
            before = time.perf_counter()
            result = search(*a, **kw)
            timings["search_ms"] = round((time.perf_counter()-before)*1000, 2)
            timings["trace"] = dict(kw.get("trace") or {})
            return result

        @contextmanager
        def chat(req, *a, **kw):
            before = time.perf_counter()
            try:
                with get(req, *a, **kw) as response:
                    def stream():
                        for raw in response:
                            if b'"done":true' in raw.replace(b" ", b""):
                                last = json.loads(raw)
                                timings["load_ms"] = round(last.get("load_duration", 0) / 1e6, 2)
                            yield raw
                    yield stream()
            finally:
                timings["chat_ms"] = round((time.perf_counter()-before)*1000, 2)

        def seeded(req, *a, **kw):
            if getattr(req, "full_url", "").endswith("/api/chat"):
                payload = json.loads(req.data)
                payload["options"]["seed"] = 700
                req.data = json.dumps(payload).encode()
                return chat(req, *a, **kw)
            return get(req, *a, **kw)
        manifest = dict(split=args.split, corpus=corpus_id(engine._rows),
                        questions=digest(json.dumps([items,keys],sort_keys=True).encode()),
                        model=cfg.model, embed=cfg.embed_model, seed=700, top_k=cfg.top_k)
        with args.out.open("x",encoding="utf8") as f, patch("urllib.request.urlopen", seeded):
            print(json.dumps(manifest),file=f,flush=True)
            for it in items:
                timings.clear()
                with patch.object(engine, "search", timed_search):
                    row = ask(app,it)
                if "search_ms" not in timings:
                    raise RuntimeError("检索未完成")
                if getattr(args,"repeat",False):
                    before = time.perf_counter()
                    search(it["q"], rerank=False)
                    timings["repeat_search_ms"] = round((time.perf_counter()-before)*1000, 2)
                row.update(timings)
                r = score(it,row,keys.get(it["id"]),pages)
                r["refusal"] = row["state"] in {"insufficient","empty"} or row["answer"].strip().rstrip("。.") == "知识库中未找到相关内容"
                print(json.dumps(r,ensure_ascii=False),file=f,flush=True)
        print(args.split,len(items),manifest["corpus"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split",choices=["dev","holdout","regression","titled","fresh","challenge"])
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--repeat", action="store_true", help="另测一次相同检索，不重复生成")
    run(parser.parse_args())
