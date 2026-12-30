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


HOLDOUT17_SHA = "2e5e2492930a172de504829e8987ce053d8657f9e7695a32c15568ade69e6412"


def frozen_sample(raw):
    path = ROOT / "data" / "eval" / "v17_holdout.json"
    manifest = path.read_text("utf8")
    if digest(manifest.encode()) != HOLDOUT17_SHA:
        raise ValueError("holdout17 清单已改变")
    fixed = json.loads(manifest)
    articles = {d["id"]: d["paragraphs"][0] for d in json.loads(raw)["data"]}
    docs, items, indexed = {}, [], {}
    for i, doc in enumerate(fixed["documents"]):
        key = doc["article"]
        text = articles[key]["context"]
        if digest(text.encode()) != doc["sha256"]:
            raise ValueError("文章指纹不符")
        if doc["in_library"]:
            indexed[key] = f"holdout-{i:02}.txt"
            docs[indexed[key]] = text
    for row in fixed["questions"]:
        name = indexed.get(row["article"])
        if not name and any(row["answer"] in t for t in docs.values()):
            raise ValueError("负例答案出现在库内")
        items.append((row["id"], row["question"], name, row["answer"]))
    return docs, items


def sample(path, split):
    raw = path.read_bytes()
    if digest(raw) != SHA:
        raise ValueError("CMRC2018 dev 文件与冻结版本不符")
    if split == "holdout17":
        return frozen_sample(raw)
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
    if split == "unseen":
        start, count = 180, 20
    if split == "audit":
        start, count = 270, 20
    if split == "verify":
        start, count = 350, 20
    if split == "efficiency":
        start, count = 450, 20
    if split == "fresh17":
        start, count = 470, 20
    if split == "fresh16":
        start, count = 560, 20
    if split == "fresh15":
        start, count = 500, 20
    if split == "fresh14":
        start, count = 50, 20
    if split == "reserve13":
        start, count = 310, 20
    if split == "fresh13":
        start, count = 400, 20
    if split == "final12":
        start, count = 220, 20
    if split == "conditions":
        start, count = 140, 20
    if split == "window":
        start, count = 530, 20
    negatives = {"fresh17": 10, "fresh16": 10, "fresh15": 10, "fresh14": 10, "reserve13": 10, "fresh13": 10, "final12": 10, "conditions": 10, "window": 10, "efficiency": 10, "verify": 10, "dev": 2, "audit": 10, "unseen": 10, "fresh": 10}.get(split, 5)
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
    offset = {"fresh17": 580, "fresh16": 35, "fresh15": 250, "fresh14":70, "reserve13":330, "fresh13":420, "final12":240, "conditions":160, "window":550, "efficiency":490, "verify":390, "dev":13, "audit":300, "unseen":200, "fresh":120}.get(split, 23)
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


def scope_controls():
    """Development controls. Every negative lacks an unambiguous scoped answer."""
    docs = {
        "海堤.txt": "青屿高速东段全长31公里，西段全长46公里。青屿高速北段还在规划。",
        "铁路.txt": "云岚铁路全长218公里，其中南段长76公里。邻近的临江铁路全长93公里。",
        "隧道.txt": "石门隧道全长8.2公里。石门隧道全长9.1公里。",
        "沿江.txt": "白河公路，西段长9公里。白河公路全长57公里。",
        "桥梁.txt": "柳湾大桥计划于明年竣工，用钢约42吨。桥面已完成铺装。",
        "民俗.txt": "云灯，在岭南地区称彩盏，在海东地区称为风灯。河灯在岭南地区称水灯。",
        "俗称.txt": "石鼓在江北地区称为雷鼓。石鼓在江北地区又称天鼓。",
        "石雕.txt": "青石像在湖西地区展出。在岭南地区展出的木雕称为山神。",
        "采购.txt": "控制器 AT-210 在2023年的采购价格为450元，2024年采购价格为470元。控制器 AT-211 在2024年的采购价格为530元。",
        "批次.txt": "控制器 MX110 在2024年的售价为790元，采购价格为620元。控制器 MX110 在2025年的售价为860元。",
        "库存.txt": "控制器 PX210 在2024年的采购价格为690元。控制器 PX210 在2024年的采购价格为710元。",
    }
    cases = [
        ("云岚铁路全长多少公里？", "铁路.txt", "218公里"),
        ("青屿高速东段全长多少公里？", "海堤.txt", "31公里"),
        ("白河公路的总长是多少公里？", "沿江.txt", "57公里"),
        ("云灯在海东地区被称为什么？", "民俗.txt", "风灯"),
        ("河灯在岭南地区叫什么？", "民俗.txt", "水灯"),
        ("控制器 AT-211 在2024年的采购价格是多少？", "采购.txt", "530元"),
        ("控制器 MX110 在2024年的售价是多少？", "批次.txt", "790元"),
        ("控制器 MX110 在2024年的采购价格是多少？", "批次.txt", "620元"),
    ]
    for q in ("青屿高速全长多少公里？", "青屿高速北段全长多少公里？", "石门隧道总长多少公里？",
              "柳湾大桥全长多少公里？", "云灯在江北地区被称为什么？", "石鼓在江北地区叫什么？",
              "青石像在岭南地区称为什么？", "河灯在海东地区称为什么？",
              "控制器 AT-211 在2023年的采购价格是多少？", "控制器 MX110 在2025年的采购价格是多少？",
              "控制器 PX210 在2024年的采购价格是多少？", "控制器 AT-210 在2023年的售价是多少？"):
        cases.append((q, None, ""))
    return docs, [(f"scope-{i}", *case) for i, case in enumerate(cases, 1)]


def reading_controls():
    docs = {
        "山果.txt": "岩梨，又称冬梨，俗名石梨、黄梨。另一种野果名叫松果。",
        "花卉.txt": "银露花俗名为雪灯、星盏。银露草俗名为月草。",
        "工艺.txt": "桦木用于制造家具。桦木是制作滑板的重要原材料。",
        "纸坊.txt": "青竹用于制造竹筐。青竹也是生产竹纸的一种重要材料。",
        "木材.txt": "杉木用于制作木箱。松木是制作托盘的重要原材料。",
        "村志.txt": "沙桃俗名为甜桃。沙桃俗名为山桃。",
        "玻璃.txt": "沙岩是制作石板的重要材料。沙岩是制作玻璃的重要材料。",
        "记录.txt": "夏蕉俗名尚未确定。青藤不是制作草纸的重要原材料。",
        "山林.txt": "山岩梨俗名为石果。紫茎花生长在深山。",
    }
    cases = [
        ("岩梨有哪些俗名？", "山果.txt", "石梨、黄梨"),
        ("银露花的俗名是什么？", "花卉.txt", "雪灯、星盏"),
        ("银露草有什么俗名？", "花卉.txt", "月草"),
        ("桦木是制造什么的重要材料？", "工艺.txt", "滑板"),
        ("青竹是制作什么的重要原材料？", "纸坊.txt", "竹纸"),
        ("松木是制作什么的重要材料？", "木材.txt", "托盘"),
    ]
    docs = {name: body + "本记录供资料核对使用。" for name, body in docs.items()}
    for q in ("杉木是制作什么的重要材料？", "沙桃有哪些俗名？", "沙岩是制作什么的重要材料？",
              "夏蕉有哪些俗名？", "青藤是制造什么的重要材料？", "紫茎花有哪些俗名？"):
        cases.append((q, None, ""))
    return docs, [(f"reading-{i}", *case) for i, case in enumerate(cases, 1)]


def run(args):
    from answer_diagnostics import boundary_review, diagnose
    from revision_controls import revision_controls
    from name_controls import name_controls
    from count_controls import count_controls
    root = args.root.resolve()
    sys.path[:0] = [str(root), str(root/"scripts")]
    from eval_answers import Config, create_app, ask, score, load_set, EVAL
    from evidence_eval import corpus_id, canonical
    from eval_public import materials
    from rag_engine import clean_text
    if args.split == "regression":
        paths = list(materials(args.source))
    elif args.split == "names":
        docs, selection = name_controls()
    elif args.split == "counts":
        docs, items, keys = count_controls()
    elif args.split == "versions":
        docs, items, keys = revision_controls()
    else:
        docs, selection = (reading_controls() if args.split == "reading" else
                           scope_controls() if args.split == "scope" else
                           challenge() if args.split == "challenge" else sample(args.source, args.split))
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
        elif args.split not in ("versions", "counts"):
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
                            if "first_ms" not in timings and raw.strip() and json.loads(raw).get("message", {}).get("content"):
                                timings["first_ms"] = round((time.perf_counter()-started)*1000, 2)
                            if b'"done":true' in raw.replace(b" ", b""):
                                last = json.loads(raw)
                                for name in ("prompt_eval_count", "eval_count", "eval_duration", "prompt_eval_duration"):
                                    timings[name] = last.get(name)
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
        mode = getattr(args, "resource_mode", None)
        if mode:
            if root != ROOT:
                raise ValueError("显式指定上下文模式需使用当前版本")
            manifest["resource_mode"] = mode
        with args.out.open("x",encoding="utf8") as f, patch("urllib.request.urlopen", seeded):
            print(json.dumps(manifest),file=f,flush=True)
            for it in items:
                timings.clear()
                started = time.perf_counter()
                with patch.object(engine, "search", timed_search):
                    row = ask(app, it, resource_mode=mode) if mode else ask(app, it)
                if "search_ms" not in timings:
                    raise RuntimeError("检索未完成")
                if getattr(args,"repeat",False):
                    before = time.perf_counter()
                    search(it["q"], rerank=False)
                    timings["repeat_search_ms"] = round((time.perf_counter()-before)*1000, 2)
                row.update(timings)
                r = score(it,row,keys.get(it["id"]),pages)
                r["refusal"] = row["state"] in {"insufficient","empty"} or row["answer"].strip().rstrip("。.") == "知识库中未找到相关内容"
                # Keep original labels and exact legacy score for paired replay.
                if args.split not in ("regression", "versions", "counts"):
                    key = canonical(r["expected"]).replace(",", "")
                    answer = canonical(r["answer"]).replace(",", "").replace("*", "")
                    r["normalized_ok"] = r["ok"] if r["negative"] else not r["refusal"] and key in answer
                r["diagnostics"] = diagnose(r)
                if boundary_review(it, r, pages):
                    r["diagnostics"].append("boundary_review")
                print(json.dumps(r,ensure_ascii=False),file=f,flush=True)
        print(args.split,len(items),manifest["corpus"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("split",choices=["dev","holdout","regression","titled","fresh","challenge","scope","unseen","audit","reading","verify","efficiency","window","conditions","versions","final12","fresh13","reserve13","fresh14","fresh15","counts","fresh16","names","fresh17","holdout17"])
    parser.add_argument("source",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("--root",type=Path,default=ROOT)
    parser.add_argument("--resource-mode", choices=["auto","compact","off"], help="只对当前版本显式指定上下文模式")
    parser.add_argument("--repeat", action="store_true", help="另测一次相同检索，不重复生成")
    run(parser.parse_args())
