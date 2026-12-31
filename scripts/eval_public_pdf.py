"""Real, whole PDF files. The only network used during evaluation is local Ollama."""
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
from time import perf_counter
from unittest.mock import patch
from urllib.request import Request, urlopen

import pymupdf
from eval_review import fixed_seed

ROOT = Path(__file__).resolve().parents[1]
SHA = "bf33887e4b46b8690cc9f084b7f3fe4273810445f706ebe0f78f84446808b179"


def material(folder, split):
    raw = (ROOT / "data/eval/v22_public.json").read_text("utf8")
    if sha256(raw.encode()).hexdigest() != SHA:
        raise ValueError("changed manifest")
    for name, doc in json.loads(raw).items():
        if split not in (doc["split"], "fetch"):
            continue
        path = folder / name
        if split == "fetch" and not path.exists():
            folder.mkdir(exist_ok=True, parents=True)
            request = Request(doc["url"], headers={"User-Agent": "Mozilla/5.0 (compatible; offline-rag-assistant/2.2)"})
            with urlopen(request, timeout=60) as res:
                data = res.read(16_000_000)
            if sha256(data).hexdigest() != doc["sha256"]:
                raise ValueError(f"{name}: upstream PDF differs from frozen version")
            with path.open("xb") as f:
                f.write(data)
        if sha256(path.read_bytes()).hexdigest() != doc["sha256"]:
            raise ValueError(f"{name}: wrong checksum")
        with pymupdf.open(path) as pdf:
            if len(pdf) != doc["pages"]:
                raise ValueError(name)
        yield path, doc


def support(parts, markers):
    """Do not bridge gaps in a row by concatenating separate snippets."""
    for text in parts:
        compact = re.sub(r"\s", "", text)
        for m in markers:
            _, match, compact = compact.partition(re.sub(r"\s", "", m))
            if not match:
                break
        else:
            return bool(markers)
    return False


def amount(answer, key, question):
    # Strict single value in the requested scale. This is not semantic grading.
    s = re.sub(r"\[\d+\]|(?<=\d),(?=\d{3})|\s", "", answer)
    s = re.sub(r"(?:19|20)\d\d财?年|第\d+段", "", s)
    if "百万美元" in question:
        if re.search(r"亿|千美元|万亿美元|(?<!百万)美元|%|人民币|\d(?:\.\d+)?[万千]", s):
            return False
        return re.findall(r"-?\d+(?:\.\d+)?", s) == [key]
    s = re.sub(r"[A-Za-z]+\d+(?:-[A-Za-z]+\d+)?", "", s)
    s = s.replace("一萬三千", "13000").replace("四百", "400")
    s = re.sub(r"[一二三四五六七八九](?=[個个])", lambda m: str("一二三四五六七八九".index(m[0])+1), s)
    return bool(re.search(rf"(?<![\d.\-]){key}(?!\d|\.\d)", s))


def ask(app, engine, path, doc, case):
    q, key, *markers = case
    n = doc["page"]
    page = engine.page_text(path.name, n) or ""
    hits = []
    original = engine.search

    def observe(*args, **kwargs):
        found, best = original(*args, **kwargs)
        hits.extend(dict(h) for h in found)
        return found, best

    with patch.object(engine, "search", observe):
        client = app.test_client()
        start = perf_counter()
        r = client.post("/api/chat", json=dict(message=q, review=True, rerank=False))
        answer = r.get_data(as_text=True)
        ms = round((perf_counter() - start) * 1000, 2)
    if r.mimetype == "application/x-ndjson":
        answer = "".join(json.loads(line).get("delta", "") for line in answer.splitlines())
    if r.status_code != 200 or not answer.strip() or "[后端错误]" in answer:
        raise RuntimeError(q)
    refs = json.loads(base64.b64decode(r.headers["X-Sources"]))
    numbers = set(map(int, re.findall(r"\[(\d+)\]", answer)))
    texts, misaligned = {}, []
    for ref in refs:
        a, b = ref["start"], ref["end"]
        raw = engine.page_text(path.name, ref["page"]) or ""
        if (ref["source"] != path.name or not 0 <= a < b <= len(raw)
                or raw[a:b][:120].replace("\n", " ") != ref["preview"]):
            misaligned.append(ref["n"])
            continue
        if ref["page"] == n:
            texts[ref["n"]] = raw[a:b]
    refused = (r.headers["X-Evidence"] in ("empty", "insufficient")
               or answer.strip().rstrip("。.") == "知识库中未找到相关内容")
    ok = bool(key and not refused and amount(answer, key, q))
    cited = (numbers <= {s["n"] for s in refs} and
             support([t for i, t in texts.items() if i in numbers], markers))
    return dict(document=path.name, question=q, key=key, answer=answer, ms=ms, refused=refused,
                misaligned=misaligned, ok=ok, cited=cited, joint=cited and ok, extracted=support([page], markers),
                page_hit=bool(key and any(h["page"] == n for h in hits)),
                initial=support([h["text"] for h in hits if h["page"] == n], markers),
                returned=support(texts.values(), markers), sources=refs,
                candidates=[[h["page"], h["char_start"], h["char_end"]] for h in hits],
                context=json.loads(r.headers["X-Ctx"]))


def run(files):
    from app import create_app
    from config import Config

    rows, chunks = [], {}
    for path, doc in files:
        with TemporaryDirectory() as tmp, patch("app.setup_logging"), fixed_seed():
            cfg = replace(Config.load(Path(tmp)), model="qwen2.5-coder:7b", embed_model="bge-m3",
                          ollama_base="http://127.0.0.1:11434", top_k=3, rerank=False, bilingual=True,
                          multi_query=True, evidence_gate=True, chunk_size=500, chunk_overlap=100,
                          num_ctx=8192, min_score=.55, min_margin=.015, bm25_min=8.)
            app = create_app(cfg)
            engine = app.extensions["engine"]
            chunks[path.name] = engine.add_document(path)["chunks"]
            for case in doc["cases"]:
                row = ask(app, engine, path, doc, case)
                rows.append(row)
                print(path.name, len(rows), row["answer"][:100], flush=True)
    return dict(chunks=chunks, total=len(rows), misaligned=sum(len(r["misaligned"]) for r in rows), positive=sum(bool(r["key"]) for r in rows),
                errors=sum(not r["refused"] and not r["ok"] for r in rows),
                false_accepts=sum(not r["key"] and not r["refused"] for r in rows),
                p50_ms=round(median(r["ms"] for r in rows), 2),
                **{k: sum(r[k] for r in rows) for k in ("extracted", "page_hit", "initial", "returned",
                                                         "ok", "cited", "joint", "refused")}, rows=rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("split", choices=("fetch", "dev", "holdout"))
    parser.add_argument("folder", type=Path)
    parser.add_argument("out", type=Path, nargs="?")
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    files = list(material(args.folder, args.split))
    print("Verified", len(files), "files", flush=True)
    if args.split != "fetch":
        if not args.out or args.out.exists():
            parser.error("Choose an unused output file")
        sys.path.insert(0, str(args.root.resolve()))
        import app
        if Path(app.__file__).resolve().parent != args.root.resolve():
            parser.error("Unexpected app module")
        report = run(files)
        print({k: v for k, v in report.items() if k != "rows"})
        with args.out.open("x", encoding="utf8") as f:
            json.dump(dict(sha256=SHA, split=args.split, pymupdf=pymupdf.VersionBind, **report),
                      f, ensure_ascii=False, indent=2)
