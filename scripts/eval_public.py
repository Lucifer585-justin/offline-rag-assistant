"""Rebuild an isolated public benchmark and compare both retrieval modes."""
import argparse
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import tempfile
import time
import urllib.request

from eval_rag import Config, RAGEngine, ROOT, compare, load_set, run
from eval_report import render
from neural_rank import score_pairs

EVAL = ROOT / "data" / "eval"
MAX_BYTES = 10 * 1024 * 1024


def materials(folder, download=False):
    sources = json.loads((EVAL / "public_sources.json").read_text("utf-8"))
    for name, info in sorted(sources.items(), key=lambda it: it[0].casefold()):
        if Path(name).name != name or not name.endswith(".pdf"):
            raise ValueError("无效的文档名")
        path = folder / name
        if download:
            if not info["url"].startswith("https://"):
                raise ValueError("来源必须使用 HTTPS")
            with urllib.request.urlopen(info["url"], timeout=90) as response:
                if not response.geturl().startswith("https://"):
                    raise ValueError("来源重定向异常")
                raw = response.read(MAX_BYTES + 1)
        else:
            with path.open("rb") as stream:
                raw = stream.read(MAX_BYTES + 1)
        if len(raw) > MAX_BYTES or hashlib.sha256(raw).hexdigest() != info["sha256"]:
            raise ValueError(f"{name} 与标注版本不同，停止评测")
        if download:
            with path.open("xb") as stream:
                stream.write(raw)
        yield path


def benchmark(engine):
    data = load_set(EVAL / "public.json", engine._rows)
    engine.embed(["warmup"])
    engine.cfg = replace(engine.cfg, rerank=False)
    before = run(engine, data, 3)
    engine.cfg = replace(engine.cfg, rerank=True)
    start = time.perf_counter()
    score_pairs(engine.cfg.rerank_dir, [("本机预热", "本机模型预热")])
    warmup = time.perf_counter() - start
    after = run(engine, data, 3)
    after["warmup_s"] = round(warmup, 3)
    after["comparison"] = compare(before, after)
    if run(engine, data, 3, baseline=after)["summary"] != after["summary"]:
        raise RuntimeError("回放结果与实测不一致")
    return before, after


def main():
    parser = argparse.ArgumentParser(description="在临时知识库中实测公开 PDF，需本地 Ollama 和重排模型")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--docs", type=Path, help="已经下载好的 8 份 PDF 所在目录")
    mode.add_argument("--download", action="store_true", help="从公开来源下载至临时目录")
    parser.add_argument("--out", type=Path, required=True, help="新建的报告目录")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("报告目录已存在，请另选新目录")
    with tempfile.TemporaryDirectory(prefix="offline-rag-public-") as temp:
        root = Path(temp)
        cfg = Config.load(root)
        if cfg.rerank_dir == root / "models" / "bge-reranker-base":
            cfg = replace(cfg, rerank_dir=ROOT / "models" / "bge-reranker-base")
        engine = RAGEngine(cfg)
        for path in list(materials(args.docs or root, args.download)):
            print(engine.add_document(path), flush=True)
        before, after = benchmark(engine)
    args.out.mkdir(parents=True)
    for name, report in (("before-public", before), ("public", after)):
        (args.out / f"{name}.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf-8")
        print(name, report["summary"], report["latency_ms"])
    (args.out / "public.html").write_text(render(after), "utf-8")


if __name__ == "__main__":
    main()
