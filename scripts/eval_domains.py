"""Build an isolated index from synthetic examples and compare splitting on/off."""
from dataclasses import replace
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from eval_rag import Config, ROOT, RAGEngine, compare, load_set, run
from eval_report import render


def main():
    parser = argparse.ArgumentParser(description="四领域模拟样本，临时建库，不接触默认知识库")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--stress", action="store_true", help="额外加入相近年份、产品和项目的干扰资料")
    args = parser.parse_args()
    fixtures = ROOT / "data" / "eval"
    with TemporaryDirectory() as temp:
        cfg = replace(Config.load(Path(temp)), multi_query=False, evidence_gate=True, top_k=3)
        engine = RAGEngine(cfg)
        for path in sorted((fixtures / "domains").glob("*.md")):
            engine.add_document(path)
        if args.stress:
            for path in sorted((fixtures / "distractors").glob("*.md")):
                engine.add_document(path)
        data = load_set(fixtures / "domains.json", engine._rows)
        if args.stress:
            data["split"] = "domains-stress"
        base = run(engine, data, cfg.top_k)
        engine.cfg = replace(cfg, multi_query=True)
        report = run(engine, data, cfg.top_k)
        report["comparison"] = compare(base, report)
        if run(engine, data, cfg.top_k, baseline=report)["summary"] != report["summary"]:
            raise ValueError("回放结果不一致")
    args.out.mkdir(parents=True, exist_ok=True)
    split = data["split"]
    for name, result in [(split + "-off", base), (split, report)]:
        (args.out / (name + ".json")).write_text(json.dumps(result, ensure_ascii=False, indent=2), "utf8")
        print(name, result["summary"])
    (args.out / (split + ".html")).write_text(render(report), "utf8")
    for row in report["results"]:
        if row["status"] not in ("完整命中", "正确拦截"):
            print(row["q"], row["status"], row["detail"])


if __name__ == "__main__":
    main()
