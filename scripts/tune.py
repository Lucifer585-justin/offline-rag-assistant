"""Scan development questions only. The held-out set is never loaded here."""
import itertools
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from config import Config
from rag_engine import RAGEngine
from evidence_eval import evaluate_one, load_set, summarize


class TuningEngine(RAGEngine):
    """Reuse query vectors across the grid, not retrieval results."""
    def embed(self, texts, timeout=300):
        key = tuple(texts)
        if key not in self.vectors:
            self.vectors[key] = super().embed(texts, timeout)
        return self.vectors[key]


def main():
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    cfg = Config.load()
    if not cfg.kb_path.is_file() or cfg.top_k < 1:
        sys.exit("请检查默认知识库及 RAG_TOP_K 设置")
    engine = TuningEngine(cfg)
    engine.vectors = {}
    if not engine.ready:
        sys.exit("请先在默认库中建立教材索引")
    with engine._conn() as conn:
        model = conn.execute("SELECT value FROM meta WHERE key='embed_model'").fetchone()
    if model and model[0] != cfg.embed_model:
        sys.exit("当前向量模型与建库模型不一致")
    data = load_set(ROOT / "data" / "eval" / "dev.json", engine._rows)
    if data["split"] != "dev" or data["version"] != 2:
        sys.exit("只允许使用带证据的开发集调参")
    rows = []
    for score, margin, bm in itertools.product(
            [.50, .55, .60, .65], [.015, .030, .050], [2.5, 5.0, 8.0]):
        engine.cfg = replace(cfg, min_score=score, min_margin=margin, bm25_min=bm)
        summary = summarize([evaluate_one(it, engine.search(it["q"])[0], cfg.top_k)
                             for it in data["items"]])
        recall, reject = summary["recall_at_k"], summary["rejection_rate"]
        rows.append((score, margin, bm, recall, reject, .45 * recall + .55 * reject))
    print(f"dev | {len(data['items'])} 题 | K={cfg.top_k} | 仅给出建议，不修改应用参数")
    print("min_score  margin  bm25  证据召回  负例拦截  加权")
    for s, m, b, rec, rej, weight in sorted(rows, key=lambda r: -r[-1])[:12]:
        print(f"{s:9.2f} {m:7.3f} {b:5.1f} {rec:8.1%} {rej:8.1%} {weight:8.1%}")


if __name__ == "__main__":
    main()
