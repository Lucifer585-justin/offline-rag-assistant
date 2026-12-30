import json
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from evidence_eval import compare, evaluate_one, load_set, summarize
from eval_report import render
from eval_rag import run


def chunk(page=1, text="证 据Ａ", src="a"):
    return {"source": src, "page": page, "text": text}


def example():
    return {"q": "<script>x</script>", "expect": "hit", "id": "t1", "kind": "multi",
            "evidence": [{"source": "a", "page": p, "anchor": "证据a"} for p in (1, 2)]}


def benchmark():
    cfg = SimpleNamespace(embed_model="test", min_score=.5, min_margin=.01, bm25_min=1)
    engine = SimpleNamespace(cfg=cfg, _rows=[chunk()], search=lambda q, top_k: ([chunk()], 1))
    return run(engine, {"version": 2, "split": "unit", "items": [example()]}, 3)


class EvalTests(unittest.TestCase):
    def test_unrelated_is_not_recall(self):
        row = evaluate_one(example(), [chunk(3), chunk(1, "噪声"), chunk(src="b")], 3)
        self.assertTrue(row["returned"])
        self.assertEqual(row["recall"], 0)
        self.assertEqual(row["rr"], 0)

    def test_duplicate_not_rewarded(self):
        r = evaluate_one(example(), [chunk(), chunk(), chunk(2)], 3)
        self.assertEqual(r["recall"], 1)
        self.assertLess(r["ndcg"], 1)
        self.assertEqual(r["evidence"][1]["rank"], 3)

    def test_cutoff_and_ranks(self):
        r = evaluate_one(example(), [chunk(3), chunk(), chunk(2)], 2)
        self.assertEqual((r["rr"], r["recall"]), (.5, .5))
        self.assertAlmostEqual(r["ndcg"], .386852807)
        self.assertEqual(r["status"], "部分命中")

    def test_missed_positive_in_denominator(self):
        stats = summarize([evaluate_one(example(), h, 2) for h in [[], [chunk(), chunk(2)]]])
        self.assertEqual(stats["recall_at_k"], .5)
        self.assertIsNone(stats["rejection_rate"])

    def test_negative_denominator(self):
        it = dict(example(), expect="miss", evidence=[])
        stats = summarize([evaluate_one(it, h, 3) for h in [[], [chunk()]]])
        self.assertEqual(stats["rejection_rate"], .5)
        self.assertIsNone(stats["recall_at_k"])

    def test_legacy_does_not_claim_recall(self):
        it = example()
        del it["evidence"]
        it["keywords"] = ["证据"]
        r = summarize([evaluate_one(it, [], 3)])
        self.assertIsNone(r["recall_at_k"])
        self.assertEqual(r["keyword_coverage"], 0)

    def test_invalid_gold(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "sample.json"
            path.write_text(json.dumps({"version": 2, "items": [example()]}), "utf8")
            with self.assertRaises(ValueError):
                load_set(path, [chunk()])

    def test_sets_disjoint(self):
        def read(split):
            data = json.loads((ROOT / "data/eval" / (split + ".json")).read_text("utf8"))
            self.assertEqual(data["split"], split)
            return data["items"]
        dev, test = read("dev"), read("test")
        self.assertEqual((len(dev), len(test)), (134, 66))
        self.assertEqual(len({x["q"] for x in dev + test}), 200)
        pages = lambda items: {e["page"] for x in items for e in x["evidence"]}
        self.assertFalse(pages(dev) & pages(test))

    def test_comparison(self):
        old, new = benchmark(), benchmark()
        self.assertEqual(compare(old, new)["changes"], [])
        old["results"][0]["recall"] = 1
        self.assertEqual(compare(old, new)["changes"][0]["direction"], "退步")
        for field in ("dataset", "corpus", "k", "schema"):
            with self.assertRaises(ValueError):
                compare(dict(old, **{field: None}), new)

    def test_html_escapes_text(self):
        html = render(benchmark())
        self.assertIn("&lt;script&gt;", html)
        self.assertNotIn("<script>x</script>", html)
