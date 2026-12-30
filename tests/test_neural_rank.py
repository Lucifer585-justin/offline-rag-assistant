import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import numpy as np

from config import Config
from evidence_gate import assess
from neural_rank import verify
from rag_engine import RAGEngine, clean_text


class RankTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cfg = replace(Config.load(self.root), min_score=.55, top_k=3, multi_query=True,
                           rerank=False, rerank_dir=self.root)
        e = self.engine = RAGEngine(self.cfg)
        e._rows = [dict(text=f"片段{i}", page=i, source="a.pdf") for i in range(10)]
        cosine = np.linspace(.95, .65, 10)
        e._matrix = np.column_stack((cosine, np.sqrt(1 - cosine ** 2)))
        e.embed = Mock(return_value=np.array([[1., 0.]]))

    @patch("neural_rank.score_pairs")
    def test_promotion_only_when_enabled(self, score):
        e = self.engine
        trace = {}
        old = e.search("提问", trace=trace)
        self.assertEqual(trace, {"state": "off"})
        score.assert_not_called()
        score.return_value = list(range(8))
        hits, best = e.search("提问", rerank=True, trace=trace)
        self.assertEqual([r["page"] for r in hits], [7, 6, 5])
        self.assertEqual(trace["pairs"], 8)
        self.assertEqual(trace["state"], "applied")
        self.assertEqual(best, old[1])
        self.assertNotIn("logit", e._rows[7])
        self.assertEqual(e.search("提问"), old)

    @patch("neural_rank.score_pairs", side_effect=OSError("model absent"))
    def test_atomic_fallback(self, score):
        trace = {}
        for q, size in [("问题", 1), ("谁负责维护？项目何时启动？", 3)]:
            e = self.engine
            e.embed.return_value = np.tile([1., 0.], (size, 1))
            old = e.search(q)
            self.assertEqual(old, e.search(q, rerank=True, trace=trace))
            self.assertEqual(trace["state"], "fallback")
            self.assertNotIn("pairs", trace)

    @patch("neural_rank.score_pairs")
    def test_no_resurrection(self, score):
        e = self.engine
        e._matrix[:, 0] = [.56] + [.2] * 9
        trace = {}
        self.assertEqual(e.search("提问", rerank=True, trace=trace)[0], [])
        self.assertEqual(trace["state"], "skipped")
        score.assert_not_called()

    @patch("neural_rank.score_pairs")
    def test_per_clause(self, score):
        e = self.engine
        e.embed.return_value = np.tile([1., 0.], (3, 1))
        score.return_value = list(range(8)) + list(reversed(range(8)))
        hits, _ = e.search("谁负责维护？项目何时启动？", rerank=True)
        self.assertEqual([r["part_ids"] for r in hits[:2]], [[1], [2]])
        self.assertEqual(len(score.call_args.args[1]), 16)
        self.assertEqual([r["page"] for r in hits[:2]], [7, 0])

    def test_untrusted_weights(self):
        (self.root / "model_quantized.onnx").write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            verify(self.root)

    def test_missing_model(self):
        trace = {}
        q = "哪些材料有相关依据？"
        expected = self.engine.search(q)
        with self.assertLogs("neural_rank", level="WARNING"):
            actual = self.engine.search(q, rerank=True, trace=trace)
        self.assertEqual(expected, actual)
        self.assertEqual(trace["error"], "FileNotFoundError")

    def test_single_hit_no_scoring(self):
        self.engine._matrix[:, 0] = [.95] + [.2] * 9
        trace = {}
        hits, _ = self.engine.search("提问", rerank=True, trace=trace)
        self.assertEqual(len(hits), 1)
        self.assertEqual(trace, {"state": "skipped"})

    def test_financial_table(self):
        text = clean_text("Full Year\n2024\n950\n- 8 -\n第 1 页")
        self.assertEqual(text, "Full Year\n2024\n950")
        q = "2024年收入是多少？"
        self.assertNotEqual(assess(q, [dict(text=text, score=.8)]).reason, "year_missing")
        self.assertEqual(assess(q, [dict(text="FY 2023", score=.8)]).reason, "year_missing")

    @patch("app.setup_logging")
    def test_web_option(self, setup):
        from app import create_app
        client = create_app(self.cfg).test_client()
        self.assertIn('id="rerank"', client.get("/").get_data(as_text=True))
        self.assertEqual(client.post("/api/chat", json={"message": "test", "rerank": "false"}).status_code, 400)
