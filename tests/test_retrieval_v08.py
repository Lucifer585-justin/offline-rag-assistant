"""Local tests with fixed vectors. No Ollama, document downloads or persistent user index."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from app import create_app
from bm25 import BM25, tokenize
from config import Config
from evidence_gate import assess
from focused_evidence import focus, explicit_author, supported, title_candidate
from rag_engine import RAGEngine, RAGError


class RetrievalTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.cfg = replace(Config.load(Path(temp.name)), min_score=.55, min_margin=.015,
                           bm25_min=8., query_cache=2, rerank=False, evidence_gate=True)
        self.e = RAGEngine(self.cfg)
        self.install()

    def install(self, top=.58, second=.31, text="陆阳，字清风。家境清贫，幼年爱读史书。"):
        scores = np.array([top, second])
        self.e._matrix = np.column_stack([scores, np.sqrt(1 - scores**2)])
        self.e._rows = [dict(text=body, source=name, page=0, char_start=0, char_end=len(body))
                        for name, body in [("甲.txt", text), ("乙.txt", "地理资料供参考。")]]
        self.e._bm25 = BM25()
        self.e._bm25.fit([r["text"] for r in self.e._rows])
        self.e.embed = Mock(side_effect=lambda _: np.array([[1., 0.]]))

    def test_joint_support(self):
        for q in ["陆阳小时候喜欢读什么书？", "陆阳的家境如何？"]:
            hits, _ = self.e.search(q)
            self.assertEqual(hits[0]["support"], "subject")
            self.assertFalse(assess(q, hits).blocked)
            self.assertTrue(assess("陆阳之的家境如何？", hits).blocked)

    def test_shorter_name_is_not_evidence(self):
        self.assertTrue(assess("陆阳的家境如何？", [dict(text="陆阳之，家境清贫。",score=.77)]).blocked)

    def test_wrong_subject_no_field_low_score_or_flat(self):
        for top, second, text in [(.54,.1,"陆阳，家境清贫。"), (.58,.53,"陆阳，家境清贫。"),
                                  (.58,.12,"陆阳，字清风。"), (.58,.12,"陆阳之，家境清贫。"),
                                  (.58,.12,"陆阳，其父家境清贫。"), (.58,.12,"陆阳，家境不详。")]:
            with self.subTest(text=text):
                self.install(top, second, text)
                self.assertFalse(self.e.search("陆阳的家境如何？")[0])

    def test_unchanged_manual_limit(self):
        self.assertFalse(self.e.search("陆阳的家境如何？", min_score=.55)[0])

    def test_filename_cannot_supply_value(self):
        spec = focus("《春雨》的作者是谁？")
        named = dict(source="春雨.txt", page=0, char_start=0, text="是张松所作的小说。")
        self.assertEqual(explicit_author(spec, named), "张松")
        self.assertIsNone(title_candidate(spec, [named, dict(named, source="春雨.md")]))
        for other in [dict(source="春雨续集.txt"), dict(text="没有作者资料。"),
                      dict(text="《秋雨》是张松所作的小说。"), dict(char_start=9)]:
            self.assertIsNone(title_candidate(spec, [dict(named, **other)]))
        self.assertFalse(explicit_author(spec, dict(named, text="是张松与李山所作的小说。")))
        self.assertFalse(supported(focus("春雨什么时候连载？"), named))

    def test_period_and_device(self):
        text = "设备 TY590 在2021年售价500元。设备 TY591 在2022年售价600元。"
        hits = [dict(text=text, score=.72)]
        self.assertFalse(assess("TY590 在2021年售价多少？", hits).blocked)
        self.assertTrue(assess("TY590 在2022年售价多少？", hits).blocked)
        self.assertTrue(assess("TY590 在2022年售价多少？", [dict(text=text.replace("。", "，"))]).blocked)

    def test_cache_lru_copy_and_reload(self):
        e = self.e
        for q in ("甲", "乙", "甲", "丙", "乙"):
            e._query_vectors([q], {})[0, 0] = 13.
        self.assertEqual(e.embed.call_count, 4)
        self.assertEqual(len(e._queries), 2)
        self.assertEqual(e._query_vectors(["乙"], {})[0, 0], 1.)
        e.reload()
        self.assertFalse(e._queries)

    def test_no_cached_error(self):
        e = self.e
        e.embed.side_effect = [RAGError("test"), np.array([[np.nan,0.]]), np.array([[1., 0.]])]
        with self.assertRaises(RAGError):
            e._query_vectors(["同题"], {})
        e._query_vectors(["同题"], {})
        self.assertFalse(e._queries)
        e._query_vectors(["同题"], {})
        self.assertEqual(e.embed.call_count, 3)

    def test_reload_during_embedding(self):
        e = self.e
        def change(_):
            e.reload()
            self.install()
            return np.array([[1., 0.]])
        e.embed.side_effect = change
        e._query_vectors(["并发"], {})
        self.assertFalse(e._queries)

    def test_cache_off(self):
        self.e.cfg = replace(self.cfg, query_cache=0)
        for _ in range(2):
            self.e.search("普通问题")
        self.assertEqual(self.e.embed.call_count, 2)

    def test_cache_does_not_reuse_answer_or_sources(self):
        e = self.e
        q = "陆阳的家境如何？"
        self.assertTrue(e.search(q)[0])
        e._rows[0]["text"] = "陆阳，字清风。"
        trace = {}
        self.assertFalse(e.search(q, trace=trace)[0])
        self.assertTrue(trace["cache_hit"])
        self.assertEqual(e.embed.call_count, 1)

    def test_byline_response(self):
        with patch("app.setup_logging"):
            app = create_app(self.cfg)
        self.e = app.extensions["engine"]
        self.install(.31, .39, "是张松所作的小说。")
        self.e._rows[0]["source"] = "春雨.txt"
        with patch("urllib.request.urlopen", side_effect=AssertionError("unexpected generation")):
            result = app.test_client().post("/api/chat", json={"message":"春雨的作者是谁？"})
            self.assertIn("张松 [1]", result.get_data(as_text=True))
            self.assertIn('"byline": true', result.headers["X-Ctx"])

    def test_postings_identical_to_scan(self):
        from collections import Counter
        b = BM25()
        for docs in [["", "甲乙 abc 2021", "abc abc 甲乙 甲乙", "京都旅行"], ["新库"], []]:
            b.fit(docs)
            for query in ["", "甲乙 abc ABC 2021", "新库", "旅行 abc"]:
                expected = []
                for doc in docs:
                    tokens = tokenize(doc)
                    freq = Counter(tokens)
                    score = 0.
                    for term in tokenize(query):
                        n = freq[term]
                        if n:
                            den = n + b.k1 * (1-b.b + b.b*len(tokens)/b.avg_len)
                            score += b._idf(term)*(n*(b.k1+1))/den
                    expected.append(score)
                self.assertEqual(b.scores(query), expected)

