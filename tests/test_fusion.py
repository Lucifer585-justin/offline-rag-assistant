"""Regression controls for hybrid ranking and bounded evidence expansion."""
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock

import numpy as np

from bm25 import hybrid_ranks
from config import Config
from detail_evidence import adjacent_evidence, read_detail
from rag_engine import RAGEngine
from retrieval_plan import retrieve_parts
from scripts.eval_fusion import controls


def hit(text):
    return dict(source="test.txt", page=0, char_start=0, char_end=len(text), text=text)


class HybridTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.e = RAGEngine(replace(Config.load(Path(tmp.name)), min_score=.55, rerank=False,
                                   bm25_min=8., min_margin=.015, top_k=3))
        self.e.embed = Mock(return_value=np.array([[1., 0.]]))
        self.e._bm25 = Mock()

    def install(self, vs, bs, order):
        self.e._rows = [dict(hit(f"段落{i}。"), page=i) for i in order]
        self.e._matrix = np.column_stack([vs, np.sqrt(1-vs**2)])[order]
        self.e._bm25.scores.return_value = bs[order]

    def test_fixed_features_shuffled(self):
        rng = np.random.default_rng(17)
        for row in controls():
            for _ in range(64):
                self.install(row["vs"], row["bs"], rng.permutation(33))
                hits, _ = self.e.search("内容是什么？")
                self.assertEqual([h["page"] for h in hits], row["gold"])

    def test_sparse_ties(self):
        self.assertEqual(hybrid_ranks(np.array([.2, .3, .5, .1]),
                                      np.array([2., 2., 0., -1.]), 4),
                         ([2, 1, 0, 3], [1, 0]))

    def test_strong_only_and_explicit_limit(self):
        self.install(np.array([.8, .2]), np.array([0., 12.]), [0, 1])
        hits, _ = self.e.search("内容是什么？", min_score=.9)
        self.assertEqual([(h["page"], h["kw"]) for h in hits], [(1, True)])

    def test_zero_is_never_strong(self):
        self.e.cfg = replace(self.e.cfg, bm25_min=0.)
        self.install(np.array([.1, .2]), np.array([0., 0.]), [0, 1])
        self.assertFalse(self.e.search("内容是什么？")[0])
        self.assertFalse(retrieve_parts(["甲地在哪里", "乙地在哪里"], np.array([[1., 0.]]*3),
                                        self.e._matrix, self.e._rows, self.e._bm25, 3, .55, 0.)[0])


class EvidenceTests(unittest.TestCase):
    lead = "云城巴士12线是市内巴士路线。"
    next_line = "本线受到西城小巴9线的竞争。"

    def expand(self, page):
        return adjacent_evidence("云城巴士12线受到了哪一线路巴士的竞争？",
                              [hit(self.lead)], lambda *_: page)[0]

    def test_extend_contiguous_only(self):
        text = self.lead + self.next_line
        self.assertEqual(self.expand(text + "后记。"), hit(text))

    def test_no_subject_or_period_switch(self):
        for prefix in ("另一条线路。", "\n", "本线去年", "本线2020年", "本线转为", "本线并未", "本线改由15线"):
            self.assertEqual(self.expand(self.lead + prefix + self.next_line), hit(self.lead))
        for page in ("错页。" + self.next_line, self.lead + self.next_line + "更正。",
                     self.lead + self.next_line * 2, self.lead + self.next_line[:-1]):
            self.assertEqual(self.expand(page), hit(self.lead))

    def test_population(self):
        def answer(s):
            return read_detail("说甲语的人大约有多少人？", [hit(s)], lambda *_:s).answer
        line = "说甲语的人约有1.5万。"
        self.assertIn("约有1.5万", answer(line))
        for text in ("说乙语的人约有1.5万。", "说甲语的人约有1.5万元。", line+"说甲语的人有3万。",
                     "说甲语的人约有3万，但实际有4万。", "说甲语的人约有1.5万"):
            self.assertFalse(answer(text))

    def test_taxonomy(self):
        def answer(s):
            return read_detail("山鸭的俗称是什么？", [hit(s)], lambda *_:s).answer
        line = '山鸭（"Anas alba"），俗称青羽，是一种水鸟。'
        self.assertIn("青羽", answer(line))
        for text in (line.replace("Anas alba", "南方地区"), line+"山鸭俗称蓝羽。", line[:-1]):
            self.assertFalse(answer(text))

    def test_non_transport_evidence(self):
        start = "春河项目是本市示范工程。"
        page = start + "本项目获得春风基金的支持。"
        question = "春河项目获得哪家机构的支持？"
        self.assertEqual(adjacent_evidence(question, [hit(start)], lambda *_: page), [hit(page)])
        for prefix in ("本项目经理", "春河项目负责人", "本项目未", "本项目去年"):
            other = page.replace("本项目", prefix)
            self.assertEqual(adjacent_evidence(question, [hit(start)], lambda *_: other), [hit(start)])

    def test_general_forms(self):
        for value in ("约有1.7万", "有120人", "至少3千人", "为约2亿人"):
            line = f"东区居民{value}。"
            self.assertIn(value, read_detail("东区居民有多少人？", [hit(line)], lambda *_: line).answer)
        for note in ("(Anas alba)", "（学名：Anas alba）", "（“Anas alba minor”）"):
            line = f"山鸭{note}，俗称青羽。"
            self.assertIn("青羽", read_detail("山鸭的俗称是什么？", [hit(line)], lambda *_: line).answer)
