import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock

import numpy as np

from config import Config
from evidence_gate import assess
from rag_engine import RAGEngine, RAGError
from retrieval_plan import split_question


class MultiTests(unittest.TestCase):
    def test_split(self):
        self.assertEqual(split_question("立即寻址和相对寻址分别怎样处理有效地址？"),
                         ["立即寻址怎样处理有效地址", "相对寻址怎样处理有效地址"])
        self.assertEqual(split_question("DRAM的RAS和CAS分别表示什么？"),
                         ["DRAM的RAS表示什么", "DRAM的CAS表示什么"])
        self.assertEqual(len(split_question("谁负责维护？项目何时启动？进度如何？")), 3)

    def test_avoid_lists_and_conditions(self):
        for q in ("如果预算不足，如何申请经费？", "存款和基金有什么区别？", "请比较 A，B，C",
                  "谁负责维护？项目何时启动？进度如何？多久结束？", "哪个更好，哪个更好？",
                  "型号X90的价格为1,200元，是真的吗？", "多少人参加？" + "文"*520 + "什么？"):
            self.assertEqual(split_question(q), [], q)

    def test_year_locality(self):
        q = "青岚制造2024年的毛利率是多少？"
        for texts in (["2024 年销售额为20万元", "2025年毛利率为11%"],
                      ["2024年销售额为20万元，2025年毛利率为11%"]):
            self.assertTrue(assess(q, [dict(text=t, score=.8) for t in texts]).blocked)
        self.assertFalse(assess(q, [dict(text="青岚制造2024 年毛利率为12%", score=.8)]).blocked)

    def test_no_borrowing(self):
        parts = ["X90网关单价是多少", "X91网关单价是多少"]
        hits = [dict(text="X90单价为30元，X91单价为50元", subquestions=parts, part_ids=[1]),
                dict(text="X91资料", subquestions=parts, part_ids=[2])]
        self.assertEqual(assess("，".join(parts), hits).reason, "part_missing")
        hits[0]["part_ids"].append(2)
        self.assertFalse(assess("，".join(parts), hits).blocked)

    def engine(self, k=3):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        e = RAGEngine(replace(Config.load(Path(tmp.name)), top_k=k, min_score=.55, multi_query=True))
        e._rows = [dict(text="X90版本 v2.0", source="甲.md", page=0),
                   dict(text="X91版本 v3.0", source="乙.md", page=0)]
        e._matrix = np.eye(2)
        e.embed = Mock(return_value=np.array([[1.,1.], [1.,0.], [0.,1.]]))
        return e

    query = "X90版本是什么，X91版本是什么？"

    def test_one_batch_and_two_sources(self):
        e = self.engine()
        hits, _ = e.search(self.query)
        e.embed.assert_called_once_with([self.query, *split_question(self.query)])
        self.assertEqual([h["part_ids"] for h in hits], [[1], [2]])
        self.assertNotIn("part_ids", e._rows[0])
        self.assertFalse(assess(self.query, hits).blocked)

    def test_top_k_too_small(self):
        hits, _ = self.engine(1).search(self.query)
        self.assertEqual(len(hits), 1)
        self.assertIn("第 2 个", assess(self.query, hits).detail)

    def test_deduplicate(self):
        e = self.engine()
        e.embed.return_value[2] = [1.,0.]
        hits, _ = e.search(self.query)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0]["part_ids"], [1,2])
        self.assertTrue(assess(self.query, hits).blocked)

    def test_invalid_dimensions(self):
        e = self.engine()
        e.embed.return_value = np.ones((2, 2))
        with self.assertRaises(RAGError):
            e.search(self.query)

    def test_no_split_for_history_or_disabled(self):
        for enabled in (True, False):
            e = self.engine()
            e.cfg = replace(e.cfg, multi_query=enabled)
            e.embed.return_value = np.array([[1.,0.]])
            hits, _ = e.search(self.query, allow_split=not enabled)
            e.embed.assert_called_once_with([self.query])
            self.assertNotIn("part_ids", hits[0])
