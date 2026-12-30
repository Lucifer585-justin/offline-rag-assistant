import json
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock
import numpy as np

from cross_language import EnglishIndex, bilingual_search, complete_sentences
from evidence_gate import assess
from rag_engine import clean_text
from table_context import dollars, lookup_cell, period_rows, with_periods

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from eval_answers import score, render


class Tables(unittest.TestCase):
    def read(self, page, question):
        engine = Mock()
        engine.page_text.return_value = page
        hit = dict(source="report.md", page=0, text=page, char_start=0, score=.75)
        return with_periods(engine, [hit], question)

    def test_currency(self):
        self.assertEqual(dollars("$2.9 billion"), "29.0 亿美元")
        self.assertEqual(dollars("$1,234.50 million"), "12.3450 亿美元")
        self.assertEqual(dollars("A$5 million €5 billion $9.13"), "A$5 million €5 billion $9.13")

    def test_delimited(self):
        q = "2025年营收是多少？"
        for page in ("|指标|2025年|2024年|\n|---|---|---|\n|营收（万元）|230|120|",
                     "项目\t2025\t2024\n营收（万元）\t230\t120"):
            hits = self.read(clean_text(page), q)
            self.assertEqual(hits[0]["text"], page)
            self.assertIn("230", lookup_cell(q, hits)[0])
            self.assertNotIn("120", hits[0]["prompt_text"])
            self.assertFalse(lookup_cell("2025年甲公司营收是多少？", hits)[0])

    def test_malformed(self):
        for line in ("指标|2025|2025\n营收|22|11", "指标|2025|2024\n营收|22|",
                     "指标|2025|2024\n营收|22|11|1", "指标|2025|2024\n营收|2,2|11"):
            self.assertFalse(list(period_rows(line)))

    def test_conflicting_sources(self):
        q = "2025年营收是多少？"
        a = self.read("指标|2025|2024\n营收|22|11", q)
        b = self.read("指标|2025|2024\n营收|24|11", q)
        self.assertTrue(lookup_cell(q, a + b)[1])
        self.assertFalse(lookup_cell(q, a + a)[1])

    def test_quarter_and_loss(self):
        page = ("Fourth Quarter\nFull Year\n2025\n2024\n2025\n2024\n"
                "Net earnings per Class B Share .....\n$ 2.00\n$ 1.00\n$ (5.00)\n$ 7.00")
        q = "2025年B类股每股亏损多少？"
        self.assertIn("-5.00 美元 [1]", lookup_cell(q, self.read(page, q))[0])
        q = "2025年第二季度每股B类股净收益多少？"
        self.assertTrue(lookup_cell(q, self.read(page, q))[1])
        q = "2025年第四季度每股B类股净收益多少？"
        self.assertIn("2.00 美元", lookup_cell(q, self.read(page, q))[0])
        self.assertFalse(lookup_cell("2025年第四季度每股B类股净收益增长多少？", self.read(page, q))[0])


class Bilingual(unittest.TestCase):
    def test_scope_and_mixed_fallback(self):
        rows = [dict(source=s, text=t) for s, t in (
            ("a", "Acme agreement shall be governed by the laws of the state of Maine."),
            ("b", "Beta agreement shall be governed by the laws of the state of Georgia."),
            ("c", "这是中文材料。"))]
        index = EnglishIndex(rows)
        def search(v):
            return bilingual_search(index, "Acme 协议适用哪个州的法律？", [], lambda q: np.array([v, v]),
                                    np.eye(3), rows, None, 3, .55, 8, None, {})
        self.assertEqual([h["source"] for h in search([.6, .8, 0])[0]], ["a"])
        self.assertIsNone(search([0, 0, 1]))
        self.assertIsNone(index.plan("这段话的意思是什么？"))

    def test_restore_clause(self):
        e = Mock()
        page = "Other. A license is granted to users. End."
        e.page_text.return_value = page
        h = dict(text="granted to", char_start=page.index("granted"), source="a", page=1, bilingual=True)
        result, = complete_sentences(e, [h])
        self.assertEqual(result["text"], "A license is granted to users.")
        self.assertEqual(page[result["char_start"]:result["char_end"]], result["text"])
        self.assertEqual(complete_sentences(e, [dict(h, char_start=0)])[0]["text"], h["text"])

    def test_missing_fee(self):
        hit = dict(text="Acme interest 5% per annum. Outstanding payments are $400.", score=.8, bilingual=True)
        self.assertTrue(assess("Acme 仲裁申请费是多少？", [hit]).blocked)
        self.assertFalse(assess("Acme 年利率是多少？", [hit]).blocked)


class AnswerChecks(unittest.TestCase):
    def test_wrong_unit_and_wrong_citation(self):
        key = json.loads((ROOT / "data/eval/answer_keys.json").read_text("utf8"))["public-1"]
        item = dict(id="x", q="<script>bad</script>", expect="hit", evidence=[dict(source="a", page=1, anchor="example")])
        row = dict(id="x", question=item["q"], state="candidate", answer="2.9 亿美元 [1]",
                   sources=[dict(source="a", page=1, start=0, end=7)])
        pages = {("a", 1): "example"}
        self.assertFalse(score(item, row, key, pages)["ok"])
        result = score(item, dict(row, answer="29 亿美元 [2]"), key, pages)
        self.assertTrue(result["ok"] and result["anchored"])
        self.assertFalse(result["cited"])
        self.assertNotIn(item["q"], render(dict(model="a", current=[result])))
        self.assertFalse(score(item, dict(row, answer="29 亿美元 [1]"), key, {("a", 1): "xexample"})["anchored"])
