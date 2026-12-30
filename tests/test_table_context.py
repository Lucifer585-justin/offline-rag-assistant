import unittest
from unittest.mock import Mock

from table_context import period_rows, with_periods


class PeriodTests(unittest.TestCase):
    header = "Second Quarter\nFull Year\n2025\n2024\n2025\n2024\n"
    row = "Earnings per share .....\n$ 1.10\n$ 0.99\n$ 5.40\n$ (0.10)"
    page = header + row + " \n"

    def test_cross_chunk_header(self):
        engine = Mock()
        engine.page_text.return_value = self.page
        hit = dict(source="a.pdf", page=2, text=self.row, char_start=len(self.header))
        out = with_periods(engine, [hit])[0]
        self.assertEqual(out["text"], self.row)
        self.assertNotIn("prompt_text", hit)
        self.assertIn("2025年第二季度 = $ 1.10", out["prompt_text"])
        self.assertIn("2025年全年 = $ 5.40", out["prompt_text"])
        self.assertIn("2024年全年 = $ (0.10)", out["prompt_text"])

    def test_ambiguous(self):
        for page in [self.page.replace("2025", "2021", 1), self.page + "2.0\n",
                     self.row, self.page.replace("Full Year", "Year to Date"),
                     self.page.replace("$ 0.99\n", "")]:
            self.assertFalse(list(period_rows(page)), page)

    def test_expand_within_page_for_one_year(self):
        engine = Mock()
        extra = "\nExpenses .....\n1\n2\n3\n4"
        engine.page_text.return_value = self.page + extra
        hit = dict(source="a.pdf", page=1, text=self.row, char_start=len(self.header))
        out = with_periods(engine, [hit], "2025年费用是多少？")[0]
        self.assertIn("Expenses | 2025年全年 = 3", out["prompt_text"])
        self.assertNotIn("第二季度", out["prompt_text"])
        quarter = with_periods(engine, [hit], "2025年第二季度费用是多少？")[0]
        self.assertIn("Expenses | 2025年第二季度 = 1", quarter["prompt_text"])
        self.assertNotIn("全年", quarter["prompt_text"])
        self.assertEqual(engine.page_text.return_value[out["char_start"]:out["char_end"]], out["text"])
        self.assertNotIn("Expenses", with_periods(engine, [hit], "2025年与2024年")[0]["text"])
        self.assertNotIn("Expenses", with_periods(engine, [dict(hit, part_ids=[1])], "2025年")[0]["text"])

    def test_incomplete_or_stale(self):
        engine = Mock()
        engine.page_text.return_value = self.page
        for text in [self.row[:-2], self.row.replace("1.10", "1.20")]:
            hit = dict(source="a.pdf", page=2, text=text, char_start=len(self.header))
            self.assertNotIn("prompt_text", with_periods(engine, [hit])[0])
