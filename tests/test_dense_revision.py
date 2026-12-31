"""Boundary and date controls independent of the benchmark subjects."""
import base64
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from app import Config, create_app
from document_revision import document_revision

Q = "榆安馆的运费是多少？"
BASE = "榆安馆的运费为每次90元。"
CHANGE = "补充协议：榆安馆的运费调整为每次70元。"
DAY = "2028年2月29日"
NOTICE = f"本次调整自{DAY}起生效。"
DATED = CHANGE.replace("调整为", f"自{DAY}起由每次90元调整为")


def hit(pages, n):
    return dict(source="work.pdf", page=n, text=pages[n], char_start=0, char_end=len(pages[n]), score=.88)


def read(pages, prefix=""):
    engine = Mock()
    engine.revision_pages.return_value = pages
    result, spans = document_revision(prefix + Q, [hit(pages, next(iter(pages)))], engine)
    for s in spans:
        if pages[s["page"]][s["char_start"]:s["char_end"]] != s["text"]:
            raise AssertionError("Non-original span")
    return result, spans


class DenseRevision(unittest.TestCase):
    def test_split_with_exact_spans(self):
        pages = {11: "交接。\n" + BASE.split("90")[0], 12: "90元。其他事项。"}
        reading, spans = read(pages)
        self.assertIn("每次90元[1][2]", reading.answer)
        self.assertEqual([s["score"] for s in spans], [.88, 0.])
        self.assertEqual([s["text"] for s in spans], [BASE.split("90")[0], "90元。"])
        self.assertEqual(reading.locations[0]["start"], 4)

    def test_no_jump_or_digit_splicing(self):
        for pages in ({3: BASE[:-3], 4: BASE[-3:]}, {1: BASE[:-4], 3: BASE[-4:]},
                      {5: BASE[:-4], 6: "标题。\n90元。"}, {1: BASE[:-4], 2: "90吨。"},
                      {2: BASE, 1: "以下仅限临时登记。"}, {2: BASE, 1: "假设"}):
            self.assertTrue(read(pages)[0].gap, pages)

    def test_scope_on_next_page(self):
        for condition in ("该条款作废。", "仅限会员。", "但须经批准。", "上一条为草案。", "本条另有例外。"):
            for pages in ({7: BASE, 8: condition}, {7: BASE[:-4], 8: "90元。" + condition},
                          {7: BASE, 20: CHANGE, 21: condition}):
                r, spans = read(pages)
                self.assertTrue(r.gap, pages)
                self.assertFalse(r.answer)
                self.assertEqual(spans[-1]["text"], condition)
                self.assertIn(f"第{max(pages)}页", r.gap)

    def test_leap_day_and_ambiguous_periods(self):
        for pages in ({1: BASE, 4: DATED}, {1: BASE, 9: CHANGE, 10: NOTICE}):
            for q in ("2027年", "2028年2月28日", "变更前"):
                self.assertIn("每次90元", read(pages, q)[0].answer)
            for q in (DAY, "2028年3月", "修订后"):
                self.assertIn("每次70元", read(pages, q)[0].answer)
            for q in ("", "目前", "2028年", "2028年2月", "2027年2月29日", DAY + "修订前"):
                self.assertTrue(read(pages, q)[0].gap, q)

    def test_conflicting_or_missing_effective_dates(self):
        for pages in ({1: BASE, 5: DATED, 6: NOTICE}, {1: BASE, 4: CHANGE},
                      {1: BASE, 5: CHANGE, 6: NOTICE + "仅适用于部分客户。"},
                      {1: BASE, 5: DATED.replace("2028", "2027")}, {1: BASE, 2: NOTICE}):
            self.assertTrue(read(pages, DAY)[0].gap)

    def test_nonchronological_amendments(self):
        later = DATED.replace("2028年2月29日", "2028年11月5日").replace("70元", "60元").replace("90元", "70元")
        pages = {14: BASE, 3: later, 81: DATED}
        for q, amount in [("2027年", "90"), (DAY, "70"), ("2028年11月5日", "60")]:
            r, spans = read(pages, q)
            self.assertIn("每次" + amount + "元", r.answer)
            self.assertEqual([s["page"] for s in spans], [14, 81, 3])
            self.assertIn("[1]和变更条款[2][3]", r.answer)
        for q in ("2028年11月", "2028年", "", "修订后"):
            self.assertTrue(read(pages, q)[0].gap)
        for bad in (later.replace("70元", "80元"), later.replace("由每次70元", ""),
                    later.replace("11月5日", "02月29日"), CHANGE):
            self.assertTrue(read({14: BASE, 3: bad, 81: DATED}, DAY)[0].gap)

    def test_api_date_not_in_retrieved_chunk(self):
        pages = {1: BASE, 12: CHANGE, 13: NOTICE}
        for k in (2, 3):
            with TemporaryDirectory() as tmp, patch("app.setup_logging"), patch("app.urllib.request.urlopen") as remote:
                app = create_app(replace(Config.load(Path(tmp)), top_k=k, evidence_gate=True))
                engine = app.extensions["engine"]
                engine._matrix, engine._error = object(), None
                with engine._conn() as con:
                    con.executemany("INSERT INTO pages VALUES('work.pdf',?,?)", pages.items())
                with patch.object(engine, "search", return_value=([hit(pages, 1)], .88)):
                    r = app.test_client().post("/api/chat", json=dict(message=DAY+Q, review=True), buffered=True)
                self.assertEqual(r.status_code, 200)
                refs = json.loads(base64.b64decode(r.headers["X-Sources"]))
                if k == 2:
                    self.assertEqual(r.headers["X-Evidence"], "insufficient")
                    self.assertFalse(refs)
                else:
                    self.assertEqual([s["page"] for s in refs], list(pages))
                    events = [json.loads(line) for line in r.data.splitlines()]
                    self.assertIn("每次70元", events[0]["delta"])
                    self.assertEqual(set(events[-1]), {"checks"})
                    check, = events[-1]["checks"]
                    self.assertEqual(check["refs"], [1, 2, 3])
                    self.assertEqual([loc["text"] for loc in check["locations"]], list(pages.values()))
                remote.assert_not_called()
