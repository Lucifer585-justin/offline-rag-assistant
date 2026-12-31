"""Fiscal table and legacy offset regression tests, with no external files or model."""
import base64
import json
from pathlib import Path
import struct
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from app import Config, create_app
from fiscal_evidence import fiscal_reading
from rag_engine import split_chunks_spans


Q = "2020财年全年 Maintenance 是多少百万美元？"
TITLE = "Example Group\nStatements of Income\n(In millions)\n"
HEADER = "Three Months Ended\nMarch 31,\nTwelve Months Ended\nMarch 31,\n2019\n2020\n2019\n2020\n"
ROW = "Maintenance\n$\n15\n20\n80\n(110)"
PAGE = TITLE + HEADER + ROW


def lookup(text, question=Q):
    e = Mock()
    e.list_documents.return_value = [{"source": "sample.pdf"}]
    e.revision_pages.return_value = {2: text}
    return fiscal_reading(question, e)


class PeriodTests(unittest.TestCase):
    def test_signed_cell_and_citation(self):
        r, hits = lookup(PAGE)
        self.assertIn("-110 百万美元 [1]", r.answer)
        self.assertEqual(hits[0]["text"], PAGE)
        for spot in r.locations:
            self.assertEqual(PAGE[spot["start"]:spot["end"]], spot["text"])
        self.assertEqual(r.locations[-1]["text"], ROW)
        self.assertIn(" 15 ", lookup(PAGE, Q.replace("2020财年全年", "2019财年末三个月"))[0].answer)

    def test_reversed_header(self):
        dates = "March 31,\n2020\nMarch 30,\n2019\n"
        header = "Twelve Months Ended\nThree Months Ended\n" + dates * 2
        text = TITLE + header + ROW
        self.assertIn(" 15 ", lookup(text)[0].answer)
        self.assertIn(" 80 ", lookup(text, Q.replace("全年", "最后三个月"))[0].answer)
        self.assertTrue(lookup(text.replace("March 30", "March 29", 1))[0].gap)

    def test_missing_or_shifted(self):
        for bad in (PAGE.replace("20\n80", "80"), PAGE + "\n12", PAGE + "\n" + ROW,
                    PAGE.replace("15\n", "15\n—\n"), PAGE.replace("2019", "2020"),
                    PAGE.replace("2019", "2017", 1), PAGE.replace("March", "April", 1),
                    PAGE.replace("March", "February"), PAGE.replace("millions", "thousands"),
                    PAGE.replace("$", ""), PAGE.replace("Group", "Group CAD"),
                    PAGE.replace("Maintenance", "Per share:" + "\nMaintenance")):
            self.assertTrue(lookup(bad)[0].gap, bad)

    def test_scope(self):
        for bad in ("2021财年全年", "2020财年上半年", "2020财年第三季度"):
            self.assertTrue(lookup(PAGE, Q.replace("2020财年全年", bad))[0].gap)
        self.assertTrue(lookup(PAGE, Q.replace("Maintenance", "Rent"))[0].gap)
        for other in ("你好", Q.replace("多少", "同比增长多少"), Q.replace("美元", "人民币")):
            self.assertIsNone(lookup(PAGE, other))

    def test_ambiguous_document(self):
        e = Mock()
        e.list_documents.return_value = [{"source": "a.pdf"}]
        e.revision_pages.return_value = {2: PAGE, 4: PAGE}
        self.assertTrue(fiscal_reading(Q, e)[0].gap)
        e.list_documents.return_value.append({"source": "b.pdf"})
        self.assertTrue(fiscal_reading(Q, e)[0].gap)

    def test_legacy_and_http(self):
        with TemporaryDirectory() as tmp, patch("app.setup_logging"), patch("app.urllib.request.urlopen") as remote:
            app = create_app(Config.load(Path(tmp)))
            e = app.extensions["engine"]
            raw = "  " + ROW + "  "
            page = TITLE + HEADER + raw
            start = len(TITLE + HEADER)
            with e._conn() as db:
                db.execute("INSERT INTO pages VALUES('sample.pdf',2,?)", (page,))
                db.execute("INSERT INTO chunks(source,page,seq,text,vec,char_start,char_end) "
                           "VALUES('sample.pdf',2,0,?,?,?,?)", (ROW, struct.pack('f', 1.), start, len(page)))
            e.reload()
            h, = e._rows
            self.assertEqual(page[h["char_start"]:h["char_end"]], ROW)
            with e._conn() as db:
                self.assertEqual(db.execute("SELECT char_start FROM chunks").fetchone()[0], start)
            with patch.object(e, "search", return_value=([], 0.)):
                r = app.test_client().post("/api/chat", json=dict(message=Q, review=True))
                ref, = json.loads(base64.b64decode(r.headers["X-Sources"]))
                self.assertEqual(ref["page"], 2)
                self.assertEqual(ref["end"], len(page))
                events = [json.loads(s) for s in r.data.splitlines()]
                self.assertIn("-110 百万美元 [1]", events[0]["delta"])
                self.assertEqual(len(events[-1]["checks"][0]["locations"]), 2)
                bad = app.test_client().post("/api/chat", json=dict(message=Q.replace("2020", "2022")))
                self.assertEqual(bad.headers["X-Evidence"], "insufficient")
            remote.assert_not_called()

    def test_chunks_keep_exact_text(self):
        page = ("  These words fill the whole line   \n" * 10).strip()
        chunks = split_chunks_spans(page, 52, 10)
        self.assertGreater(len(chunks), 2)
        for text, a, b in chunks:
            self.assertEqual(page[a:b], text)
