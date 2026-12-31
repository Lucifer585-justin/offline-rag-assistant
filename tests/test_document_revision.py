import base64
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from app import Config, create_app
from document_revision import document_revision

QUESTION = "星河中心的管理费是多少？"
BASE = "合同：星河中心的管理费为每月700元。"
UPDATE = "变更通知：星河中心的管理费由每月700元改为每月550元。"
PAGES = {83: "第一章。\n  " + BASE, 4: UPDATE + "\n下文略。"}


def hit(n, text, source="a.pdf", start=0):
    return dict(source=source, page=n, text=text, char_start=start, char_end=start+len(text), score=.94)


class DocumentRevision(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg = replace(Config.load(Path(tmp.name)), top_k=3, evidence_gate=True)
        with patch("app.setup_logging"):
            self.app = create_app(self.cfg)
        self.engine = self.app.extensions["engine"]
        self.engine._matrix, self.engine._error = object(), None
        with self.engine._conn() as con:
            con.executemany("INSERT INTO pages VALUES('a.pdf',?,?)", PAGES.items())

    def ask(self, n, q=QUESTION, review=True):
        with patch.object(self.engine, "search", return_value=([hit(n, PAGES[n])], .94)), \
                patch("app.urllib.request.urlopen") as generate:
            resp = self.app.test_client().post("/api/chat", json=dict(message=q, review=review), buffered=True)
            generate.assert_not_called()
        self.assertEqual(resp.status_code, 200)
        return resp, json.loads(base64.b64decode(resp.headers["X-Sources"]))

    def test_first_page_only_or_amendment_only(self):
        for n, q, value in [(83, QUESTION, "550"), (4, "修订前" + QUESTION, "700")]:
            resp, refs = self.ask(n, q)
            events = [json.loads(s) for s in resp.data.splitlines()]
            self.assertIn("每月" + value + "元", events[0]["delta"])
            self.assertEqual(set(events[-1]), {"checks"})
            check, = events[-1]["checks"]
            self.assertEqual(check["refs"], [1, 2])
            self.assertEqual([s["page"] for s in refs], [83, 4])
            self.assertEqual([l["text"] for l in check["locations"]], [BASE, UPDATE])
            for s, loc in zip(refs, check["locations"]):
                self.assertEqual(set(s), {"n", "source", "page", "score", "part_ids", "start", "end", "preview"})
                self.assertEqual(s["score"], .94 if s["page"] == n else 0.)
                self.assertEqual(PAGES[s["page"]][s["start"]:s["end"]], loc["text"])
            plain, same = self.ask(n, q, False)
            self.assertEqual(same, refs)
            self.assertEqual(plain.get_data(as_text=True), events[0]["delta"])

    def test_conflict_comparison_not_citations(self):
        with self.engine._conn() as con:
            con.execute("INSERT INTO pages VALUES('a.pdf',100,?)", (BASE.replace("700", "800"),))
        resp, refs = self.ask(83)
        self.assertFalse(refs)
        self.assertEqual(resp.headers["X-Evidence"], "insufficient")
        event = json.loads(resp.data.splitlines()[-1])
        self.assertEqual(set(event), {"comparison", "checks"})
        self.assertEqual({s["page"] for s in event["comparison"]}, {83, 4, 100})
        self.assertEqual(event["checks"][0]["status"], "conflict")

    def test_citation_budget(self):
        with patch("app.setup_logging"):
            self.app = create_app(replace(self.cfg, top_k=1))
        self.engine = self.app.extensions["engine"]
        self.engine._matrix, self.engine._error = object(), None
        resp, refs = self.ask(83)
        self.assertEqual(resp.headers["X-Evidence"], "insufficient")
        self.assertFalse(refs)

    def read(self, pages, q=QUESTION):
        n = next(iter(pages))
        with patch.object(self.engine, "revision_pages", return_value=pages):
            return document_revision(q, [hit(n, pages[n])], self.engine)

    def test_unsupported_conditions_fail_closed(self):
        for text in ("草案。\n" + UPDATE, UPDATE + "该变更尚未生效。", UPDATE + "仅限甲方。",
                     UPDATE.replace("700", "699"), UPDATE.replace("每月550", "每年550"),
                     UPDATE.replace("550元", "550万元"), UPDATE[:-1], "管理费改为每月660元。",
                     "本项目的管理费调整为每月390元。", BASE.replace("700", "450"),
                     "在双方签字后，" + UPDATE, UPDATE + UPDATE, UPDATE.replace("改为", "拟改为")):
            with self.subTest(text=text):
                self.assertTrue(self.read({3: BASE, 52: text})[0].gap)
        self.assertTrue(self.read({5: UPDATE})[0].gap)
        self.assertTrue(self.read({5: BASE}, "修订后" + QUESTION)[0].gap)
        self.assertTrue(self.read({5: BASE[:-1] + "，运费另计。", 7: UPDATE})[0].gap)

    def test_independent_field_and_bound(self):
        fee = "江滨场馆的服务费"
        q = fee + "是多少？"
        first = fee + "不超过3万元。"
        result, spans = self.read({1: first + "江滨场馆的运费改为50元。"}, q)
        self.assertIn("不超过3万元", result.answer)
        self.assertEqual(spans[0]["text"], first)
        result, _ = self.read({1: first, 60: fee + "调整为不超过2万元。"}, q)
        self.assertIn("不超过2万元", result.answer)

    def test_requires_matching_document_and_exact_coordinates(self):
        h = hit(83, BASE, start=1)
        self.assertTrue(document_revision(QUESTION, [h], self.engine)[0].gap)
        with patch.object(self.engine, "revision_pages") as scan:
            self.assertTrue(document_revision(QUESTION, [h, hit(2, UPDATE, "b.pdf")], self.engine)[0].gap)
            self.assertIsNone(document_revision(QUESTION, [hit(5, "其他管理费。")], self.engine))
            self.assertIsNone(document_revision(QUESTION, [hit(0, BASE, "a.txt")], self.engine))
            self.assertIsNone(document_revision("星河中心的全长是多少？", [h], self.engine))
            scan.assert_not_called()

    def test_snapshot_bounds_and_isolation(self):
        with self.engine._conn() as con:
            con.execute("INSERT INTO pages VALUES('b.pdf',1,?)", ("字"*500001,))
            con.executemany("INSERT INTO pages VALUES('c.pdf',?,'文')", [(n,) for n in range(513)])
        self.assertEqual(self.engine.revision_pages("a.pdf"), PAGES)
        for name in ("b.pdf", "c.pdf", "missing.pdf"):
            self.assertEqual(self.engine.revision_pages(name), {})
