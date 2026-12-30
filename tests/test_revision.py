import base64
from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from app import Config, create_app
from answer_review import region_reading
from fact_evidence import read_fact
from revision_evidence import expand_revision, personal_revision, read_revision
from scripts.revision_controls import revision_controls


def hit(text, start=0, source="条款.txt", page=0):
    return dict(text=text, char_start=start, char_end=start + len(text),
                source=source, page=page, score=.91)


RULE = "南园书社的借阅期原为28天，自2024年2月29日起缩短至21天，其中学生为35天。"
Q = "南园书社的借阅期是多少天？"


class Changes(unittest.TestCase):
    def test_development_set_without_retrieval(self):
        docs, cases, keys = revision_controls()
        hits = [hit(t, source=name) for name, t in docs.items()]
        for it in cases:
            with self.subTest(it["q"]):
                result = read_revision(it["q"], hits)
                if it["expect"] == "miss":
                    self.assertTrue(result.gap)
                    self.assertFalse(result.answer)
                else:
                    for p in keys[it["id"]]["patterns"]:
                        self.assertRegex(result.answer, p)
                    self.assertEqual({hits[l["n"]-1]["source"] for l in result.locations},
                                     {ev["source"] for ev in it["evidence"]})

    def test_dates(self):
        for date, expected in (("2024年2月28日", "28天"), ("2024年2月29日", "21天"),
                               ("2024年3月", "21天"), ("2023年", "28天")):
            result = read_revision(date + Q, [hit(RULE)])
            self.assertIn(expected, result.answer)
        for date in ("2024年2月", "2024年", "2023年2月29日", "2023年0月", "2025年13月"):
            self.assertTrue(read_revision(date + Q, [hit(RULE)]).gap)
        self.assertTrue(read_revision(Q, [hit(RULE.replace("2024", "2025"))]).gap)

    def test_explicit_exception(self):
        for tag in ("教师", "修订前学生", "修订后外地工人"):
            self.assertTrue(read_revision(Q.replace("的", tag+"的"), [hit(RULE)]).gap)
        r = read_revision(Q.replace("的", "修订后学生的"), [hit(RULE)])
        self.assertIn("学生为35天", r.answer)
        self.assertNotIn("21天", r.answer)

    def test_edition_does_not_establish_effective_date(self):
        t = hit("南园书社的借阅期为28天（2015修订版改为21天）。")
        self.assertIn("21天", read_revision("新版" + Q, [t]).answer)
        self.assertIn("生效日期", read_revision("2016年" + Q, [t]).gap)
        self.assertTrue(read_revision("新版" + Q, [hit(t["text"].replace("改为", "未改为"))]).gap)

    def test_insufficient_evidence(self):
        q = "修订后" + Q
        for t in (RULE[:-1], RULE+"以上为草案。", "尚未批准。\n"+RULE,
                  RULE.replace("21天", "21个月"), RULE+"仅限教职工。", RULE+"新生除外。",
                  RULE.replace("原为", "拟由"), RULE.replace("书社", "书社二部"),
                  RULE.replace("借阅期", "办理期限"), "南园书社的借阅期原为30天。"):
            with self.subTest(t):
                self.assertTrue(read_revision(q, [hit(t)]).gap)
        self.assertTrue(read_revision(Q.replace("天", "年"), [hit(RULE)]).gap)
        self.assertTrue(read_revision("修订前" + Q, [hit("南园书社的借阅期改为12天。")]).gap)

    def test_two_documents_and_offsets(self):
        old = hit("南园书社的借阅期原为30天。", 48)
        new = hit("🌳。\n南园书社的借阅期自2025年3月1日起改为12天。", 11, "更正.txt")
        result = read_revision("2025年2月" + Q, [new, old])
        self.assertIn("30天[2][1]", result.answer)
        self.assertEqual(14, result.locations[1]["start"])
        self.assertTrue(read_revision(Q, [old, new, hit(RULE)]).gap)
        self.assertEqual(read_revision(Q, [old, new, new]), read_revision(Q, [old, new]))
        self.assertNotIn("[2]", read_revision("修订后"+Q, [new, old]).answer)

    def test_no_generic_takeover(self):
        self.assertIsNone(read_revision(Q, [hit("南园书社的借阅期为30天。")]))
        for q in ("借阅期怎么算？", "南园书社是什么？", "你还记得吗？"):
            self.assertIsNone(read_revision(q, [hit(RULE)]))

    def test_follow_up(self):
        turns = [dict(role="user", content=Q), dict(role="assistant", content="300天。"),
                 dict(role="user", content="那修订前呢？")]
        expanded = expand_revision("那2025年呢？", turns)
        self.assertNotIn("300", expanded)
        self.assertIn("21天", read_revision(expanded, [hit(RULE)]).answer)
        self.assertEqual("", expand_revision("那新版呢？", turns + [dict(role="user", content="写首诗")]))
        self.assertEqual("", expand_revision("那新版呢？", []))

    def test_personal_loans(self):
        for q in ("我2024年2月27日在南园书社借书，能借几天？", "我在南园书社借书，日期是2024年2月27日，当时能借多久？"):
            self.assertIn("28天", read_revision(personal_revision(q), [hit(RULE)]).answer)
        self.assertFalse(personal_revision("我在南园书社借书能借多久？"))
        self.assertFalse(personal_revision("我2023年在南园书社借书，日期是2024年2月27日，能借几天？"))

    def test_personal_limit_and_indirect_exclusion(self):
        t = hit("北区集团的报销上限原为200元，自2024年5月1日起改为300元，临时人员除外。")
        q = personal_revision("我在北区集团当临时工，2025年最多能报销多少钱？")
        self.assertIn("临时人员", read_revision(q, [t]).gap)
        self.assertTrue(read_revision("临时工报销可以拿到多少？", [t]).gap)
        self.assertIsNone(read_revision("临时工补贴是多少？", [t]))
        self.assertFalse(personal_revision("我在北区集团做外包，最多能领多少？"))

    def test_origin(self):
        q = "陆白是什么地方人？"
        first = hit("陆白，字松木，湖南长沙人。")
        self.assertIn("湖南长沙人[1]", read_fact(q, [first]).answer)
        self.assertTrue(read_fact(q, [first, hit("陆白，陕西西安人。")]).gap)
        for s in ("陆白，祖籍湖南长沙人。", "陆白，独立音乐人。", "陆白，可能是湖南长沙人。"):
            self.assertIsNone(read_fact(q, [hit(s)]))

    def test_book_requires_continuous_page(self):
        q = "《雪天》荣获第几届山林小说奖？"
        intro = "《雪天》是李林的小说。"
        event = "该书荣获第四届山林小说奖。"
        r = read_fact(q, [hit(event, len(intro)), hit(intro)])
        self.assertEqual([l["n"] for l in r.locations], [1, 2])
        self.assertIn("第四届山林小说奖[1]", r.answer)
        for gap in (hit(event, len(intro)+1), hit(event, len(intro), page=1),
                    hit(event, len(intro), "其他.txt"), hit("《花季》是小说。"+event, len(intro))):
            self.assertIsNone(read_fact(q, [hit(intro), gap]))
        self.assertTrue(read_fact(q, [hit("《雪天》获得第一届山林小说奖。"),
                                     hit("《雪天》获得第二届山林小说奖。")]).gap)

    def test_region_two_names(self):
        r = region_reading("花灯在东岸被称为什么？", [hit("花灯，也叫彩灯，东岸称星灯、月灯。")],
                           "花灯在东岸称为星灯、月灯 [1]。")
        self.assertEqual(r.locations[0]["start"], 0)


class Chat(unittest.TestCase):
    def make_app(self, enabled=True):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg = replace(Config.load(Path(tmp.name)), evidence_gate=enabled, multi_query=True)
        with patch("app.setup_logging"):
            app = create_app(cfg)
        self.engine = app.extensions["engine"]
        self.engine._matrix = np.array([[1., 0.]])
        self.engine._error = None
        return app.test_client()

    def test_plain_reviewed_and_followup(self):
        client = self.make_app()
        with patch.object(self.engine, "search", return_value=([hit(RULE)], .91)), \
                patch("urllib.request.urlopen") as send:
            resp = client.post("/api/chat", json=dict(message=Q, review=True))
            events = list(map(json.loads, resp.get_data().splitlines()))
            c, = events[-1]["checks"]
            self.assertEqual((c["status"], c["relation"]), ("extracted", "修订条件"))
            self.assertEqual(c["locations"][0]["text"], RULE)
            for q, value in (("那修订前呢？", "28天"), ("那2025年呢？", "21天")):
                resp = client.post("/api/chat", json=dict(message=q))
                self.assertIn(value, resp.get_data(as_text=True))
            send.assert_not_called()
        with patch.object(self.engine, "search", return_value=([], 0)):
            resp = client.post("/api/chat", json=dict(message="那修订前呢？"))
            self.assertEqual(resp.headers["X-Evidence"], "empty")
            self.assertNotIn("28天", resp.get_data(as_text=True))

    def test_refusal_has_comparisons_without_citations(self):
        client = self.make_app()
        hits = [hit(RULE), hit(RULE.replace("21天", "22天"), source="其他.txt")]
        with patch.object(self.engine, "search", return_value=(hits, .91)):
            resp = client.post("/api/chat", json=dict(message=Q, review=True))
            self.assertEqual(json.loads(base64.b64decode(resp.headers["X-Sources"])), [])
            self.assertEqual(resp.headers["X-Evidence"], "insufficient")
            tail = json.loads(resp.get_data().splitlines()[-1])
            self.assertEqual(len(tail["comparison"]), 2)
            self.assertEqual(len(tail["checks"][0]["locations"]), 2)
            self.assertEqual([], tail["checks"][0]["refs"])

    def test_paraphrased_exclusion_before_generation(self):
        client = self.make_app()
        h = hit("远湖书社的补贴上限原为80元，自2025年1月1日起提高至100元，外包人员除外。")
        with patch.object(self.engine, "search", return_value=([h], .91)), patch("urllib.request.urlopen") as send:
            resp = client.post("/api/chat", json=dict(message="我在远湖书社做外包，2025年最多能领多少钱补贴？"))
            self.assertEqual(resp.headers["X-Evidence"], "insufficient")
            self.assertIn("外包人员", resp.get_data(as_text=True))
            self.assertNotIn("80元", resp.get_data(as_text=True))
            send.assert_not_called()

    def test_disabled(self):
        client = self.make_app(False)
        with patch.object(self.engine, "search", return_value=([hit(RULE)], .91)), \
                patch("urllib.request.urlopen") as send:
            send.return_value.__enter__.return_value = [b'{"message":{"content":"ok"},"done":true}']
            resp = client.post("/api/chat", json=dict(message=Q))
            self.assertEqual(resp.get_data(as_text=True), "ok")
            send.assert_called_once()
