import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from app import Config, create_app
from claim_review import review
from precision_review import check_precision


def hit(text, n=1, start=0):
    return dict(text=text, source=f"{n}.txt", page=0, char_start=start,
                char_end=start + len(text), score=.97)


def check(question, answer, *texts):
    hits = [hit(t, i) for i, t in enumerate(texts)]
    checks = review(answer, hits)
    check_precision(question, checks, hits, lambda s, p: texts[int(s[:-4])])
    return checks[0]


class PrecisionReviewTests(unittest.TestCase):
    def test_quantity_and_offsets(self):
        q = "秋湖的水面面积是多少？"
        t = "🌊。秋湖水面面积约为22.3万平方米，湿地面积22.3万平方米。"
        c = check(q, "秋湖的水面面积为22.3万平方米。[1]", t)
        self.assertEqual(c["status"], "mismatch")
        self.assertEqual(c["refs"], [1])
        loc, = c["locations"]
        self.assertEqual(loc["start"], 2)
        self.assertEqual(t[loc["start"]:loc["end"]], loc["text"])
        self.assertNotIn("target", check(q, "22.3万平方米左右。[1]", t))

    def test_bounds_units_ranges(self):
        for source, answer, warning in [
                ("为11至16天", "11天", True), ("为11至16天", "16天", True), ("不少于9天", "9天以上", False),
                ("约7天", "7天", True), ("7天", "约7天", True),
                ("近7天", "约7天", True), ("7天以内", "至多7天", False),
                ("7天", "7天", False), ("7天", "7天以上", True)]:
            with self.subTest(source=source, answer=answer):
                c = check("方案甲的工期是多少？", answer + "[1]。", "方案甲工期" + source + "。")
                self.assertEqual(c["status"] == "mismatch", warning, c)

    def test_title_by_award_and_person(self):
        q = "舒禾凭哪部作品获得春日奖？"
        t = "舒禾以《海上》获得秋日奖，并以《叶片》获得春日奖。"
        self.assertIn("获奖作品", check(q, "《海上》[1]。", t)["reason"])
        for doc in ("舒禾以《叶片》获得秋日奖。", "舒禾未以《叶片》获得春日奖。",
                    "舒禾以《叶片》获得春日奖。上述说法有误。", "舒禾青以《叶片》获得春日奖。"):
            self.assertNotIn("target", check(q, "《海上》[1]。", doc))
        self.assertNotIn("target", check(q, "〈叶片〉[1]。", t))

    def test_title_field(self):
        q = "夜校的参赛作品是什么？"
        self.assertIn("作品名称", check(q, "《一夜》[1]", "夜校的参赛作品为《百日》。")["reason"])

    def test_multiple_sources_do_not_merge(self):
        q = "西坡的长度是多少？"
        a, b = "西坡长度约90米。", "东坡长度为90米。"
        self.assertEqual(check(q, "90米[1][2]", a, b)["locations"][0]["n"], 1)
        wrong = check(q, "约90米[2]", a, b)
        self.assertEqual(wrong["refs"], [2])
        self.assertEqual(wrong["locations"][0]["n"], 1)
        for docs in [(a, "西坡长度90米。"), (b,), ("西坡新区长度约90米。",),
                     ("西坡长度约90米",), ("西坡长度原为90米，现已调整。",)]:
            self.assertNotIn("target", check(q, "90米[1]", *docs))

    def test_permission_same_actor_and_action(self):
        q = "审核方能否复制底稿？"
        answer = "审核方可以复制底稿。[1]"
        t = "审计条款：审核方不得复制底稿。制作方可以复制底稿。"
        self.assertTrue(check(q, answer, t)["target"])
        self.assertNotIn("target", check(q, answer, t.replace("复制底稿", "复制合同", 1)))

    def test_ineligible(self):
        text = "青岭海拔约300米。"
        for a in ["300米。", "300米[0]。", "300米[1]。高度待核实[1]。", "资料不足。", "并非300米。[1]"]:
            c = check("青岭海拔是多少？", a, text)
            self.assertNotIn("target", c)

    def test_bad_offsets_and_unavailable_page(self):
        t = "渔港长度约50米。"
        for prefix in ("", "西", "无", "北。"):
            hits = [hit(t, start=1)]
            checks = review("50米[1]", hits)
            check_precision("渔港长度是多少？", checks, hits, lambda *_: prefix + t)
            self.assertNotIn("target", checks[0])
        with patch("precision_review._pages", side_effect=OSError):
            self.assertNotIn("target", check("渔港长度是多少？", "50米[1]", t))

    def test_stream_preserves_body_and_contract(self):
        t = "照明区占地面积约680平方米。"
        answer = "照明区占地面积为680平方米。[1]"
        with TemporaryDirectory() as tmp, patch("app.setup_logging"), patch("app.urllib.request.urlopen") as remote:
            app = create_app(replace(Config.load(Path(tmp)), evidence_gate=True))
            engine = app.extensions["engine"]
            engine._matrix, engine._error = object(), None
            with patch.object(engine, "search", return_value=([hit(t)], .97)), \
                    patch.object(engine, "page_text", return_value=t):
                for mode, reason in [(True, "stop"), (True, "length"), (False, "stop")]:
                    remote.return_value.__enter__.return_value = [json.dumps(dict(
                        message={"content": answer}, done=True, done_reason=reason)).encode()]
                    client = app.test_client()
                    r = client.post("/api/chat", json=dict(message="照明区占地面积是多少？",
                                                         review=mode), buffered=True)
                    self.assertEqual(client.get("/api/history").json["messages"][-1]["content"], answer)
                    if not mode:
                        self.assertEqual(r.get_data(as_text=True), answer)
                        continue
                    delta, last = map(json.loads, r.data.splitlines())
                    self.assertEqual(delta, {"delta": answer})
                    self.assertEqual(set(last), {"checks", "metrics"})
                    c, = last["checks"]
                    self.assertEqual(bool(c.get("target")), reason == "stop")
                    if reason == "stop":
                        self.assertEqual(set(c), {"claim", "refs", "reason", "status", "target", "locations"})
                        self.assertEqual(c["refs"], [1])
