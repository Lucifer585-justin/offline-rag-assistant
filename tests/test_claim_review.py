import json
import sys
from pathlib import Path
import unittest
from unittest.mock import patch
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import create_app, Config
from claim_review import review
from contract_evidence import extract_rights
from cross_language import complete_sentences


def doc(text, source="sample.txt"):
    return dict(source=source, page=0, text=text, score=.89, char_start=0, char_end=len(text))


class ReviewTests(unittest.TestCase):
    def test_ref_states(self):
        checks = review("原文内容。[1]\n推论无标注。甲方有权[2]。资料不足。", [doc("原文内容。")])
        self.assertEqual([x["status"] for x in checks], ["literal","missing","invalid","insufficient"])
        self.assertEqual(review("知识库中未找到相关内容。", [doc("正文")]), [])

    def test_mixed_refs(self):
        rows = review("甲方[1,2]；乙方[0]。", [doc("甲方"),doc("乙方")])
        self.assertEqual(rows[0]["refs"],[1,2])
        self.assertEqual(rows[1]["status"],"invalid")

    def test_no_stitched_fields(self):
        r = review("2024年增长30% [1][2]。", [doc("2024年增长10%"),doc("2022年增长30%")])
        self.assertEqual(r[0]["status"],"mismatch")

    def test_opposites(self):
        for answer, source in [
                ("独家授权","non-exclusive licence"), ("可撤销","irrevocable right"),
                ("甲方授权乙方","乙方授权甲方"), ("甲方不得销售","甲方允许销售"),
                ("年度利润为20元","年度利润为20万元"), ("2025年利润为12元","2024年利润为12元"),
                ("甲方有权转让","乙方有权转让"), ("境内销售","outside the region")]:
            with self.subTest(answer=answer):
                self.assertEqual(review(answer+" [1]。", [doc(source)])[0]["status"],"mismatch")

    def test_time_and_currency(self):
        for claim, original in [("25 个日历天", "within 25 calendar days"),
                                ("2024年回购29.0亿美元","$2.9 billion during 2024")]:
            row = review(claim+" [1]。",[doc(original)])[0]
            self.assertEqual(row["status"],"review",row)

    def test_missing_limit(self):
        status = review("可以复制[1]。", [doc("允许复制，仅限学习使用。")])[0]
        self.assertIn("限定",status["reason"])

    def test_closed_number_identity(self):
        self.assertEqual(review("利率1.5% [1]。",[doc("利率11.5%")])[0]["status"],"mismatch")

    def test_review_is_not_a_pass(self):
        self.assertEqual(review("税后收入上涨 [1]。",[doc("税后收入降低")])[0]["status"],"review")


class RightsTests(unittest.TestCase):
    sales = ("1.2.1 Alpha shall have the exclusive right to sell Flow Kit to Mainland partners. "
             "1.2.2 Beta shall have the exclusive right to sell Flow Kit to Seaside Inc. "
             "1.2.3 Beta shall have the exclusive right to sell Flow Kit to Island stores except North.")
    licence = ("General License Upon registration, the Owner grants the Buyer a non-exclusive, "
               "revocable right to use advertising material only for training.")

    def test_other_actor_and_exception(self):
        answer = extract_rights("Beta 对 Flow Kit 的独家销售对象是谁？",[doc(self.sales)])
        self.assertNotIn("Mainland",answer)
        self.assertIn("Seaside",answer)
        self.assertIn("except North",answer)
        self.assertEqual(extract_rights("Gamma 对 Flow Kit 的独家销售对象是谁？",[doc(self.sales)]),"")

    def test_conflict_and_missing(self):
        q = "广告材料的使用授权可以撤销吗？"
        a = extract_rights(q,[doc(self.licence)])
        self.assertIn("Owner 授权 Buyer",a)
        self.assertIn("only for training",a)
        self.assertIn("非独家、可撤销",a)
        self.assertFalse(extract_rights(q,[doc(self.licence),doc(self.licence.replace("revocable","irrevocable"))]))
        self.assertFalse(extract_rights(q,[doc("Owner grants permission to use advertising.")]))
        self.assertFalse(extract_rights(q,[doc(self.licence),doc(self.licence,"other.txt")]))

    def test_restore_upper_case(self):
        t = self.licence
        pos = t.index("Buyer")
        hit = dict(doc(t[pos:]),bilingual=True,char_start=pos,char_end=len(t))
        engine = unittest.mock.Mock()
        engine.page_text.return_value=t
        result = complete_sentences(engine,[hit])[0]
        self.assertEqual(t[result["char_start"]:result["char_end"]],result["text"])
        self.assertIn("Owner",result["text"])

    def test_ndjson_and_plain_agree(self):
        with TemporaryDirectory() as tmp, patch("app.setup_logging"),patch("app.urllib.request.urlopen") as http:
            app = create_app(Config.load(Path(tmp)))
            engine = app.extensions["engine"]
            engine._matrix = object()
            engine._error = None
            message = "Beta 对 Flow Kit 的独家销售对象是谁？"
            with patch.object(engine,"search",return_value=([doc(self.sales)],.9)):
                def post(flag):
                    return app.test_client().post("/api/chat",json={"message":message,"review":flag},buffered=True)
                plain, stream = post(False), post(True)
                self.assertEqual(stream.mimetype,"application/x-ndjson")
                events = [json.loads(line) for line in stream.data.splitlines()]
                self.assertEqual(plain.data.decode(), "".join(e.get("delta","") for e in events))
                self.assertEqual(events[-1]["checks"][0]["status"],"extracted")
                http.assert_not_called()
