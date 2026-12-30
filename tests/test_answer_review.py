from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from answer_review import locate, read_field, scoped_conflict
from app import Config, create_app
from claim_review import review
from scripts.answer_diagnostics import diagnose


def hits(*texts):
    return [dict(text=t, source=f"证据{i}.txt", page=1, score=.93, char_start=8,
                 char_end=8+len(t)) for i, t in enumerate(texts)]


class AnswerReview(unittest.TestCase):
    def test_original_list_and_relation(self):
        q = "青石鱼有哪些俗名？"
        docs = hits("青石鱼，又称蓝鱼、绿鱼，俗名玉鱼、海青，为浅海鱼。")
        claim = "青石鱼的俗名包括：玉鱼、海青。"
        self.assertEqual(locate(review(claim, docs), docs)[0]["status"], "missing")
        self.assertEqual(read_field(q, docs).answer, docs[0]["text"]+"[1]")
        self.assertFalse(read_field(q, hits("小青石鱼俗名为石鱼。")).answer)

    def test_no_blind_citation(self):
        docs = hits("甲方不得转让设备。乙方可以转让设备。")
        for claim in ("甲方可以转让设备。", "设备由甲方转让。"):
            self.assertNotIn("locations", locate(review(claim, docs), docs)[0])
        docs = hits("合同规定仅当验收完成，乙方可以转让设备。")
        row = locate(review("乙方可以转让设备。", docs), docs)[0]
        self.assertTrue(row["partial"])
        self.assertNotIn("alternative", row)

    def test_exact_replacement_separate(self):
        docs = hits("说明。  银杏树秋季落叶。", "柳树春季萌芽。")
        for ref, status in (("", "missing"), ("[4]", "invalid"), ("[2]", "mismatch")):
            row = locate(review("银杏树秋季落叶。"+ref, docs), docs)[0]
            self.assertEqual(row["status"], status)
            self.assertEqual(row["claim"], "银杏树秋季落叶。"+ref)
            self.assertTrue(row["alternative"])
            loc = row["locations"][0]
            self.assertEqual(docs[0]["text"][loc["start"]-8:loc["end"]-8], loc["text"])
            self.assertEqual(loc["n"], 1)

    def test_duplicate_has_no_single_alternative(self):
        docs = hits("山风来自西北。", "山风来自西北。")
        row = locate(review("山风来自西北。", docs), docs)[0]
        self.assertEqual(len(row["locations"]), 2)
        self.assertNotIn("alternative", row)

    def test_material_specificity(self):
        q = "桦木是制作什么的重要材料？"
        for text in ("桦木用于制造家具。", "桦木不是制造家具的重要材料。",
                     "桦木用于制造桌椅。杨木是制造家具的重要材料。", "桦木是制作木箱的重要材料，但仅限旧型号。",
                     "以下信息有误：桦木是制作家具的重要原材料。", "桦木是制造家具的重要原材料"):
            self.assertFalse(read_field(q, hits(text)).answer, text)
        t = "桦木主要用于造纸：桦木也是制造滑板的一个重要原材料。"
        r = read_field(q, hits("桦木有多种用途。", t))
        self.assertEqual(r.answer, "桦木也是制造滑板的一个重要原材料。[2]")
        self.assertEqual(r.locations[0]["start"], 8+t.index("：")+1)

    def test_conflicting_values(self):
        r = read_field("山桃有哪些俗名？", hits("山桃俗名为红果。", "山桃俗名为青果。"))
        self.assertEqual(len(r.locations), 2)
        self.assertFalse(r.answer)
        self.assertIsNone(read_field("山桃在哪个省生长？", hits("山桃俗名为红果。")))

    def test_range_conflict(self):
        r = scoped_conflict("溪谷公路全长多少公里？", hits("溪谷公路全长18公里。溪谷公路全长21公里。"))
        self.assertEqual(len(r.locations), 2)
        self.assertFalse(r.answer)

    def test_separate_diagnostics(self):
        row = dict(negative=False, expected="3公里", sources=[{}], anchored=True,
                   answer="全长3000米。", refusal=False, ok=False, cited=False)
        self.assertEqual(diagnose(row), ["missing_ref", "equivalence_review"])
        self.assertEqual(diagnose(dict(row, answer="全长3001米。[2]")), ["invalid_ref", "check_answer"])
        self.assertIn("format_review", diagnose(dict(row, expected="三年（清初）", answer="三年(清初)")))
        self.assertIn("equivalence_review", diagnose(dict(row, expected="又称山花", answer="亦称山花")))
        self.assertIn("anchor_absent", diagnose(dict(row, anchored=False)))
        self.assertIn("check_target", diagnose(dict(row, answer="全长3公里。[1]")))
        self.assertFalse(row["ok"])

    def test_http_conflict_and_answer(self):
        with TemporaryDirectory() as tmp, patch("app.setup_logging"), patch("app.urllib.request.urlopen") as http:
            app = create_app(replace(Config.load(Path(tmp)), evidence_gate=True))
            engine = app.extensions["engine"]
            engine._matrix, engine._error = object(), None
            for text, blocked in [("山桃俗名为红果。", False),
                                  ("山桃俗名为红果。山桃俗名为青果。", True)]:
                with patch.object(engine, "page_text", return_value="前言。" + " " * 5 + text), \
                     patch.object(engine, "search", return_value=(hits(text), .9)):
                    def post(flag):
                        return app.test_client().post("/api/chat", json={
                            "message":"山桃有哪些俗名？", "review":flag}, buffered=True)
                    plain, stream = post(False), post(True)
                    self.assertTrue(stream.headers["X-Ctx"].isascii())
                    events = [json.loads(line) for line in stream.data.splitlines()]
                    self.assertEqual(plain.data.decode(), events[0]["delta"])
                    check = events[-1]["checks"][0]
                    if blocked:
                        self.assertEqual(stream.headers["X-Evidence"], "insufficient")
                        self.assertEqual(check["refs"], [])
                        self.assertEqual(len(check["locations"]), 2)
                        self.assertEqual(len(events[-1]["comparison"]), 1)
                    else:
                        self.assertEqual(check["status"], "extracted")
                        self.assertEqual(check["locations"][0]["text"], text)
            http.assert_not_called()
