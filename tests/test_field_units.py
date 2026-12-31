import json
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from app import Config, create_app
from detail_evidence import check_targets, read_detail
from claim_review import review
from evidence_gate import assess
from precision_review import check_precision

FEE = "枫港项目的服务费是多少？"
BOUND = "合同摘要：枫港项目的服务费不超过6万元，差旅费另计。"
CAP = "萤火仓的容量是多少？"
MASS = "操作手册：萤火仓的容量为45吨。"


def hit(text, source="doc.txt", start=0):
    return dict(source=source, page=0, text=text, char_start=start, char_end=start+len(text), score=.94)


def read(q, *texts):
    hits = [hit(t, str(i)) for i, t in enumerate(texts)]
    return read_detail(q, hits, lambda s, _: texts[int(s)])


class FieldUnits(unittest.TestCase):
    def test_two_independent_failures(self):
        self.assertEqual(assess(FEE, [hit(BOUND)]).reason, "missing_fee")
        self.assertFalse(assess(CAP, [hit(MASS)]).blocked)
        self.assertEqual(read(FEE, BOUND).answer, "枫港项目的服务费不超过6万元，差旅费另计[1]。")
        for t in (MASS, MASS.split("：")[1], MASS.replace("吨", "升")):
            self.assertIn(t[-4:-1], read(CAP, t).answer)

    def test_offsets_keep_header_and_tail(self):
        page = "📄封面。\n" + BOUND + "附件存档。"
        loc = read(FEE, page).locations[0]
        self.assertEqual(page[loc["start"]:loc["end"]], BOUND)
        self.assertEqual(loc["text"], BOUND)
        self.assertIn("[2]", read(FEE, "另一园区的服务费为40元。", BOUND).answer)

    def test_other_fees_limits_and_frequency(self):
        for field, value in (("电费", "每月约15元"), ("佣金", "至少2%"), ("运费", "1.5至3万元")):
            q = f"湖畔社区的{field}是多少？"
            doc = f"通知：湖畔社区的{field}为{value}。"
            self.assertIn(value + "[1]", read(q, doc).answer)
            checks = review(f"湖畔社区的{field}是{value}[1]。", [hit(doc)])
            check_targets(q, checks, [hit(doc)], lambda *_: doc)
            check_precision(q, checks, [hit(doc)], lambda *_: doc)
            self.assertFalse(checks[0].get("target"))

    def test_invalid_units_and_missing_bound(self):
        for q, doc in ((FEE, BOUND.replace("万元", "吨")), (FEE.replace("多少", "多少元"), BOUND),
                       (CAP.replace("多少", "多少吨"), MASS.replace("吨", "升")),
                       (CAP, MASS.replace("45吨", "2升至6吨")), (CAP, MASS.replace("吨", "")),
                       (FEE, BOUND.replace("差旅费", "服务费"))):
            self.assertTrue(read(q, doc).gap, doc)

    def test_equivalent_bound_is_not_a_warning(self):
        for q, doc, subject, amount in ((FEE, BOUND, "枫港项目的服务费", "6万元"),
                                        (CAP, MASS.replace("为", "不超过"), "萤火仓的容量", "45吨")):
            for mod in ("至多", "不高于", "为", "超过"):
                checks = review(subject + mod + amount + "[1]。", [hit(doc)])
                for check in (check_targets, check_precision):
                    check(q, checks, [hit(doc)], lambda *_: doc)
                self.assertEqual(checks[0]["status"] == "mismatch", mod in ("为", "超过"), checks)

    def test_denial_distractors_and_corrections(self):
        for doc in ("假设：" + BOUND, BOUND.replace("枫港", "新枫港"), BOUND.replace("服务费", "保管费"),
                    BOUND.replace("不超过", "不是"), BOUND + "更正为4万元。",
                    BOUND + "仅限会员。", "旧合同：" + BOUND, BOUND[:-1], BOUND + "原条款已废止。"):
            self.assertTrue(read(FEE, doc).gap, doc)
        self.assertTrue(read(FEE, BOUND, BOUND.replace("6", "5")).gap)
        self.assertTrue(read(CAP, MASS, MASS.replace("45", "55")).gap)

    def test_fragment_and_unseen_correction(self):
        for prefix, suffix in (("如果扩建，", ""), ("", "前一条作废。")):
            self.assertTrue(read_detail(CAP, [hit(MASS, start=len(prefix))],
                                        lambda *_: prefix + MASS + suffix).gap)
        self.assertTrue(read_detail(FEE, [hit(BOUND)], lambda *_: BOUND.replace("6", "9")).gap)

    def test_http_direct_or_refuse_without_generation(self):
        with TemporaryDirectory() as tmp, patch("app.setup_logging"), patch("app.urllib.request.urlopen") as remote:
            app = create_app(replace(Config.load(Path(tmp)), evidence_gate=True))
            engine = app.extensions["engine"]
            engine._matrix, engine._error = object(), None
            for q, doc, key in ((FEE, BOUND, "不超过6万元"), (CAP, MASS, "45吨"),
                                (FEE, BOUND + "补充条款另有约定。", ""),
                                (FEE, BOUND.replace("不超过6万元", "并非600元"), ""),
                                (CAP, MASS.replace("萤火仓", "萤火仓西库"), "")):
                with self.subTest(q=q, doc=doc), patch.object(engine, "search", return_value=([hit(doc)], .94)), \
                        patch.object(engine, "page_text", return_value=doc):
                    r = app.test_client().post("/api/chat", json=dict(message=q, review=True), buffered=True)
                    self.assertEqual(r.status_code, 200)
                    if key:
                        events = [json.loads(line) for line in r.data.splitlines()]
                        self.assertIn(key, events[0]["delta"])
                        self.assertEqual(events[0]["delta"], doc.split("：")[1][:-1] + "[1]。")
                        self.assertEqual(events[-1]["checks"][0]["locations"][0]["text"], doc)
                        self.assertEqual(set(events[-1]), {"checks"})
                    else:
                        self.assertEqual(r.headers["X-Evidence"], "insufficient")
                        self.assertEqual(r.headers["X-Sources"], "W10=")
            remote.assert_not_called()
