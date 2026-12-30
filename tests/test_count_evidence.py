import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app import Config, create_app
from claim_review import review
from count_evidence import event, read_count, check_count
from scripts.count_controls import count_controls


def hit(text, src="资料.txt", start=0):
    return dict(text=text, source=src, page=0, score=.94,
                char_start=start, char_end=start+len(text))


Q = "松木杯比赛一共分为几轮？"
T = "松木杯（简称松杯）是北城的数学竞赛。比赛分为两轮，接着进行三次培训。"
P = "新港项目共付款几次？"
D = "新港项目分两期付款，每期支付三次。"


def read(q, *texts):
    hits = [hit(t, str(i)) for i,t in enumerate(texts)]
    return read_count(q, hits, lambda s,p:texts[int(s)])


class CountEvidence(unittest.TestCase):
    def test_development(self):
        docs, items, keys = count_controls()
        for item in items:
            with self.subTest(q=item["q"]):
                result = read(item["q"], *docs.values())
                key = keys.get(item["id"])
                if key:
                    self.assertRegex(result.answer, key["patterns"][0])
                elif item['id'] == 'counts-15':
                    self.assertIn("2 × 3 = 6次", result.answer)
                elif item['id'] == 'counts-19':
                    self.assertIn("原分三期付款，现改为两期付款", result.answer)
                else:
                    self.assertTrue(result.gap)

    def test_topic(self):
        r = read(Q, T+"如果平分，按第一轮的成绩排名。")
        self.assertIn("分为两轮", r.answer)
        self.assertNotIn("培训", r.answer)
        loc = r.locations[0]
        self.assertEqual(T[loc["start"]:loc["end"]], loc["text"])
        for t in (T.replace("松木杯", "大松木杯"), T.replace("。比赛","。另一比赛在城南举办。比赛"),
                  T.replace("。比赛","。\n比赛"), T + "比赛共四轮。"):
            self.assertTrue(read(Q,t).gap)

    def test_total_and_ordinal(self):
        t = "松木杯比赛第二轮将在周末举行。"
        self.assertTrue(read(Q,t).gap)
        self.assertIn("三轮",read(Q,"松木杯比赛共三轮。"+t).answer)
        self.assertTrue(read(Q,"松木杯比赛共三轮。遇雨增加一轮。").gap)

    def test_oblique_questions(self):
        for q in ("比赛一共多少轮？","每期付款几次？","项目甲和项目乙分几期？",
                  "晨星赛第几轮？","为什么要分三期？","如果延期还需几轮？"):
            self.assertIsNone(event(q), q)
        self.assertIn("6次", read("新港项目的付款次数是多少？", D).answer)

    def test_other_subject_or_role(self):
        t = "新港项目验收共五次。新港项目培训共三次。"
        self.assertTrue(read(P,t).gap)
        self.assertTrue(read(P,"北新港项目付款共两次。").gap)
        self.assertIn("五次", read("新港项目共几次验收？",t).answer)
        self.assertIn("三次", read("新港项目培训一共几次？",t).answer)

    def test_bounds(self):
        for n in ("不超过三", "至少四", "二至四", "3-5", "约五"):
            t = f"松木杯比赛共{n}轮。"
            self.assertIn(n+"轮", read(Q,t).answer)
        self.assertTrue(read(Q, "松木杯比赛共三轮，决赛除外。").gap)

    def test_payment_schedule(self):
        self.assertIn("两期付款", read("新港项目分几期付款？",D).answer)
        for a,b,num in (("十","三",30),("十二","二",24),("二十三","4",92),("10","11",110)):
            self.assertIn(f"= {num}次", read(P,f"新港项目分{a}期付款，每期支付{b}次。").answer)
        for t in (D.replace("三次","至少三次"),D.replace("每期","首期"), D+"最后一期除外。",
                  D.replace("三次","三至四次"),D.replace("三次","三次以上"), D.replace("两","零"),
                  D.replace("，","。"),D+"新港项目共付款两次。"):
            self.assertTrue(read(P,t).gap,t)

    def test_installment_exceptions(self):
        q = "新港项目各期付款次数都一样吗？"
        t = D[:-1]+"，最后一期只付一次。"
        self.assertIn("不相同，"+t[:-1], read(q,t).answer)
        self.assertIn("相同，", read(q,D).answer)
        self.assertTrue(read(P,t).gap)
        for other in ("最后一期只付一次。", "首期免付。", "第2期支付四次。"):
            self.assertTrue(read(P,D+other).gap)
            self.assertTrue(read(q,D+other).gap)
            self.assertTrue(read(P,D,"新港项目"+other).gap)
        self.assertTrue(read(q,t.replace("两期","一期")).gap)
        self.assertTrue(read(q,t.replace("只付","可能付")).gap)
        self.assertTrue(read(q,t,D).gap)

    def test_unrelated_duration_change(self):
        pre = "远山工程的报名期限原为25天，现调整为10天。"
        self.assertIn("6次",read(P,pre+D).answer)
        self.assertTrue(read(P,pre+D+"原约定已取消。").gap)
        self.assertTrue(read(P,D+"尾款只付一次。").gap)
        self.assertTrue(read(P,D+"合计五次。").gap)
        self.assertTrue(read(P,pre.replace("远山工程","新港项目")+D).gap)

    def test_rounds_after_number(self):
        self.assertIn("五轮",read("松木杯一共几轮比赛？","松木杯共设五轮比赛。").answer)
        self.assertTrue(read("松木杯一共几轮比赛？","松木杯共设五轮培训。").gap)

    def test_revision(self):
        q = "新港项目分几期付款？"
        t = "新港项目原分三期付款，现改为两期付款。"
        self.assertIn(t[:-1],read(q,t).answer)
        self.assertTrue(read(q,t+"更正后以合同为准。").gap)
        self.assertTrue(read(q,t.replace("现改为","预计改为")).gap)

    def test_offsets(self):
        for h,p in ((hit(D),D[1:]),(hit(D,start=1),"若"+D),(hit(D[:-1]),D)):
            self.assertTrue(read_count(P,[h],lambda *_:p).gap)
        self.assertTrue(read(Q,T,T).gap)
        self.assertIn("[1]",read_count(Q,[hit(T),hit(T)],lambda *_:T).answer)
        self.assertTrue(read_count(Q,[hit(T.split("。")[1]+"。",start=T.index("。")+1)],lambda *_:T).gap)

    def test_check_does_not_rewrite(self):
        for answer,warning in (("三轮[1]。",True),("第二轮[1]。",True),("两次[1]。",True),
                               ("2轮[1]。",False),("两轮[2]。",True),("两轮[1]。",False),
                               ("不是三轮[1]。",False),("三轮[3]。",False),("三轮。",False)):
            hits = [hit(T), hit("北港竞赛共三轮。","2")]
            checks = review(answer,hits)
            before = checks[0]["claim"], checks[0]["refs"][:]
            check_count(Q,checks,hits,lambda s,_:T if s!="2" else hits[1]["text"])
            self.assertEqual(bool(checks[0].get("target")),warning,answer)
            self.assertEqual(before,(checks[0]["claim"],checks[0]["refs"]))

    def test_range_review(self):
        doc = "松木杯比赛分为二至四轮。"
        for value, flag in (("三轮", True), ("2-4轮", False), ("三至四轮", True),
                            ("二至四轮", False), ("四至二轮", True)):
            hits = [hit(doc)]
            checks = review(value+"[1]。",hits)
            check_count(Q,checks,hits,lambda *_:doc)
            self.assertEqual(bool(checks[0].get("target")),flag,value)

    def test_api(self):
        with TemporaryDirectory() as tmp, patch("app.setup_logging"), patch("app.urllib.request.urlopen") as remote:
            app = create_app(replace(Config.load(Path(tmp)),evidence_gate=True))
            engine = app.extensions["engine"]
            engine._matrix, engine._error = object(), None
            with patch.object(engine,"search",return_value=([hit(D)],.94)), patch.object(engine,"page_text",return_value=D):
                for flag in (False,True):
                    client = app.test_client()
                    r = client.post("/api/chat",json=dict(message=P,review=flag),buffered=True)
                    answer = r.get_data(as_text=True)
                    if flag:
                        events = [json.loads(x) for x in answer.splitlines()]
                        answer = events[0]["delta"]
                        c = events[-1]["checks"][0]
                        self.assertEqual(c["locations"][0]["text"],D)
                        self.assertIn("相乘",c["reason"])
                    self.assertIn("2 × 3 = 6次[1]",answer)
                    self.assertEqual(answer,client.get("/api/history").json["messages"][-1]["content"])
                remote.assert_not_called()
