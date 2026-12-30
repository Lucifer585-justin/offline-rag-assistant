import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from app import Config, create_app
from detail_evidence import read_detail, check_targets
from claim_review import review
from evidence_gate import assess
from scripts.detail_cases import CASES, A, B, Q, L, P, T, R, F, U, V, D, E


def hit(text, start=0, source="说明.txt"):
    return dict(text=text, char_start=start,char_end=start+len(text),source=source,page=0,score=.94)


def read(q, doc):
    return read_detail(q,[hit(doc)],lambda *_:doc)


class DetailEvidence(unittest.TestCase):
    def test_specific_field(self):
        r=read("白石鱼有哪些俗名？",F)
        self.assertIn("红星（雄）、蓝月（雌）",r.answer)
        self.assertNotIn("又称",r.answer)
        self.assertEqual(r.locations[0]["text"],F)

    def test_extension(self):
        r=read("雪䲟的俗名叫什么？","雪䲟，又称雪鱼，俗名红鳞。")
        self.assertIn("红鳞",r.answer)
        self.assertNotIn("雪鱼",r.answer)

    def test_wrong_subject_and_uncertainty(self):
        for doc in ("小白石鱼俗名红星。", "白石鱼俗名可能是红星。", F+"更正，上述说法有误。", F+"白石鱼俗名蓝鲸。"):
            self.assertTrue(read("白石鱼有哪些俗名？",doc).gap,doc)

    def test_period_and_party(self):
        r=read(R,T.replace("2025","2024").replace("12","18")+T)
        self.assertIn("约12亿元",r.answer)
        self.assertTrue(read(R,T.replace("2025","2024")).gap)
        self.assertTrue(read(L,P.replace("甲","乙")).gap)

    def test_conditions(self):
        for q,text,v in ((U,V,"15至20千瓦"), (L,P,"不超过30个工作日"),
                (D,E,"2027年6月1日前"),("宏达公司的违约金是多少？","宏达公司违约金为不少于10万元。","不少于10万元")):
            self.assertIn(v,read(q,text).answer)
        for text in ("甲方付款期限为30日，节假日除外。",P+P.replace("30","50"),P+"补充条款另有约定。"):
            self.assertTrue(read(L,text).gap)

    def test_power_gate(self):
        self.assertFalse(assess(U, [hit(V)]).blocked)
        self.assertTrue(assess(U, [hit("青鸟机额定功率为15%。")]).blocked)
        self.assertTrue(assess("青鸟机成功率是多少？", [hit(V)]).blocked)
        self.assertFalse(assess("青鸟机成功率是多少？", [hit("青鸟机成功率为80%。")]).blocked)
        self.assertIn("15至20千瓦",read(U.replace("多少","多少千瓦"),V).answer)

    def test_signed_date(self):
        note = "工程交付日期以签署文本为准，验收日期单独约定。"
        r = read(D,E+note)
        self.assertIn("2027年6月1日前", r.answer)
        self.assertIn(note[:-1], r.answer)
        self.assertEqual([loc["text"] for loc in r.locations], [E,note])
        for doc in (note, note+E, E+"其他工程。"+note, E+note+note, E+note.replace("验收","交付"),
                    E+note+"更正。", E+note.replace("单独约定","为2027年6月2日")):
            self.assertTrue(read(D,doc).gap,doc)
        self.assertTrue(read_detail(D,[hit(E),hit(note,source="乙.txt")],
                                    lambda s,_:note if s=="乙.txt" else E).gap)

    def test_dimensions(self):
        self.assertTrue(read("青鸟机额定功率是多少瓦？",V).gap)
        self.assertTrue(read(U,V.replace("千瓦","千米")).gap)

    def test_no_fragment_or_stale_page(self):
        for page in ("这是错误说法，"+P,"新版本。","🌳🌳🌳"+P):
            self.assertTrue(read_detail(L,[hit(P,max(0,len(page)-len(P)))],lambda *_:page).gap)
        self.assertTrue(read(L,P[:-1]).gap)

    def test_duplicate_source(self):
        self.assertTrue(read_detail(L,[hit(P),hit(P,source="乙.txt")],lambda *_:P).gap)
        self.assertIn("[1]",read_detail(L,[hit(P),hit(P)],lambda *_:P).answer)

    def test_same_page_context(self):
        lead="云山馆是自然博物馆。"
        body="展出的藏品中包括镇馆之宝“飞鸟”云山龙。"
        q="云山馆的镇馆之宝是什么？"
        self.assertIn("云山龙[1]",read_detail(q,[hit(body,len(lead)),hit(lead)],lambda *_:lead+body).answer)
        self.assertIsNone(read_detail(q,[hit(body,len(lead))],lambda *_:lead+body))
        self.assertIsNone(read_detail(q,[hit(body,len(lead)+1),hit(lead)],lambda *_:lead+"。"+body))
        self.assertTrue(read(q,lead+"另一家博物馆的展品如下。"+body).gap)

    def test_roads(self):
        q="海星路全长多少？"
        self.assertIn("约3公里",read(q,"海星路是一条主干道。全路长约3公里、宽20米。").answer)
        self.assertIsNone(read(q,"海星路是一条主干道。湖光路也在附近。全路长约3公里。"))

    def test_vehicle(self):
        q="蓝鸟10.5（BX）后改被什么车取代？"
        r=read(q,"蓝鸟10.5米（BX）改由灰雁11.2米（GX）取代。")
        self.assertIn("灰雁11.2米（GX）",r.answer)
        self.assertIsNone(read(q,"蓝鸟10.5米（CX）改由灰雁11.2米（GX）取代。"))

    def test_replay(self):
        for label,q,answer,spans,warn in CASES:
            with self.subTest(label=label):
                hits=[hit(v,source=str(i)) for i,v in enumerate(spans)]
                c=review(answer,hits)
                orig=c[0]["claim"],c[0]["refs"][:]
                check_targets(q,c,hits,lambda s,p:spans[int(s)])
                self.assertEqual(orig,(c[0]["claim"],c[0]["refs"]))
                if label!="同义改写":
                    self.assertEqual(warn,c[0]["status"] in ("mismatch","uncertain"))
                if label=="两处候选":
                    self.assertEqual(c[0]["status"],"uncertain")
                    self.assertEqual(len(c[0]["locations"]),2)

    def test_whole_quote_with_classification(self):
        doc="花纹鱼，俗名为海星，为近海鱼。"
        q="花纹鱼的俗名叫什么？"
        for text,flag in ((doc,False),(doc.replace("海星","红星"),True)):
            hits=[hit(doc)]
            c=review(text+"[1]",hits)
            check_targets(q,c,hits,lambda *_:doc)
            self.assertEqual(bool(c[0].get("target")),flag)

    def test_no_override(self):
        for msg in ["星云终端。","星云终端[9]。","星云终端[1]。"]:
            for page in (None, A):
                c=review(msg,[hit(B)])
                old=dict(c[0])
                check_targets(Q,c,[hit(B)],lambda *_:page)
                self.assertEqual(old,c[0])

    def test_http_completed_and_interrupted(self):
        q="青林谷的入口在哪里？"
        first,second="🌳。东河车站为青林谷入口。","青林谷位于北城。"
        with TemporaryDirectory() as temp,patch("app.setup_logging"),patch("app.urllib.request.urlopen") as remote:
            app=create_app(replace(Config.load(Path(temp)),evidence_gate=True))
            e=app.extensions["engine"]
            e._matrix,e._error=object(),None
            with patch.object(e,"search",return_value=([hit(first),hit(second,source="其他.txt")],.94)), \
                    patch.object(e,"page_text",side_effect=lambda s,_:second if s=="其他.txt" else first):
                for reason in ("stop","length"):
                    answer="入口位于东河车站[2]。"
                    remote.return_value.__enter__.return_value=[json.dumps(dict(
                        message={"content":answer},done=True,done_reason=reason)).encode()]
                    client=app.test_client()
                    r=client.post("/api/chat",json=dict(message=q,review=True),buffered=True)
                    events=[json.loads(line) for line in r.data.splitlines()]
                    self.assertEqual(events[0]["delta"],answer)
                    self.assertEqual(client.get("/api/history").json["messages"][-1]["content"],answer)
                    check=events[-1]["checks"][0]
                    self.assertEqual(bool(check.get("target")),reason=="stop",check)
                    if reason=="stop":
                        self.assertEqual(check["refs"],[2])
                        self.assertEqual(check["locations"][0]["start"],2)
