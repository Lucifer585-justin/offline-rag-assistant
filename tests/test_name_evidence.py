import json
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from app import Config, create_app
from bm25 import BM25, tokenize
from evidence_gate import terms
from name_evidence import index_names, name_query, read_name
from scripts.name_controls import name_controls


def hit(text, file="资料.txt", start=0):
    return dict(source=file, page=0, text=text, char_start=start, char_end=start+len(text))


class NameTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with patch("app.setup_logging"):
            self.app = create_app(replace(Config.load(Path(tmp.name)), evidence_gate=True,
                                          rerank=False, top_k=3, min_score=.55, bm25_min=8.))
        self.engine = self.app.extensions["engine"]

    def load(self, docs, similar=False):
        eng = self.engine
        eng._rows = [hit(t, src) for src,t in docs.items()]
        eng._names = index_names(eng._rows)
        eng._matrix = np.array([[1.,0.] if similar else [0.,1.]] * len(docs))
        eng._error = None
        eng._bm25 = BM25()
        eng._bm25.fit(list(docs.values()))
        eng.embed = lambda qs:np.array([[1.,0.]]*len(qs))
        eng.page_text = lambda f,p:docs[f]

    def test_tokenizer(self):
        with patch("bm25._HAS_JIEBA", False):
            self.assertEqual(tokenize("短䲟又名𠮷"), ["短䲟","䲟又","又名","名𠮷"])
            self.assertFalse(tokenize("的"))
        self.assertIn("短䲟", terms("短䲟又名什么？"))

    def test_questions(self):
        for q in ("它又叫什么？", "金湾和东金湾又称什么？", "哪里叫金湾？", "长鱼为什么又叫带鱼？",
                  "这座山简称什么？", "它的别名是什么？", "许先生的职业是什么？"):
            self.assertIsNone(name_query(q), q)

    def test_api(self):
        docs,items = name_controls()
        for similar in (False, True):
            self.load(docs, similar)
            with patch("app.urllib.request.urlopen") as model:
                for _,q,src,key in items:
                    with self.subTest(q=q, similar=similar):
                        client = self.app.test_client()
                        r = client.post("/api/chat",json=dict(message=q,review=True), buffered=True)
                        self.assertEqual(r.status_code, 200)
                        if not src:
                            self.assertIn(r.headers["X-Evidence"], ("insufficient","empty"))
                            continue
                        events = list(map(json.loads,r.get_data().splitlines()))
                        self.assertIn(key+"[1]",events[0]["delta"])
                        check = events[-1]["checks"][0]
                        loc = check["locations"][0]
                        self.assertTrue(check["detail"])
                        self.assertEqual(docs[src][loc["start"]:loc["end"]],loc["text"])
                        self.assertIn(key,loc["text"])
                model.assert_not_called()

    def test_conflicts_beyond_k(self):
        self.load({str(i):"石峡又称绿谷。" for i in range(3)} | {"last":"石峡又称蓝谷。"})
        r = self.app.test_client().post("/api/chat",json=dict(message="石峡又称什么？"), buffered=True)
        self.assertEqual(r.headers["X-Evidence"],"insufficient")
        self.assertIn("全部核对",r.get_data(as_text=True))

    def test_min_score_override(self):
        self.load({"x":"石峡又称绿谷。"})
        q = "石峡又叫什么？"
        self.assertTrue(self.engine.search(q)[0])
        self.assertFalse(self.engine.search(q,min_score=.8)[0])

    def test_page_boundaries(self):
        spec = name_query("栎又叫什么？")
        text = "栎又名青木。"
        for h, page in ((hit(text, start=1),"水"+text), (hit(text),text[1:]),
                        (hit(text[:-1]),text),(hit(text),None),(hit(text),text+"勘误：此前记录不实。")):
            self.assertTrue(read_name(spec,[h],lambda *_:page).gap)
        self.assertTrue(read_name(spec,[hit(text)]*2,lambda *_:text).answer)

    def test_uncertainty(self):
        for t in ("栎又名尚未确认。","栎又名青木或蓝木。","栎又名青木，但仅限南方。","栎又名青木，又称蓝木。",
                  "栎又名青木的说法有误。","栎又名青木。栎不再又名青木。","栎又名青木是一种误传。"):
            self.assertTrue(read_name(name_query("栎又名什么？"),[hit(t)],lambda *_:t).gap,t)

    def test_parallel_names(self):
        t = "青石鱼又名蓝鱼、石鲤。"
        self.load({"鱼.txt": t})
        with patch("app.urllib.request.urlopen") as model:
            for review in (False, True):
                client = self.app.test_client()
                r = client.post("/api/chat",json=dict(message="青石鱼又叫什么？",review=review), buffered=True)
                answer = json.loads(r.data.splitlines()[0])["delta"] if review else r.get_data(as_text=True)
                self.assertEqual(answer,"青石鱼的别名是蓝鱼、石鲤[1]。")
                self.assertEqual(answer,client.get("/api/history").json["messages"][-1]["content"])
            model.assert_not_called()
        for t, expected in (("青石鱼又名蓝鱼、石鲤，沿海俗称蓝鲤。","蓝鱼、石鲤"),
                            ("青石鱼又名蓝鱼、石鲤或银鱼。","蓝鱼、石鲤或银鱼")):
            self.assertIn(expected+"[1]",read_name(name_query("青石鱼又叫什么？"),[hit(t)],lambda *_:t).answer)

    def test_switch_topic(self):
        self.load({"a":"青林又名蓝山。","b":"白山又名云岭。"})
        client = self.app.test_client()
        for q,key in (("青林又名什么？","蓝山"),("白山又名什么？","云岭")):
            r = client.post("/api/chat",json=dict(message=q),buffered=True)
            self.assertIn(key,r.get_data(as_text=True))
