import io
import json
import sys
import unittest
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from app import NO_HIT_ANSWER, create_app
from config import Config
from evidence_gate import assess
from eval_rag import restore_hits, run
from types import SimpleNamespace


def passage(text, page=1, score=.84):
    return dict(text=text, source="handbook.pdf", page=page, char_start=0, score=score)


class EvidenceTests(unittest.TestCase):
    def test_paired_fields(self):
        pairs = [
            ("服务台邮箱是什么", "服务台邮箱为 help@example.org"),
            ("培训报名链接是什么", "培训报名请访问 https://example.org/r"),
            ("电池的采购单价是多少", "电池的采购单价为89元"),
            ("项目截止日期是哪天", "项目截止日期 2025年10月12日"),
            ("投影仪的序列号是多少", "投影仪序列号：P-190"),
            ("研讨会有多少人", "研讨会参加人数为72人"),
            ("工具链版本是什么", "工具链版本为 12.5"),
            ("风扇型号是什么", "风扇型号为 AX310"),
            ("作业运行时间是多少", "作业运行时间为 8 秒"),
            ("产品合格率是多少", "产品合格率为 95%"),
        ]
        for question, answer in pairs:
            with self.subTest(question=question):
                self.assertFalse(assess(question, [passage(answer)]).blocked)
                self.assertTrue(assess(question, [passage(question + "？请查阅其他资料。")]).blocked)

    def test_specific_model(self):
        self.assertFalse(assess("Ｘ９０售价是多少", [passage("X90 价格为 400 元")]).blocked)
        self.assertTrue(assess("X90售价是多少", [passage("X900 售价为 400 元")]).blocked)
        self.assertTrue(assess("X90售价是多少", [passage("X90"), passage("X900 售价为 400 元", 2)]).blocked)

    def test_concept_and_units(self):
        for q, text in [("什么是序列号", "序列号用于唯一标识设备"),
                        ("如何计算命中率", "命中次数除以总次数"),
                        ("128KB缓存有什么作用", "高速缓存用于加快访存")]:
            self.assertFalse(assess(q, [passage(text)]).blocked)

    def test_unrelated_field(self):
        docs = [passage("图书馆已开馆"), passage("游泳馆邮箱为 abc@example.org", 2)]
        self.assertTrue(assess("图书馆邮箱是什么", docs).blocked)

    def test_no_hits_and_off(self):
        self.assertEqual(assess("问题", [], False).state, "empty")
        self.assertFalse(assess("电机单价是多少", [passage("电机")], False).blocked)

    def test_replay_integrity(self):
        cfg = SimpleNamespace(embed_model="test", min_score=.55, min_margin=.015, bm25_min=8)
        h = passage("设备信息")
        engine = SimpleNamespace(cfg=cfg, _rows=[h], search=lambda q,top_k: ([h],.84))
        data = {"version":2,"split":"fixture","items":[{"id":"a","q":"设备序列号是多少",
                "expect":"miss","kind":"near","evidence":[]}]}
        base = run(engine, data, 3, enabled=False)
        engine.search = None
        new = run(engine, data, 3, baseline=base)
        self.assertEqual(new["summary"]["rejection_rate"],1)
        self.assertEqual(run(engine, data, 3, baseline=new, enabled=False)["summary"],base["summary"])
        for stale in (dict(base, corpus="stale"), dict(base, k=2), dict(base, results=[])):
            with self.assertRaises(ValueError):
                list(restore_hits([h], data, 3, stale))
        base["results"][0]["candidates"][0]["start"] = 404
        with self.assertRaises(ValueError):
            list(restore_hits([h], data, 3, base))


class ChatTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.config = replace(Config.load(Path(tmp.name)), evidence_gate=True)
        with patch("app.setup_logging"):
            self.app = create_app(self.config)
        self.app.testing = True
        self.client = self.app.test_client()
        self.engine = self.app.extensions["engine"]
        self.engine._matrix = object()
        self.engine._error = None
        context = patch("app.urllib.request.urlopen")
        self.http = context.start()
        self.addCleanup(context.stop)
        self.http.return_value = io.BytesIO(b'{"message":{"content":"answer [1]"},"done":true}\n')

    def post(self, question, hits):
        with patch.object(self.engine,"search",return_value=(hits,.84)):
            response = self.client.post("/api/chat", json={"message": question}, buffered=True)
        self.assertEqual(response.status_code, 200)
        return response

    def test_missing_value_does_not_generate(self):
        r = self.post("投影仪的序列号是多少？", [passage("投影仪通过 HDMI 连接")])
        self.assertEqual(r.headers["X-Evidence"], "insufficient")
        self.assertEqual(r.headers["X-Sources"], "W10=")
        self.assertEqual(json.loads(r.headers["X-Ctx"])["reason"], "missing_identifier")
        self.assertIn("明确编号", r.get_data(as_text=True))
        self.assertEqual(self.client.get("/api/history").json["messages"][-1]["content"], r.get_data(as_text=True))
        self.http.assert_not_called()

    def test_no_hits(self):
        r = self.post("这台设备产自哪里", [])
        self.assertEqual(r.get_data(as_text=True), NO_HIT_ANSWER)
        self.http.assert_not_called()

    def test_budget(self):
        docs = [passage("电池规格。" * 1250), passage("电池采购单价为90元",2)]
        self.assertFalse(assess("电池采购单价是多少", docs).blocked)
        r = self.post("电池采购单价是多少", docs)
        self.assertEqual(r.headers["X-Evidence"], "insufficient")
        self.http.assert_not_called()

    def test_positive_stream(self):
        r = self.post("电池采购单价是多少", [passage("电池采购单价为90元")])
        self.assertEqual(r.headers["X-Evidence"], "candidate")
        self.assertEqual(r.get_data(as_text=True), "answer [1]")
        self.http.assert_called_once()

    def test_budget_drops_second_question(self):
        parts = ["电池单价是多少", "电池版本是什么"]
        docs = [dict(passage("电池单价90元。" * 1200), subquestions=parts, part_ids=[1]),
                dict(passage("电池版本 v2.3",2), subquestions=parts, part_ids=[2])]
        r = self.post("，".join(parts), docs)
        self.assertEqual(json.loads(r.headers["X-Ctx"])["part_count"], 2)
        self.assertIn("第 2 个子问题", r.get_data(as_text=True))
        self.http.assert_not_called()

    def test_meta(self):
        r = self.post("我刚才问了什么？", [])
        self.assertEqual(r.headers["X-Evidence"], "history")
        self.http.assert_called_once()

    def test_empty_store(self):
        self.engine._matrix = None
        r = self.post("你好", [])
        self.assertEqual(r.headers["X-Evidence"], "plain")
        self.http.assert_called_once()

    def test_memory_prefix_does_not_skip_missing_value(self):
        r = self.post("你记得投影仪的序列号是多少吗", [passage("投影仪支持4K")])
        self.assertEqual(r.headers["X-Evidence"], "insufficient")
        self.http.assert_not_called()

    def test_transaction_rollback_and_close(self):
        import sqlite3
        store = self.app.extensions["store"]
        store.touch("kept")
        with self.assertRaisesRegex(RuntimeError, "rollback"):
            with store._conn() as db:
                db.execute("delete from sessions where sid='kept'")
                raise RuntimeError("rollback")
        self.assertTrue(store.exists("kept"))
        with self.assertRaises(sqlite3.ProgrammingError):
            db.execute("select 1")
