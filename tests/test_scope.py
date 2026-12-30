"""Exercise evidence binding with no model calls or user data."""
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from app import create_app
from config import Config
from evidence_gate import assess
from scope_evidence import resolve_scope


def passages(*texts):
    return [dict(text=t, source=f"note{i}.txt", page=0, char_start=0, char_end=len(t), score=.89)
            for i, t in enumerate(texts, 1)]


def decide(q, *texts):
    return assess(q, passages(*texts))


class ScopeTests(unittest.TestCase):
    def test_partial_is_not_whole(self):
        for text in ("柳泉铁路北段全长52公里。南段全长19公里。", "柳泉铁路，全长数据暂缺。支线全长7公里。",
                     "柳泉铁路的上行段，主线全长7公里。", "柳泉铁路起于柳江。另一条线路全长23公里。"):
            with self.subTest(text=text):
                self.assertIn("总长", decide("柳泉铁路全长多少公里？", text).detail)

    def test_separate_distance_and_speed(self):
        for t in ("柳泉铁路全长90公里/小时", "柳泉铁路全长90公里左右", "柳泉铁路全长90公里的说法有误",
                  "柳泉铁路计划全长90公里", "新柳泉铁路全长90公里", "柳泉铁路全长90公里至96公里"):
            with self.subTest(t=t):
                self.assertTrue(decide("柳泉铁路总长是多少公里？", t).blocked)

    def test_exact_segment(self):
        t = "柳泉铁路东段全长18.4公里。柳泉铁路全长87公里。"
        self.assertIn("18.4公里", decide("柳泉铁路东段全长多少公里？", t).extract)
        self.assertIn("87公里", decide("柳泉铁路总长度是多少？", t).extract)

    def test_conflicting_sources(self):
        t = "柳泉铁路全长52公里。"
        self.assertIn("不同结果", decide("柳泉铁路全长多少公里？", t, t.replace("52","96")).detail)
        self.assertIn("[1]", decide("柳泉铁路全长多少公里？", t, t).extract)

    def test_region_from_list(self):
        t = "灯塔，亦称明塔，在南城多称为光楼（守望楼），山北地区称引航台。"
        self.assertIn("引航台 [2]", decide("灯塔在山北地区被称为什么？", "石塔在山北地区叫青石塔。", t).extract)
        self.assertNotIn("光楼", decide("灯塔在山北地区叫什么？", t).extract)

    def test_temporal_and_domain_names_are_not_locations(self):
        for phrase in ("过去", "古代", "二十世纪初", "汉朝", "十九世纪", "当时", "医学领域", "日语中"):
            self.assertIsNone(resolve_scope(f"某民族在{phrase}被称为什么？", passages("某民族过去称为甲族。")))

    def test_region_boundaries(self):
        for t in ("石灯塔在山北地区称为火楼。", "灯塔在南城称为光楼。山北地区称木台。",
                  "灯塔在南城称为光楼，石塔在山北地区称为青石塔。", "灯塔在山北地区并不称为光楼。"):
            with self.subTest(t=t):
                self.assertTrue(decide("灯塔在山北地区叫什么？", t).blocked)

    def test_year_and_type(self):
        t = "设备 T-880 在2021年采购价为310元，2022年采购价为290元，售价为360元。"
        self.assertIn("290元", decide("T-880 在2022年的采购价格是多少？", t).extract)
        self.assertIn("360元", decide("2022年T-880的售价是多少？", t).extract)
        self.assertTrue(decide("T-880 在2021年的售价是多少？", t).blocked)

    def test_model_and_source(self):
        q = "控制器 RK90 在2023年采购价是多少？"
        for t in ("RK900在2023年采购价为12元", "RK90在2023年售价为12元。采购价为9元。",
                  "RK90在2022年采购价为12元，RK91在2023年采购价为13元。"):
            self.assertTrue(decide(q, t).blocked)
        self.assertTrue(decide(q, "RK90在2023年采购价为12元。", "RK90在2023年采购价为13元。").blocked)

    def test_id_pattern(self):
        self.assertFalse(decide("1957年飞机改良型号是什么？", "1957年飞机改良型为P-260B。").blocked)
        self.assertTrue(decide("1957年飞机改良型号是什么？", "1957年进行了改良。").blocked)

    def test_disabled_and_unrelated(self):
        docs = passages("松桥公路西段全长85公里。")
        self.assertEqual(assess("松桥公路全长多少公里？", docs, False).state, "disabled")
        for q in ("松桥公路为什么修建？", "松桥公路全长多少公里，何时建成？", "这款设备的价格如何计算？"):
            self.assertIsNone(resolve_scope(q, docs))

    def test_compound_gap(self):
        docs = passages("松桥公路全长85公里。", "小河铁路东段长45公里。")
        for i, hit in enumerate(docs, 1):
            hit.update(subquestions=["松桥公路总长多少公里？", "小河铁路全长多少公里？"], part_ids=[i])
        self.assertIn("第 2 个子问题", assess("分别多长？", docs).detail)

    def test_http_scope(self):
        with TemporaryDirectory() as tmp, patch("app.setup_logging"), patch("app.urllib.request.urlopen") as api:
            app = create_app(replace(Config.load(Path(tmp)), evidence_gate=True))
            engine = app.extensions["engine"]
            engine._matrix = object()
            engine._error = None
            for text, state, expected in [("松桥公路全长25公里。", "candidate", "25公里 [1]"),
                                          ("松桥公路南段全长12公里。", "insufficient", "局部里程")]:
                with patch.object(engine, "search", return_value=(passages(text), .89)):
                    response = app.test_client().post("/api/chat", json={"message":"松桥公路总长多少公里？"}, buffered=True)
                self.assertEqual(response.headers["X-Evidence"], state)
                self.assertEqual(json.loads(response.headers["X-Ctx"])["scope"], "length")
                self.assertIn(expected, response.get_data(as_text=True))
            api.assert_not_called()

