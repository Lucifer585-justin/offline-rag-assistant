import base64
import json
from dataclasses import replace
from pathlib import Path
import tempfile
import unittest
from unittest.mock import Mock, patch

import numpy as np

from app import Config, create_app
from resource_policy import coalesce, context_plan
from scripts.answer_diagnostics import boundary_review, diagnose
from scripts.eval_resources import fixture


class ResourcePolicy(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.cfg = replace(Config.load(Path(tmp.name)), num_ctx=8192, reserve_output=1200,
                           model="qwen2.5-coder:7b", top_k=3, evidence_gate=True, min_score=.55)
        with patch("app.setup_logging"):
            self.app = create_app(self.cfg)
        self.engine = self.app.extensions["engine"]
        self.engine._error = None
        self.engine._matrix = np.array([[1., 0.]])
        self.page, self.hits, self.q, _ = fixture(1)
        self.engine.page_text = Mock(return_value=self.page)

    def test_union_keeps_verbatim_and_does_not_mutate(self):
        old = [dict(h) for h in self.hits]
        a, = coalesce(self.engine, self.hits)
        self.assertEqual((a["text"], a["char_start"], a["char_end"]), (self.page, 0, len(self.page)))
        self.assertIn("不得", a["text"])
        self.assertIn("37箱", a["text"])
        self.assertEqual(self.hits, old)

    def test_join_and_gap(self):
        page = "🌿" + self.page
        self.engine.page_text.return_value = page
        def span(x, y):
            return dict(self.hits[0], char_start=x, char_end=y, text=page[x:y])
        parts = [span(0, 25), span(25, 56), span(56, len(page))]
        self.assertEqual(coalesce(self.engine, parts)[0]["text"], page)
        with_gap = [span(0, 24), *parts[1:]]
        self.assertEqual(len(coalesce(self.engine, with_gap)), 2)
        self.assertEqual(coalesce(self.engine, parts[::-1]), parts[::-1])

    def test_skip_metadata_and_stale_offsets(self):
        for extra in (dict(source="另一个.txt"), dict(page=2), dict(prompt_text="表格"),
                      dict(char_start=7), dict(part_ids=[1]), dict(bilingual=True),
                      dict(support="title"), dict(doc_terms=["箱"])):
            hits = [self.hits[0], dict(self.hits[1], **extra)]
            self.assertEqual(coalesce(self.engine, hits), hits)
        self.engine.page_text.return_value = "已更新"
        self.assertEqual(coalesce(self.engine, self.hits), self.hits)

    def test_window_never_expands_or_trims(self):
        short = [dict(content="你好")]
        self.assertEqual(context_plan(self.cfg, short, "compact"), (4096, "short"))
        self.assertEqual(context_plan(self.cfg, short, "auto")[0], 8192)
        self.assertEqual(context_plan(replace(self.cfg, num_ctx=2048), short, "compact")[0], 2048)
        self.assertEqual(context_plan(replace(self.cfg, model="other"), short, "compact"), (8192, "model"))
        self.assertEqual(context_plan(replace(self.cfg, reserve_output=4000), short, "compact")[0], 8192)
        self.assertEqual(context_plan(self.cfg, [dict(content="题"*1024), *short], "compact"), (8192, "length"))

    def test_stream_labels_window_and_metrics(self):
        for mode, count, window in (("auto", 1, 8192), ("compact", 1, 4096), ("off", 2, 8192)):
            with patch.object(self.engine, "search", return_value=(self.hits, .84)), \
                    patch("urllib.request.urlopen") as send:
                events = [dict(message=dict(content="37箱[1]。")), dict(done=True, eval_count=7, prompt_eval_count=20)]
                send.return_value.__enter__.return_value = [json.dumps(e).encode() for e in events]
                resp = self.app.test_client().post("/api/chat", json=dict(message=self.q, review=True, resource_mode=mode))
                lines = list(map(json.loads, resp.get_data().splitlines()))
                send.assert_called_once()
                body = json.loads(send.call_args.args[0].data)
                self.assertEqual(body["options"]["num_ctx"], window)
                self.assertEqual(len(json.loads(base64.b64decode(resp.headers["X-Sources"]))), count)
                self.assertEqual(body["messages"][0]["content"].count("临时人员不得"), count)
                self.assertEqual(lines[-1]["metrics"]["eval_count"], 7)
                self.assertEqual(lines[0]["delta"], "37箱[1]。")
                self.assertEqual(json.loads(resp.headers["X-Ctx"])["resources"]["merged"], 2-count)

    def test_no_unintended_merge_or_shortening_with_history(self):
        history = [dict(role="user", content="甲方不得委托乙方。" * 70),
                   dict(role="assistant", content="已记录。")]
        messages = []
        for mode in ("off", "compact"):
            with patch.object(self.engine, "search", return_value=(self.hits, .84)), \
                    patch("app.SessionStore.history", return_value=history), \
                    patch("urllib.request.urlopen") as send:
                send.return_value.__enter__.return_value = [b'{"message":{"content":"ok"},"done":true}']
                client = self.app.test_client()
                # A session is created for the first request. Both turns use mock history.
                client.post("/api/chat", json=dict(message=self.q, resource_mode=mode)).get_data()
                resp = client.post("/api/chat", json=dict(message=self.q, resource_mode=mode))
                self.assertEqual(resp.get_data(as_text=True), "ok")
                request = json.loads(send.call_args.args[0].data)
                self.assertEqual(request["options"]["num_ctx"], 8192)
                messages.append(request["messages"][1:-1])
                if mode == "compact":
                    plan = json.loads(resp.headers["X-Ctx"])["resources"]
                    self.assertEqual(plan["reason"], "length")
        self.assertEqual(messages, [history, history])

    def test_contiguous_renumbering_keeps_external_reference(self):
        h = self.hits
        second = dict(h[1], char_start=h[0]["char_end"], text=self.page[h[0]["char_end"]:])
        other = dict(h[1], source="外库.txt")
        with patch.object(self.engine, "search", return_value=([h[0], second, other], .84)), \
                patch("urllib.request.urlopen") as send:
            send.return_value.__enter__.return_value = [b'{"message":{"content":"ok [2]"},"done":true}']
            resp = self.app.test_client().post("/api/chat", json=dict(message=self.q))
            self.assertEqual(resp.get_data(as_text=True), "ok [2]")
            refs = json.loads(base64.b64decode(resp.headers["X-Sources"]))
            self.assertEqual([(r["source"], r["n"]) for r in refs], [("领用细则.txt", 1), ("外库.txt", 2)])
            self.assertEqual(refs[0]["end"], len(self.page))
            self.assertEqual(json.loads(resp.headers["X-Ctx"])["resources"]["saved_chars"], 0)
            body = json.loads(send.call_args.args[0].data)
            self.assertIn("[2] 来源：外库.txt", body["messages"][0]["content"])
            self.assertNotIn("[3]", body["messages"][0]["content"])

    def test_unknown_mode(self):
        for value in ([], 1, "unsafe"):
            self.assertEqual(self.app.test_client().post("/api/chat", json=dict(
                message=self.q, resource_mode=value)).status_code, 400)

    def test_short_field_only_direct(self):
        e = self.engine
        e.embed = lambda _: np.array([[.59, (1-.59**2)**.5]])
        for t, expected in (("山桃俗名为红果。", "红果"), ("山桃俗名为红果。山桃俗名为青果。", "无法唯一确认"),
                            ("小山桃俗名为甜果。", "未找到"), ("山桃俗名尚未确定。", "无法唯一确认")):
            e._rows = [dict(text=t, source="记录.txt", page=0, char_start=0, char_end=len(t))]
            e.page_text.return_value = t
            with patch("urllib.request.urlopen") as send:
                resp = self.app.test_client().post("/api/chat", json=dict(message="山桃有哪些俗名？"))
                self.assertIn(expected, resp.get_data(as_text=True))
                send.assert_not_called()
                self.assertNotIn("resources", json.loads(resp.headers["X-Ctx"]))
            self.assertFalse(e.search("山桃有哪些俗名？", min_score=.55)[0])
            e.page_text.return_value = "前缀" + t
            self.assertFalse(e.search("山桃有哪些俗名？")[0])

    def test_flags_do_not_rescore(self):
        page = "前段。青桥于1990年建成。"
        it = dict(q="青桥于哪年建成？", evidence=[dict(source="A", page=1, anchor=page)])
        r = dict(negative=False, refusal=False, ok=True, expected="1990年", anchored=False,
                 sources=[dict(source="A", page=1, start=3, end=len(page))], answer="1990年[1]")
        self.assertTrue(boundary_review(it, r, {("A",1):page}))
        self.assertFalse(r["anchored"])
        r["sources"][0]["start"] += 1
        self.assertFalse(boundary_review(it, r, {("A",1):page}))
        r.update(ok=False, cited=True, anchored=True, expected="甲·乙，丙·丁", answer="甲·乙、丙·丁[1]")
        self.assertIn("list_punctuation_review", diagnose(r))
        self.assertFalse(r["ok"])
        self.assertNotIn("list_punctuation_review", diagnose(dict(r, answer="丙·丁、甲·乙[1]")))
