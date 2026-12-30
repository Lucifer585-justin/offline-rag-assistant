"""Lock the existing V1.6 chat response types, including streamed review events."""
import base64
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from app import create_app
from config import Config
from name_evidence import index_names


class ChatContractTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        with patch("app.setup_logging"):
            app = create_app(replace(Config.load(Path(tmp.name)), rerank=False, evidence_gate=True))
        self.client = app.test_client()
        self.engine = app.extensions["engine"]
        self.engine._error = None
        self.engine._matrix = np.array([[1., 0.]])
        self.engine.embed = lambda _: np.array([[1., 0.]])

    def shape(self, obj, **fields):
        self.assertEqual({k: type(v) for k, v in obj.items()}, fields)

    def ask(self, text, review=True):
        e = self.engine
        e._rows = [dict(text=text, source="a.txt", page=0, char_start=0, char_end=len(text))] if text else []
        e.page_text = lambda *_: text
        e._names = index_names(e._rows)
        r = self.client.post("/api/chat", json=dict(message="金湾又叫什么？", review=review, rerank=False))
        self.assertEqual(r.status_code, 200)
        self.assertEqual({k for k in r.headers.keys() if k.startswith("X-")},
                         {"X-Rag", "X-Ctx", "X-Sources", "X-Evidence"})
        ctx = json.loads(r.headers["X-Ctx"])
        sources = json.loads(base64.b64decode(r.headers["X-Sources"]))
        self.assertIsInstance(sources, list)
        if text:
            self.shape(ctx["rerank"], state=str, support=str, name_candidates=int)
        else:
            self.shape(ctx["rerank"], state=str)
        if sources:
            self.shape(sources[0], n=int, source=str, page=int, score=float, part_ids=list,
                       start=int, end=int, preview=str)
            self.shape(ctx, **dict.fromkeys("question_tokens system_tokens context_tokens history_tokens "
                                            "history_kept history_dropped total_tokens budget period_labels "
                                            "part_count".split(), int),
                       bilingual=bool, table_answer=bool, contract_answer=bool, byline=bool,
                       scope=str, relation=str, evidence=str, rerank=dict, search_ms=float)
        else:
            self.shape(ctx, blocked_by=str, search_ms=float, reason=str, relation=str,
                       scope=str, part_count=int, rerank=dict, candidates=int)
        body = r.get_data(as_text=True)
        if not text or not review:
            self.assertEqual(r.mimetype, "text/plain")
            self.assertTrue(body)
            return
        self.assertEqual(r.mimetype, "application/x-ndjson")
        first, last = map(json.loads, body.splitlines())
        self.shape(first, delta=str)
        check = last["checks"][0]
        self.shape(check["locations"][0], n=int, start=int, end=int, text=str)
        common = dict(claim=str, refs=list, status=str, reason=str, locations=list)
        if sources:
            self.shape(last, checks=list)
            self.shape(check, **common, relation=str, detail=bool)
        else:
            self.shape(last, checks=list, comparison=list)
            self.shape(last["comparison"][0], n=int, source=str, page=int, score=float)
            self.shape(check, **common)

    def test_answer(self):
        self.ask("金湾又称金沙滩。")

    def test_plain(self):
        self.ask("金湾又称金沙滩。", review=False)

    def test_conflict(self):
        self.ask("金湾又称金沙滩。金湾又称银滩。")

    def test_miss(self):
        self.ask("")
