from dataclasses import replace
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from app import Config, create_app
from citation_review import check_citation, annotate
from claim_review import review
from scripts.citation_cases import Q, A, B, R
from scripts.eval_citations import controls, review_case


def hit(t):
    return dict(text=t, source="山河.txt", page=0, char_start=0, char_end=len(t), score=.96)


class Completion(unittest.TestCase):
    def test_frozen_replay(self):
        cases = list(controls())
        self.assertEqual((len(cases), sum(bool(c["expected"]) for c in cases)), (40, 8))
        for c in cases:
            with self.subTest(c["name"]):
                self.assertEqual(c["expected"], c["appended"])

    def test_coverage_lists(self):
        h = [hit(A)]
        for reply, missing, extra in [
                ("青石鱼又名石鲤。", ["蓝鱼"], []),
                ("青石鱼又名蓝鱼、银鲤。[1]", ["石鲤"], ["银鲤"])]:
            audit = check_citation(Q, reply, h, lambda *a: A)
            checks = review(reply, h)
            annotate(checks, audit)
            c = checks[0]
            self.assertEqual(c["coverage"]["missing"], missing)
            self.assertEqual(c["coverage"]["extra"], extra)
            self.assertEqual(c["status"], "mismatch")
            self.assertNotIn("auto_cited", c)

    def test_existing_reference(self):
        hits = [hit(A), hit("红花生于河边。")]
        for n, status in [(0, "invalid"), (1, "verified_list"), (2, "mismatch"), (23, "invalid")]:
            for reply in (A+f"[{n}]", A[:-1]+f"[{n}]。"):
                checks = review(reply, hits)
                audit = check_citation(Q, reply, hits, lambda *a: A)
                annotate(checks, audit)
                self.assertEqual(checks[0]["status"], status)
                self.assertFalse(audit.get("append"))

    def test_stale_or_partial_page(self):
        for h, p in [(hit(A), A+"此条作废。"), (hit(A), None), (hit(A), B),
                     (dict(hit(A), char_start=1), A), (dict(hit(A), prompt_text="其他"), A)]:
            audit = check_citation(Q, A, [h], lambda *a: p)
            self.assertEqual(audit["state"], "uncertain")
            self.assertEqual(audit["locations"], [])

    def test_clipped_and_conditional(self):
        for doc in ("若下列条件成立，\n"+B, "草案。\n"+B, "去年。\n"+B+"今年由孙雨接任。",
                    B+"本条仅用于试点。", B+"此为传言。", B+"负责人为林山。"):
            self.assertFalse(check_citation(R, B, [hit(doc)], lambda *a: doc).get("append"))

    def test_separate_review_standard(self):
        row = dict(refusal=False, answer="甲、乙。[1]", ok=False, cited=False,
                   sources=[dict(source="x", page=0, start=0, end=6)])
        def evaluate(**kw):
            return review_case(dict(row, **kw), "别名甲、乙。", "x", "别名甲、乙。", ("甲、乙",))
        self.assertTrue(evaluate()["paired"])
        self.assertFalse(evaluate()["legacy"])
        for a in ("甲。", "甲。[1]", "并非甲、乙。[1]", "甲、乙。[3]", "甲、乙。[1][2]", "甲、乙。"):
            self.assertFalse(evaluate(answer=a)["paired"])
        self.assertFalse(evaluate(sources=[dict(row["sources"][0], start=2)])["paired"])
        self.assertFalse(evaluate(refusal=True)["paired"])

    def test_other_claims_are_untouched(self):
        for q, reply in [(Q, A+"第三项不确定"), (Q, A+"\n"), (Q, "蓝鱼。"), (Q, A+"[2][3]"),
                         ("那它呢？", A), ("青石鱼和小青石鱼又叫什么？", A), (Q, "知识库中未找到相关内容。")]:
            self.assertIsNone(check_citation(q, reply, [hit(A)], lambda *a: A))

    def test_language_transcription(self):
        q = "山海人称他们自己的语言为什么？"
        a = "山海人称他们自己的语言为 Lima [la]。"
        for doc in (a+"以上说法有误。", a.replace("[la]", "[li]"), a.replace("自己", "邻居")):
            self.assertFalse((check_citation(q, a, [hit(doc)], lambda *x: doc) or {}).get("append"))

    def test_http_stream_and_saved_history(self):
        # This wording exercises model streaming and auto-citation. The direct
        # extraction path for Q is covered separately in test_name_evidence.
        question = "青石鱼又被称为什么？"
        with tempfile.TemporaryDirectory() as tmp, patch("app.setup_logging"):
            for gate, reason, expected in [(True, "stop", A+"[1]"), (False, "stop", A),
                                           (True, "length", A), (True, None, A)]:
                app = create_app(replace(Config.load(Path(tmp)), evidence_gate=gate))
                eng = app.extensions["engine"]
                eng._matrix, eng._error = object(), None
                for review_mode in (True, False):
                    events = [{"message": {"content": x}} for x in (A[:3], A[3:])]
                    if reason:
                        events.append({"done": True, "done_reason": reason})
                    with patch.object(eng, "search", return_value=([hit(A)], .96)), \
                         patch.object(eng, "page_text", return_value=A), \
                         patch("app.urllib.request.urlopen") as net:
                        net.return_value.__enter__.return_value = [json.dumps(e).encode() for e in events]
                        client = app.test_client()
                        res = client.post("/api/chat", json=dict(message=question, review=review_mode), buffered=True)
                        if review_mode:
                            lines = list(map(json.loads, res.data.splitlines()))
                            self.assertEqual("".join(e.get("delta", "") for e in lines), expected)
                            check = lines[-1]["checks"][0]
                            self.assertEqual(check.get("auto_cited", False), expected != A)
                            if expected != A:
                                self.assertEqual(check["refs"], [1])
                                self.assertEqual(check["locations"][0]["text"], A)
                        else:
                            self.assertEqual(res.data.decode(), expected)
                        self.assertEqual(client.get("/api/history").json["messages"][-1]["content"], expected)
                        self.assertEqual(net.call_count, 1)
