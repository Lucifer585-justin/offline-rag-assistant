"""Offline checks for the holdout manifest and the error denominators."""
import json
import unittest

from scripts.eval_holdout import ROOT, HOLDOUT17_SHA, digest
from scripts.eval_v17 import summarize


class EvaluationTests(unittest.TestCase):
    def test_holdout_fingerprint_and_split(self):
        data = (ROOT / "data/eval/v17_holdout.json").read_text(encoding="utf8")
        self.assertEqual(digest(data.encode()), HOLDOUT17_SHA)
        fixed = json.loads(data)
        docs, questions = fixed["documents"], fixed["questions"]
        self.assertEqual(len(docs), 30)
        self.assertEqual(len({d["sha256"] for d in docs}), 30)
        self.assertEqual(sum(d["in_library"] for d in docs), 20)
        self.assertEqual(len(questions), 50)
        self.assertEqual(len({q["id"] for q in questions}), 50)
        self.assertEqual({q["article"] for q in questions}, {d["article"] for d in docs})
        for d in docs:
            self.assertNotIn("context", d)
            self.assertEqual(sum(q["article"] == d["article"] for q in questions),
                             2 if d["in_library"] else 1)

    def test_refusals_and_errors_are_disjoint(self):
        rows = [dict(id=i, negative=negative, refusal=refused, ok=ok,
                     anchored=not negative and not refused, cited=False, ms=i)
                for i, (negative, refused, ok) in enumerate([
                    (False, False, True), (False, False, False), (False, True, False),
                    (True, False, False), (True, True, True)])]
        stats = summarize(rows)
        self.assertEqual(stats["anchored"], 2)
        self.assertEqual(stats["joint"], 0)
        self.assertEqual(stats["strict_errors"], 2)
        self.assertEqual(stats["review_ids"], [1, 3])
        self.assertEqual(stats["false_accept"], 1)
        self.assertEqual(stats["false_refusal"], 1)
        self.assertEqual(stats["refusal_pct"], 40)
        self.assertEqual(stats["p50_ms"], 2)
