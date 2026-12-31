"""Compare admitted evidence, field extraction and returned citations in isolated runs."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import sys
from unittest.mock import patch

import eval_review

ROOT = Path(__file__).resolve().parents[1]
SHA = "82ee29cc8f5e98f4948f9e607e833f095677c21a1c239d2f0dab8efbcca17e09"


def frozen(old):
    raw = (ROOT / "data/eval/v19_fields.json").read_text("utf8")
    if sha256(raw.encode()).hexdigest() != SHA:
        raise ValueError("Frozen field fixtures changed")
    sample = json.loads(raw)
    work, context = sample["work"], sample["negative"]
    questions = [c["question"] for c in work + context]
    texts = [t for c in work + context for t in c["documents"]]
    prior = old["work"]
    if (len(set(questions)) != len(questions) or len(set(texts)) != len(texts)
            or set(questions).intersection([c["question"] for c in prior] + old["negative"])
            or set(texts).intersection(t for c in prior for t in c["documents"])):
        raise ValueError("Duplicate question or document")
    return dict(work=work, negative=[c["question"] for c in context], context=context)


def run(data):
    import app

    traces = {}
    assess, read = app.assess, app.read_detail

    def observed(q, hits, enabled):
        decision = assess(q, hits, enabled)
        traces[q] = dict(initial_gate=decision.reason, field=None,
                         candidates=[(h["source"], h["text"]) for h in hits])
        return decision

    def detail(q, hits, page):
        result = read(q, hits, page)
        if result:
            traces[q].update(field=result.field, gap=result.gap, extracted=result.answer)
        return result

    with patch.object(app, "assess", observed), patch.object(app, "read_detail", detail):
        report = eval_review.live(data)
    for row in report["rows"]:
        t = traces[row["question"]]
        candidates = t.pop("candidates")
        row["trace"] = dict(t, sources=[s for s, _ in candidates])
        row["before_gate"] = not row["negative"] and any(
            s == f"work-{row['id']}-0.txt" and row["expected"] in text for s, text in candidates)
        row["alarm"] = any(c["status"] in eval_review.FLAGS for c in row["checks"])
    rows = report["rows"]
    report.update(before_gate=sum(r["before_gate"] for r in rows),
                  false_accepts=sum(r["negative"] and not r["refusal"] for r in rows),
                  flagged_answers=sum(r["alarm"] and not r["refusal"] for r in rows))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--regression-only", action="store_true")
    args = parser.parse_args()
    root = args.root.resolve()
    sys.path[:0] = [str(root), str(root / "scripts")]
    import app
    if Path(app.__file__).resolve().parent != root:
        parser.error("Unexpected app module")
    old = eval_review.dataset()
    sets = {"regression": old}
    if not args.regression_only:
        sets["fields"] = frozen(old)
    results = {}
    for name, data in sets.items():
        results[name] = run(data)
        print(name, {k: v for k, v in results[name].items() if k != "rows"}, flush=True)
    with args.out.open("x", encoding="utf8") as f:
        json.dump(dict(regression_sha=eval_review.SHA, fields_sha=SHA, results=results),
                  f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
