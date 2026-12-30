"""Replay fixed replies and audit selected CMRC answers. No re-grading of the original run."""
import argparse
import json
from pathlib import Path
import re
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from citation_review import check_citation
from rag_engine import clean_text
from scripts.citation_cases import CASES, REVIEWS
from scripts.eval_holdout import sample


def controls():
    for name, q, answer, docs, target in CASES:
        hits = [dict(source=str(i), page=0, text=t, char_start=0, char_end=len(t))
                for i, t in enumerate(docs)]
        audit = check_citation(q, answer, hits, lambda s, p: docs[int(s)]) or {}
        actual = audit.get("append", "")
        if actual:
            loc, = audit["locations"]
            text = docs[loc["n"]-1]
            assert text[loc["start"]:loc["end"]] == loc["text"]
            assert actual == f"[{loc['n']}]"
        yield dict(name=name, question=q, answer=answer, docs=docs,
                   expected=f"[{target}]" if target else "", appended=actual, audit=audit)


def review_case(row, page, source, quote, acceptable):
    """Check full forms only, and require the entire reviewed quote inside a cited range."""
    start = page.index(quote)
    if page.count(quote) != 1:
        raise ValueError("复核原句定位不唯一")
    refs = re.findall(r"\[(\d{1,9})\]", row["answer"])
    form = re.sub(r" *。? *\[\d{1,9}\] *。?$", "", row["answer"].strip()).rstrip("。")
    covered = False
    if len(refs) == 1 and 1 <= int(refs[0]) <= len(row["sources"]):
        s = row["sources"][int(refs[0])-1]
        covered = ((s["source"], s["page"]) == (source, 0)
                   and 0 <= s["start"] <= start < start+len(quote) <= s["end"] <= len(page))
    accepted = not row["refusal"] and form in acceptable
    return dict(accepted=accepted, cited=covered, paired=accepted and covered,
                legacy=bool(row["ok"] and row["cited"]), answer=row["answer"])


def review_rows(path, folder):
    records = []
    for qid, (split, q, reason, quote, acceptable, note) in REVIEWS.items():
        docs, items = sample(path, split)
        i, = [i for i, it in enumerate(items, 1) if it[:2] == (qid, q)]
        name = items[i-1][2]
        page = clean_text(docs[name])
        result = dict(id=qid, group=split, i=i, reason=reason, source=name,
                      text=quote, start=page.index(quote), end=page.index(quote)+len(quote), note=note)
        for version in ("12", "13"):
            lines = (folder / f"{split}-{version}.jsonl").read_text("utf8").splitlines()
            row = json.loads(lines[i])
            if (row["id"], row["question"]) != (qid, q):
                raise ValueError("复核题目或顺序不符")
            result[version] = review_case(row, page, name, quote, acceptable)
        records.append(result)
    return records


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cmrc", type=Path)
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    rows = list(controls())
    pos = [r for r in rows if r["expected"]]
    neg = [r for r in rows if not r["expected"]]
    summary = dict(eligible=len(pos), correct=sum(r["appended"] == r["expected"] for r in pos),
                   protected=len(neg), false_additions=sum(bool(r["appended"]) for r in neg),
                   wrong_sources=sum(bool(r["appended"]) and r["appended"] != r["expected"] for r in pos))
    print(summary)
    data = dict(summary=summary, controls=rows, reviews=review_rows(args.cmrc, args.folder))
    with (args.folder / "citations.json").open("x", encoding="utf8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
