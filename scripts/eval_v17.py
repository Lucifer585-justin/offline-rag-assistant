"""Compare paired V1.6 and V1.7 JSONL runs without pooling the holdout."""
import argparse
import json
from pathlib import Path
from statistics import median

SPLITS = {"fresh16": (40, 10), "fresh17": (40, 10), "names": (12, 12), "holdout17": (40, 10)}


def load(folder, split, version):
    path = folder / f"{split}-{version}.jsonl"
    with path.open(encoding="utf8") as f:
        manifest = json.loads(next(f))
        rows = [json.loads(line) for line in f]
    counts = (sum(not r["negative"] for r in rows), sum(r["negative"] for r in rows))
    if (manifest["split"] != split or counts != SPLITS[split]
            or len({r["id"] for r in rows}) != len(rows)):
        raise ValueError(f"Incomplete or mismatched run {path}")
    return manifest, rows


def summarize(rows):
    pos = [r for r in rows if not r["negative"]]
    neg = [r for r in rows if r["negative"]]
    errors = [r["id"] for r in rows if not r["refusal"] and not r["ok"]]
    refused = sum(r["refusal"] for r in rows)
    return dict(total=len(rows), positive=len(pos), negative=len(neg),
                anchored=sum(r["anchored"] for r in pos), strict_errors=len(errors),
                false_accept=sum(not r["refusal"] for r in neg),
                false_refusal=sum(r["refusal"] for r in pos),
                refusals=refused, refusal_pct=round(100 * refused / len(rows), 2),
                p50_ms=median(r["ms"] for r in rows),
                key_pass=sum(r["ok"] for r in pos), cited=sum(r["cited"] for r in pos),
                joint=sum(r["ok"] and r["cited"] for r in pos), review_ids=errors)


def compare(folder):
    results, regression = {}, {16: [], 17: []}
    for split in SPLITS:
        left, a = load(folder, split, 16)
        right, b = load(folder, split, 17)
        fields = ("id", "question", "expected", "negative")
        if left != right or any(x[k] != y[k] for x, y in zip(a, b) for k in fields):
            raise ValueError(f"Different corpora, settings or questions for {split}")
        results[split] = {16: summarize(a), 17: summarize(b)}
        if split != "holdout17":
            regression[16].extend(a)
            regression[17].extend(b)
    results["regression124"] = {v: summarize(rows) for v, rows in regression.items()}
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    print(json.dumps(compare(parser.parse_args().folder), indent=2))
