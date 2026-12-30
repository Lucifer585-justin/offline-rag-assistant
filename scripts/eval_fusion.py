"""Replay hybrid candidate selection only. No model calls or generation."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bm25 import hybrid_ranks, rrf_fuse

MODES = ("legacy", "skip_empty", "positive", "refill")


def select(v, b, mode):
    if mode in ("positive", "refill"):
        ranks = hybrid_ranks(v, b, 20)
    else:
        ranks = [np.argsort(-v)[:20].tolist(),
                 np.argsort(-b)[:20].tolist() if mode == "legacy" or b.max() else []]
    votes = rrf_fuse(ranks)
    ordered = sorted(votes, key=votes.get, reverse=True)
    pool = ordered if mode == "refill" else ordered[:3]
    floor = max(8., .6 * b.max())
    accepted = [i for i in pool if v[i] >= .55 or b[i] >= floor]
    return ordered[:3], accepted[:3]


def controls():
    for group, count in (("zero", 0), ("sparse", 1), ("weak", 4), ("noise", 4)):
        v = np.linspace(.4, .1, 33)
        b = np.zeros_like(v)
        b[1:count+1] = np.arange(count, 0, -1)
        if group != "noise":
            v[0] = .8
        yield dict(group=group, vs=v, bs=b, gold=[0] if group != "noise" else [],
                   negative=group == "noise")


def compare(rows, repeats=64):
    rng = np.random.default_rng(17)
    result = {}
    for row in rows:
        group = result.setdefault(row["group"], {})
        v, b = (np.asarray(row[key], dtype=np.float32) for key in ("vs", "bs"))
        gold = set(row["gold"])
        for i in range(repeats):
            order = rng.permutation(len(v)) if i else np.arange(len(v))
            vs, bs = v[order], b[order]
            for mode in MODES:
                stats = group.setdefault(mode, dict(pos=0, raw=0, admitted=0, neg=0, empty=0, us=[]))
                start = perf_counter_ns()
                raw, admitted = select(vs, bs, mode)
                stats["us"].append((perf_counter_ns() - start) / 1000)
                if row["negative"]:
                    stats["neg"] += 1
                    stats["empty"] += int(not admitted)
                else:
                    stats["pos"] += 1
                    stats["raw"] += bool(gold.intersection(order[raw]))
                    stats["admitted"] += bool(gold.intersection(order[admitted]))
    for group in result.values():
        for stats in group.values():
            stats["median_us"] = round(float(np.median(stats.pop("us"))), 2)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores", type=Path, help="optional JSON records with vs, bs, gold, negative, group")
    args = parser.parse_args()
    records = list(controls())
    if args.scores:
        records.extend(json.loads(args.scores.read_text("utf8")))
    print(json.dumps(compare(records), indent=2))
