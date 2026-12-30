"""Bounded, local multi-question retrieval on one immutable index snapshot."""
import re

import numpy as np

from bm25 import rrf_fuse
from evidence_gate import normalize, terms
from neural_rank import DEPTH, rescore

_ASK = re.compile(r"什么|哪|几|是否|如何|怎样|怎么|多少|多久|多长|多大|谁|为何|能否|何时|吗$")
_BREAK = re.compile(r"[，,；;？?\n。]+")
_PAIR = re.compile(r"(.+?)(?:和|与|以及|及)(.+?)分别(.+)")


def split_question(query):
    """Only decompose explicit independent questions or a pair sharing one predicate."""
    if len(query) > 512:
        return []
    clauses = [c.strip() for c in _BREAK.split(query) if c.strip()]
    if len(clauses) == 1:
        pair = _PAIR.fullmatch(clauses[0])
        if not pair or not _ASK.search(pair[3]) or re.search("和|与|及", pair[2]):
            return []
        left, right, predicate = pair.groups()
        shared = re.fullmatch(r"(.+的)[A-Za-z0-9_-]+", left)
        if shared and re.fullmatch(r"[A-Za-z0-9_-]+", right):
            right = shared[1] + right
        clauses = [left + predicate, right + predicate]
    if not 2 <= len(clauses) <= 3 or len(set(clauses)) != len(clauses):
        return []
    if not all(len(c) >= 4 and _ASK.search(c) for c in clauses):
        return []
    return clauses


def retrieve_parts(parts, vectors, matrix, rows, bm25, k, threshold, bm_min, folder=None, trace=None):
    """Re-rank each part's hybrid candidates. The original question provides context."""
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
    cosine = vectors @ matrix.T
    pools = []
    depth = max(20, k * 4)
    tokens = {}
    for p, text in enumerate(parts, 1):
        vs = cosine[p]
        bs = np.asarray(bm25.scores(text)) if bm25 else np.zeros_like(vs)
        peak = float(bs.max())
        semantic = np.argsort(-vs, kind="stable")[:depth].tolist()
        fused = rrf_fuse([semantic,
                          np.argsort(-bs, kind="stable")[:depth].tolist() if peak else []])
        keys = terms(normalize(text))
        subject = re.split(r"怎样|如何|是否|为什么|能否|哪|什么|多少|的|又|由|负责|可以|分哪", normalize(text))[0]
        pool = []
        for i, rrf in fused.items():
            strong = bool(bs[i] >= bm_min and bs[i] >= .6 * peak)
            if vs[i] < threshold and not strong:
                continue
            if i not in tokens:
                tokens[i] = terms(normalize(rows[i]["text"]))
            overlap = len(keys & tokens[i]) / max(1, len(keys))
            exact = len(subject) >= 3 and subject in normalize(rows[i]["text"])
            rank = (.46 * vs[i] + .12 * bs[i] / max(peak, 1e-9) +
                    .10 * overlap + .08 * cosine[0, i] + .04 * rrf * 30 +
                    .08 * (i == semantic[0]) + .12 * exact)
            pool.append((float(rank), i, dict(score=round(float(vs[i]), 4),
                         bm25=round(float(bs[i]), 3), kw=strong, rrf=round(rrf, 5))))
        pool.sort(key=lambda item: -item[0])
        if len(pool) == 1 and pool[0][2]["score"] < threshold + .05 and not pool[0][2]["kw"]:
            pool.clear()
        pools.append(pool)

    if folder and k <= DEPTH:
        # Score all competitive clauses together so an inference failure is atomic.
        pairs = [(question, rows[i]["text"]) for question, pool in zip(parts, pools)
                 if len(pool) > 1 for _, i, _ in pool[:DEPTH]]
        scores = rescore(folder, pairs, trace if trace is not None else {})
        if scores is not None:
            logits = iter(scores)
            for p, pool in enumerate(pools):
                if len(pool) > 1:
                    scored = [(next(logits), i, info) for _, i, info in pool[:DEPTH]]
                    pools[p] = sorted([(score, i, dict(info, logit=round(score, 5)))
                                       for score, i, info in scored], key=lambda v: -v[0])
    selected = {}

    def take(p, candidate):
        rank, i, scores = candidate
        if i not in selected and len(selected) < k:
            selected[i] = dict(rows[i], **scores, subquestions=parts, part_ids=[],
                               rerank=round(rank, 5))
        if i in selected:
            selected[i]["part_ids"].append(p)

    # Give each clause its best chunk first. Spend remaining slots on close alternatives.
    extras = []
    for p, pool in enumerate(pools, 1):
        if pool:
            take(p, pool[0])
            for candidate in pool[1:]:
                extras.append((candidate[0] - pool[0][0], p, candidate))
    for _, p, candidate in sorted(extras, key=lambda item: -item[0]):
        if len(selected) >= k:
            break
        if candidate[1] not in selected:
            take(p, candidate)
    return list(selected.values()), float(cosine[0].max())
