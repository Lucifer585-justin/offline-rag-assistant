"""Offline bilingual retrieval for Chinese questions and English evidence."""
from collections import defaultdict
import re
import numpy as np

from evidence_gate import normalize
from neural_rank import DEPTH, rescore

# Chinese intent, English terms for the embedding query, matching passage expressions.
# These entries describe fields, not document names or expected values.
LEXICON = [
    ("回购", "repurchase shares", r"repurchas\w*|buybacks?"),
    ("浮存金", "insurance float", r"insurance float"),
    ("经营利润|营业利润|operating earnings", "operating earnings", r"operating (?:income|earnings|profit)"),
    ("股东", "attributable to shareholders", r"attributable to .*?shareholders"),
    ("净利润|净收益|净亏损", "net earnings", r"net (?:earnings|income|loss)"),
    ("每股", "earnings per share", r"(?:earnings|income|loss).{0,55}per .{0,40}share"),
    ("营收|营业收入", "revenue", r"\brevenues?\b"),
    ("毛利", "gross profit", r"gross (?:profit|margin)"),
    ("现金流", "cash flow", r"cash flows?"),
    ("总资产", "total assets", r"total assets"),
    ("股息|分红", "dividends", r"dividends?"),
    ("适用.{0,8}法|管辖法|法律管辖", "governing law laws of the state", r"governed by|governing law|laws of (?:the )?state"),
    ("仲裁", "arbitration hearing", r"arbitrat\w*|hearing"),
    ("收到.{0,6}(?:通知|争议|款项)|收悉", "receipt receive", r"receipt|received?"),
    ("开始.{0,6}听证|启动", "commence start", r"commence\w*|start\w*|begin\w*"),
    ("听证", "hearing commence", r"hearing"),
    ("逾期|到期", "payment due date", r"due date|overdue|late payment"),
    ("计息|利息|利率", "interest rate per annum", r"interest|per annum"),
    ("独家|排他", "exclusive rights", r"exclusive"),
    ("撤销|撤回", "revocable", r"revoc\w*|revok\w*"),
    ("广告", "advertising material", r"advertis\w*"),
    ("签于|签订|签署", "agreement dated effective date", r"dated|effective date|signed"),
    ("终止|解除", "termination notice", r"terminat\w*"),
    ("保密", "confidential information", r"confidential\w*"),
    ("违约", "breach remedy", r"breach|default"),
    ("赔偿", "indemnification damages", r"indemn\w*|damages"),
    ("参数总数|参数量|多少.{0,2}参数", "total parameters", r"total param\w*|parameters?\s*="),
    ("训练", "training", r"train(?:ing|ed)"),
    ("训练.{0,16}gpu|gpu.{0,10}训练", "training hardware GPUs", r"\bgpus?\b"),
    ("tpu", "training cloud TPUs", r"\btpus?\b"),
    ("语料|多少词|维基百科", "corpus words", r"corpus|words"),
    ("维基百科", "Wikipedia", r"wikipedia"),
    ("比例|百分比", "percentage", r"\d\s*%|percent"),
    ("随机|掩码", "random masking", r"random\w*|mask\w*"),
    ("预测", "predict", r"predict\w*"),
    ("学习率", "learning rate", r"learning rate|warmup"),
    ("并行|几个头", "parallel attention heads", r"parallel|heads"),
    ("批次|批量", "batch size", r"batch"),
    ("准确率", "accuracy", r"accuracy"),
    ("数据集", "dataset", r"data ?set"),
]
RULES = [(re.compile(q), en, re.compile(pat)) for q, en, pat in LEXICON]
_WORD = re.compile(r"[a-z][a-z0-9_]{2,}")
_GENERIC = set("the and for with this from into are all base large model paper training data class gpu tpu cloud state total attention operating earnings".split())


def fold(text):
    return re.sub(r"(?<=[a-z])-\s+(?=[a-z])", "", normalize(text))


class EnglishIndex:
    def __init__(self, rows):
        self.texts = {}
        self.docs = defaultdict(set)
        for i, h in enumerate(rows):
            raw = h["text"]
            if len(re.findall("[A-Za-z]", raw)) < max(30, len(re.findall(r"\w", raw)) * .45):
                continue
            t = self.texts[i] = fold(raw)
            name = h["source"].lower()
            for token in set(_WORD.findall(t)):
                self.docs[token].add(name)

    def plan(self, question):
        if not self.texts or not re.search("[一-鿿]", question):
            return None
        q = normalize(question)
        concepts = [(en, pat) for trigger, en, pat in RULES if trigger.search(q)]
        if not concepts:
            return None
        tokens = list(dict.fromkeys(_WORD.findall(q)))
        years = re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", q)
        expanded = " ".join(tokens + years + [en for en, _ in concepts])
        return expanded, concepts, tokens, years

    def pool(self, plan, rows, cosine, bm25, threshold, bm_min):
        expanded, concepts, tokens, years = plan
        bs = np.asarray(bm25.scores(expanded)) if bm25 else np.zeros(len(rows))
        peak = max(float(bs.max()), 1e-6)
        scopes = [self.docs[t] for t in tokens if t not in _GENERIC and t in self.docs]
        scope = set.intersection(*scopes) if scopes else set()
        ranked = []
        for i, t in self.texts.items():
            src = rows[i]["source"].lower()
            if scope and src not in scope:
                continue
            matched = sum(bool(p.search(t)) for _, p in concepts)
            if not matched:
                continue
            sim = float(cosine[i])
            keyword = bs[i] >= bm_min and bs[i] >= .6 * peak
            specific = bool(scope and len(scope) <= 2 and matched == len(concepts))
            if sim < threshold and not keyword and not (specific and sim >= .32):
                continue
            names = sum(v in t for v in tokens) / max(1, len(tokens))
            evidence = bool(re.search(r"\d+\s+(?:[a-z0-9-]+ ){1,2}(?:gpu|tpu)s?\b", t)
                            and ({"gpu", "tpu"} & set(tokens)))
            evidence |= "..." in t and re.search(r"\d", t) is not None and bool(years)
            rank = (.42 * sim + .30 * matched / len(concepts) + .14 * float(bs[i]) / peak +
                    .08 * names + .10 * any(y in t for y in years) + .08 * any(y in src for y in years)
                    + .14 * evidence)
            ranked.append((rank, i, dict(score=round(sim, 4), bm25=round(float(bs[i]), 3),
                          kw=bool(keyword), bilingual=True,
                          doc_terms=[w for w in tokens if src in self.docs.get(w, ())])))
        return sorted(ranked, key=lambda x: -x[0])[:DEPTH]


def bilingual_search(index, query, parts, embed, matrix, rows, bm25, k, threshold, bm_min, folder, trace):
    questions = parts or [query]
    plans = [index.plan(q) for q in questions]
    if not all(plans) or k > DEPTH:
        return None
    if parts:
        for i in range(1, len(plans)):
            expanded, concepts, tokens, years = plans[i]
            if not tokens and not years:
                context = plans[i-1][2]
                plans[i] = (" ".join(context + [expanded]), concepts, context, years)
    vectors = embed(questions + [p[0] for p in plans])
    if vectors.shape != (2 * len(questions), matrix.shape[1]) or not np.isfinite(vectors).all():
        return None
    vectors = vectors / np.maximum(np.linalg.norm(vectors, axis=1, keepdims=True), 1e-9)
    similarities = vectors @ matrix.T
    for scores in similarities[:len(questions)]:
        if int(np.argmax(scores)) not in index.texts and scores.max() >= threshold:
            return None
    cosine = np.maximum(*np.split(similarities, 2))
    pools = [index.pool(plan, rows, vs, bm25, threshold, bm_min) for plan, vs in zip(plans, cosine)]
    if not all(pools):
        return None
    if folder:
        pairs = [(q, rows[i]["text"]) for q, pool in zip(questions, pools)
                 if len(pool) > 1 for _, i, _ in pool]
        logits = rescore(folder, pairs, trace)
        if logits is not None:
            stream = iter(logits)
            for pool in pools:
                if len(pool) > 1:
                    for _, _, info in pool:
                        info["logit"] = round(next(stream), 5)
                    pool.sort(key=lambda row: -row[2]["logit"])
    chosen = {}
    for depth in range(max(map(len, pools))):
        for n, pool in enumerate(pools, 1):
            if depth >= len(pool):
                continue
            _, i, info = pool[depth]
            if i not in chosen and len(chosen) < k:
                chosen[i] = dict(rows[i], **info)
            if parts and i in chosen and (depth == 0 or "part_ids" not in chosen[i]):
                chosen[i]["subquestions"] = parts
                chosen[i].setdefault("part_ids", []).append(n)
    return list(chosen.values()), float(cosine.max())


def complete_sentences(engine, hits):
    """Restore a cut English clause within the same page and update offsets."""
    result = []
    for h in hits:
        t, pos = h["text"], h.get("char_start")
        if h.get("bilingual") and pos is not None and "prompt_text" not in h and "..." not in t:
            page = engine.page_text(h["source"], h["page"]) or ""
            if pos >= 0 and page.startswith(t, pos):
                left, right = pos, pos + len(t)
                if re.match(r"[a-z]", t) or re.search(r"\b(?:grants?|revocable|irrevocable|exclusive right)\b", t, re.I):
                    before = page[max(0, pos-250):pos]
                    boundaries = list(re.finditer(r"[.!?]\s+", before))
                    if boundaries or pos <= 250:
                        left -= len(before) - (boundaries[-1].end() if boundaries else 0)
                if not re.search(r"[.!?]\s*$", t):
                    boundary = re.search(r"[.!?](?=\s|$)", page[right:right+250])
                    if boundary:
                        right += boundary.end()
                h = dict(h, char_start=left, char_end=right, text=page[left:right])
        result.append(h)
    return result
