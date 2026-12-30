"""Local, conservative citation diagnostics. A textual match is not an entailment verdict."""
import re
import unicodedata
from table_context import dollars

REF = re.compile(r"\[(\d{1,9})\]")
_BOUNDARY = re.compile(r"(?<=[。！？；!?;])(?:[ \t]*\[\d+\])*|(?<=\.)\s+(?=[A-Z])|\n+")
_AMOUNT = re.compile(r"(?<![a-z\d.])-?\d+(?:\.\d+)?(?:百万美元|亿美元|万元|美元|元|天|%|吨|公斤|千克|年|个月|小时)?", re.I)
_PAIRS = (
    (r"非独家|非排他|non[- ]exclusive", r"(?<!非)独家|(?<!non-)(?<!non )\bexclusive\b", "独家性"),
    (r"不可撤销|irrevocable", r"(?<!不)可撤销|\brevocable", "撤销条件"),
    (r"不得|禁止|不允许|must not|may not", r"(?<!不)允许|可以|有权", "否定条件"),
    (r"以外|之外|境外|outside", r"境内|以内|territories within", "地域范围"),
    (r"全年|full year", r"第[一二三四]季度|quarter", "期间"),
)


def _norm(t):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", t).casefold()).strip()


def _units(t):
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", t)
    text = re.sub(r"(?<=\d)\s*(?:个)?(?:日历|自然)?[日天](?!历)", "天", text)
    text = re.sub(r"(?<=\d)\s+(?:calendar )?days?\b", "天", text)
    text = re.sub(r"(?<=\d)\s+(?=[%百亿万美元吨年])", "", text)
    text = re.sub(r"(?<!\d)((?:19|20)\d{2})年", r"\1 ", text)
    return {m[0] for m in _AMOUNT.finditer(text)}


def _risk(statement, excerpt):
    # Check one cited span at a time. Never combine fields from unrelated hits.
    if _units(statement) - _units(excerpt):
        return "数值、期间或单位在片段中未原样找到"
    for a,b,label in _PAIRS:
        left, right = bool(re.search(a,statement)), bool(re.search(b,statement))
        if left != right:
            same, other = (a,b) if left else (b,a)
            if re.search(other,excerpt) and not re.search(same,excerpt):
                return label + "可能相反"
    role = r"(甲方|乙方|丙方|丁方|[a-z][a-z0-9_-]+)\s*授权(?:给)?\s*(甲方|乙方|丙方|丁方|[a-z][a-z0-9_-]+)"
    pair = re.search(role, statement)
    if pair:
        grants = re.findall(role, excerpt)
        if pair.groups() not in grants and pair.groups()[::-1] in grants:
            return "授权方与使用方可能颠倒"
    limit = r"仅限|除非|但不得|only for|except(?:ion)?\b|unless\b"
    if re.search(limit,excerpt) and not re.search(limit,statement):
        return "原文带有限定或例外，请核对"
    party = re.search(r"([\u4e00-\u9fff]{2,12}(?:公司|集团)|[甲乙丙丁]方)(?:有权|不得|授权|可以|应当)",statement)
    if party and party[1] not in excerpt:
        return "主体未在片段中找到"
    return ""


def _claims(text):
    text = re.sub(r"(?m)^\s*(?:[-*•]|\d+[.、])\s+", "", text.replace("**",""))
    text = re.sub(r"\[(\d+(?:\s*[,，、]\s*\d+)+)\]",
                  lambda m: re.sub(r"\s*[,，、]\s*", "][", m[0]), text)
    start = 0
    for m in _BOUNDARY.finditer(text):
        line = text[start:m.end()].strip()
        start = m.end()
        if line:
            yield line
    if text[start:].strip():
        yield text[start:].strip()


def review(answer, hits, derived=False):
    if not hits or answer.strip().startswith(("[后端错误]", "知识库中未找到相关内容")):
        return []
    checks = []
    for claim in _claims(answer):
        refs = list(dict.fromkeys(int(x) for x in REF.findall(claim)))
        st = _norm(REF.sub("",claim)).strip(" ，。；：:;.!?")
        if not st:
            continue
        if re.fullmatch(r"(?:第.{1,8}项)?(?:资料不足|证据不足|未找到相关内容)",st):
            status, reason = "insufficient", "该项明确缺少资料"
        elif not refs:
            status, reason = "missing", "本句没有来源编号"
        elif any(n < 1 or n > len(hits) for n in refs):
            status, reason = "invalid", "编号超出本轮来源范围"
        elif derived:
            status, reason = "extracted", "按原文规则取值，需核对条件"
        else:
            spans = [_norm(hits[n-1]["text"]) for n in refs]
            risks = [_risk(st, s + " " + dollars(s)) for s in spans]
            if len(st) >= 4 and len(spans) == 1 and not risks[0] and st in spans[0]:
                status, reason = "literal", "片段中找到相同文字"
            elif all(risks):
                status, reason = "mismatch", risks[0]
            elif any(word not in " ".join(spans)
                     for word in re.findall(r"(?<![a-z])[a-z][a-z0-9_-]{2,}", st)):
                status, reason = "review", "部分英文名称未原样出现，请核对主体"
            else:
                status, reason = "review", "改写或多处引用，需核对原文"
        checks.append(dict(claim=claim, refs=refs, status=status, reason=reason))
    return checks
