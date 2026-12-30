"""Extractive second answers. Only search the passages from this request."""
from dataclasses import dataclass
import re
import unicodedata


@dataclass(frozen=True)
class Reading:
    field: str
    answer: str = ""
    gap: str = ""
    locations: tuple = ()


# Keep offsets in Python code points on the unmodified, indexed page.
def sentences(hits):
    for n, hit in enumerate(hits, 1):
        text = hit["text"]
        start = hit.get("char_start", 0)
        for m in re.finditer(r"[^。！？；\n]+[。！？；]?", text):
            line = m[0].strip()
            if not line or len(line) > 240:
                continue
            pos = start + m.start() + len(m[0]) - len(m[0].lstrip())
            yield dict(n=n, start=pos, end=pos+len(line), text=line)


def compact(text):
    return " ".join(unicodedata.normalize("NFKC", text).split()).strip("。.!?！？；; ")


def locate(checks, hits):
    """Show verifiable alternatives, never infer a source from similarity."""
    lines = list(sentences(hits))
    for check in checks:
        statement = compact(re.sub(r"\[\d{1,9}\]", "", check["claim"]))
        if len(statement) < 4 or check["status"] == "insufficient":
            continue
        matches = [s for s in lines if compact(s["text"]) == statement]
        if matches:
            check["locations"] = matches[:4]
            if check["status"] in ("missing", "invalid", "mismatch") or not any(
                    s["n"] in check["refs"] for s in matches):
                if check["status"] not in ("missing", "invalid"):
                    check.update(status="mismatch", reason="相同原句只在其他片段找到，请核对引用")
                # A candidate quotation is separate from the model's answer and its score.
                if len(matches) == 1:
                    check["alternative"] = True
        elif check["status"] in ("missing", "invalid", "mismatch"):
            # Longer verbatim fragments can locate a potential qualifier or negation.
            # They never qualify as replacement answers.
            near = [s for s in lines if len(statement) >= 6 and statement in compact(s["text"])]
            if near:
                check["locations"] = near[:4]
                check["partial"] = True
    return checks


def region_reading(question, hits, answer):
    from scope_evidence import resolve_scope
    for loc in sentences(hits):
        result = resolve_scope(question, [{"text": loc["text"]}])
        if result and result.answer and result.answer.replace("[1]", f"[{loc['n']}]") == answer:
            return Reading("地区称谓", answer=answer, locations=(loc,))


def scoped_conflict(question, hits):
    from scope_evidence import resolve_scope
    found = {}
    for loc in sentences(hits):
        result = resolve_scope(question, [{"text": loc["text"]}])
        if result and result.answer:
            found.setdefault(result.answer, loc)
    if len(found) > 1:
        return Reading("适用范围", gap="同一条件对应多个取值，请对照原句",
                       locations=tuple(list(found.values())[:5]))
    return None


_SUBJECT = r"(?P<subject>[一-鿿A-Za-z0-9-]{2,24}?)"
_ALIAS = re.compile(_SUBJECT + r"(?:的)?(?:有哪些俗名|有什么俗名|俗名(?:有|是|叫)(?:哪些|什么))")
_MATERIAL = re.compile(_SUBJECT + r"是(?:制造|制作|生产)(?:什么|哪种产品)的(?:一种|一个)?重要(?:原)?材料")
_NAMES = re.compile(r"(?:，(?:又称|又名)[一-鿿]{2,12}(?:、[一-鿿]{2,12})*，|，)?俗名(?:包括|为|是|有)?[：:]?"
                    r"(?P<value>[一-鿿]{2,12}(?:、[一-鿿]{2,12})*)(?:，为[^，。]{1,42})?")
_PRODUCT = re.compile(r"(?:也)?是(?:制造|制作|生产)(?P<value>[一-鿿A-Za-z0-9-]{2,24})的"
                      r"(?:一个|一种)?重要(?:原)?材料(?:，例如.{1,60})?")
_CAUTION = re.compile(r"不|未知|不详|无记载|未确定|未必|否认|禁止|有误|错误|误称|传言|据说|并非|可能|曾经|仅限|除外|但|尚未|取消|争议|所谓|疑似|没有|并无|其实|辟谣|不能")


def field_query(question):
    q = re.sub(r"^请问[，,]?", "", question.strip()).rstrip("？?。")
    alias = _ALIAS.fullmatch(q)
    match = alias or _MATERIAL.fullmatch(q)
    if not match:
        return None
    subject = match["subject"]
    if re.search(r"和|以及|还是|是否|分别|哪些|什么|它们|这种|该产品", subject):
        return None
    return subject, bool(alias)


def read_field(question, hits):
    """Bind subject and requested relation in a single complete declarative sentence."""
    spec = field_query(question)
    if not spec:
        return None
    subject, alias = spec
    field = "俗名" if alias else "重要材料"
    pattern = _NAMES if alias else _PRODUCT
    matches, uncertain = {}, []
    for loc in sentences(hits):
        t = loc["text"]
        if subject not in t or not re.search("俗名" if alias else "重要(?:原)?材料", t):
            continue
        # A preceding clause may end in a colon. Only restart at an explicit
        # repetition of the same subject, never after a denial or an attribution.
        if not alias and t.startswith(subject) and t.count("：") == 1:
            prefix, _, tail = t.partition("：")
            if (tail.startswith(subject) and "重要" not in prefix and not _CAUTION.search(prefix)
                    and re.fullmatch(re.escape(subject) + r"(?:主要)?(?:被)?(?:用于|转化为|用来)[一-鿿]{1,16}", prefix)):
                loc = dict(loc, text=tail, start=loc["start"] + len(prefix) + 1)
                t = tail
        if not t.startswith(subject):
            if _CAUTION.search(t):
                uncertain.append(loc)
            continue
        found = pattern.fullmatch(t[len(subject):-1]) if t.endswith("。") else None
        if not found or _CAUTION.search(t[len(subject):]):
            uncertain.append(loc)
            continue
        matches.setdefault(found["value"], loc)
    locations = tuple(list(matches.values()) + uncertain)
    if uncertain or len(matches) > 1:
        return Reading(field, gap="同一对象的相关原句存在不同表述或限定，无法唯一确认" + field,
                       locations=locations[:5])
    if not matches:
        return Reading(field, gap="未找到同时明确对象和" + field + "关系的完整原句")
    loc = locations[0]
    return Reading(field, answer=f"{loc['text']}[{loc['n']}]", locations=(loc,))
