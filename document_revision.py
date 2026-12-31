"""Resolve one explicit change in one retrieved document, without relying on page order."""
import re
import sqlite3

from answer_review import Reading
from detail_evidence import _LABEL, _RESTRICTION, _CORRECTION, _UNSAFE, _UNIT, _match, _query
from evidence_gate import FEE_FIELDS

_CHANGE = r"调整为|修改为|改为|变更为|更正为|修订为|调至|改至"
_NOTICE = r"补充协议|补充条款|修订通知|更正通知|变更通知|勘误|修订条款|更正"
_HEADER = re.compile(rf"^(?:{_NOTICE})[：:]\s*")
_UPDATE = re.compile(rf"(?:(?:由|从)(?P<old>.{{1,40}}?))?(?:{_CHANGE})(?P<new>.{{1,48}})。")
_TIME = re.compile(r"修订前|修订后|变更前|变更后|调整前|调整后|原来的?|现行的?|目前的?|现在的?")
_CAUTION = re.compile(r"未生效|待批|拟定|拟改|失效|不适用|尚待|仅适用|仅限|适用于|草案|暂缓|附条件|"
                      r"尚未|未签署|待确认|未确认|未批准|拟议|供讨论|未通过|有条件|无效|以[^。\n]{1,48}为准|如有|若|另行|另有|自[^。\n]{1,48}起|撤销|作废|取消|变更|更正|改为|调整|修订")
_SENTENCE = re.compile(r"[^。！？；\n]+[。！？；]?")
_FIELD = "文档修订"


def _question(text):
    text = re.sub(r"^请问[，,]?", "", text.strip())
    # Time markers are accepted only at the start or directly before the field.
    field = "|".join([*FEE_FIELDS, "容量"])
    marker = re.search(rf"^(?:{_TIME.pattern})|(?:{_TIME.pattern})(?=的?(?:{field}))", text)
    when = ""
    if marker:
        when = "old" if marker[0].endswith("前") or marker[0].startswith("原来") else "new"
        text = text[:marker.start()] + text[marker.end():].lstrip("，,的")
    spec = _query(text)
    if spec and (spec.field in FEE_FIELDS or spec.field == "容量"):
        return spec, when


def _dimension(value):
    period = re.match(r"每[年月日次]", value)
    return (period[0] if period else "", re.findall(_UNIT, value)[-1])


def _other_field(line):
    """Ignore an unrelated correction only if it explicitly names its own field."""
    return re.fullmatch(rf"[\w-]{{2,32}}?的?(?:{'|'.join(FEE_FIELDS)}|容量)"
                        rf"(?:{_CHANGE})[^，。]{{1,36}}。", line)


def _passages(spec, pages, source, hits):
    target = re.compile(re.escape(spec.who) + "的?" + spec.field)
    implicit = re.compile(rf"^(?:(?:本|该|此)(?:项目|工程|合同|协议|仓库)?的?|其)?{spec.field}")
    for page, text in pages.items():
        if spec.field not in text:
            continue
        for m in _SENTENCE.finditer(text):
            raw = m[0].strip()
            line = _LABEL.sub("", _HEADER.sub("", raw))
            match = target.match(line)
            if not match and not target.search(line) and not (
                    implicit.match(line) and (_CAUTION.search(raw) or _RESTRICTION.search(raw)
                                              or _CORRECTION.search(raw) or _UPDATE.search(raw))):
                continue
            a = m.start() + len(m[0]) - len(m[0].lstrip())
            b = a + len(raw)
            score = max((h["score"] for h in hits if h["page"] == page and h["source"] == source
                         and h["char_start"] <= a and b <= h["char_end"]), default=0.0)
            hit = dict(source=source, page=page, text=raw, char_start=a, char_end=b, score=score)
            before = text[:a].rstrip(" \t")
            if (not match or len(raw) > 240 or not raw.endswith("。")
                    or (before and not before.endswith(("\n", "。", "！", "？")))):
                yield "unsafe", "", "", hit
                continue
            # Also check adjacent headings and exceptions, even outside the search chunk.
            others = text[:a] + "\n" + text[b:]
            unsafe = False
            for other in _SENTENCE.finditer(others):
                s = other[0].strip()
                if target.search(s) or _other_field(_HEADER.sub("", s)):
                    continue
                if _CORRECTION.search(s) or _RESTRICTION.search(s) or _CAUTION.search(s):
                    unsafe = True
                    break
            change = _UPDATE.fullmatch(line[match.end():])
            if unsafe or (not change and _HEADER.match(raw)) or target.search(line[match.end():]):
                yield "unsafe", "", "", hit
            elif change:
                def parse(value):
                    return _match(spec, line[:match.end()] + value + "。", "")

                old = change["old"] or ""
                new = change["new"]
                if (parse(new) != new or (old and parse(old) != old)
                        or _UNSAFE.search(new) or _RESTRICTION.search(new)):
                    yield "unsafe", "", "", hit
                else:
                    yield "change", new, old, hit
            else:
                value = _match(spec, line, "")
                if not value or _UNSAFE.search(line) or _CORRECTION.search(line):
                    yield "unsafe", "", "", hit
                else:
                    yield "base", value, "", hit


def document_revision(question, hits, engine):
    """Return (reading, exact source spans), or None for the ordinary field path."""
    query = _question(question)
    if not query:
        return None
    spec, when = query
    anchor = re.compile(re.escape(spec.who) + "的?" + spec.field)
    sources = {h["source"] for h in hits if anchor.search(h["text"])}
    if not sources:
        return None

    def stop(reason):
        return Reading(_FIELD, gap=reason), hits

    if not any(s.lower().endswith(".pdf") for s in sources):
        return None
    if len(sources) != 1:
        return stop("多份文件涉及同一对象和字段，请指定适用文件")
    source = next(iter(sources))
    try:
        pages = engine.revision_pages(source)
    except (OSError, sqlite3.Error):
        pages = {}
    if not pages:
        return stop("文档过大或无法完整读取，请核对修订条款")
    for h in hits:
        if h["source"] == source:
            page = pages.get(h["page"], "")
            a, b = h.get("char_start"), h.get("char_end")
            if not (type(a) is int and type(b) is int and 0 <= a < b <= len(page)
                    and page[a:b] == h["text"]):
                return stop("片段和原页无法对应，请核对原件")

    facts = []
    for row in _passages(spec, pages, source, hits):
        if len(row[-1]["text"]) > 240:
            return stop("条款过长，无法可靠定位修订范围")
        facts.append(row)
        if len(facts) > 5:
            return stop("同一字段存在多处记录，请缩小提问范围")
    if not facts:
        return None
    bases = [f for f in facts if f[0] == "base"]
    changes = [f for f in facts if f[0] == "change"]
    ordered = sorted(facts, key=lambda f: f[0] != "base")
    spans = [f[-1] for f in ordered]
    locs = tuple(dict(n=i, start=h["char_start"], end=h["char_end"], text=h["text"])
                 for i, h in enumerate(spans, 1))

    def gap(reason):
        return Reading(_FIELD, gap=reason, locations=locs), spans

    if len(bases) != 1 or len(changes) > 1 or len(bases) + len(changes) != len(facts):
        return gap("缺少唯一原条款，或存在冲突、未确认的修订或适用条件")
    base = bases[0][1]
    if not changes:
        if when:
            return gap("缺少明确的修订依据，无法区分变更前后")
        page = pages[spans[0]["page"]]
        if not (_RESTRICTION.search(page) or _CORRECTION.search(page)):
            return None
        # A separate statement naming a different field was checked above.
        answer = _LABEL.sub("", spans[0]["text"][:-1]) + "[1]。"
    else:
        _, new, was, _ = changes[0]
        if ((was and was != base) or _dimension(new) != _dimension(base)
                or "另计" in spans[0]["text"]):
            return gap("修订前数值、单位、计费周期或附加条件无法与原条款对应")
        stage, value = ("修订前", base) if when == "old" else ("修订后", new)
        verb = "为" if re.match(r"每|[-0-9]", value) else ""
        answer = f"根据原条款[1]和变更条款[2]，{spec.who}{stage}的{spec.field}{verb}{value}。"
    return Reading(_FIELD, answer=answer, locations=locs), spans
