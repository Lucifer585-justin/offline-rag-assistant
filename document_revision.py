"""Verify adjacent PDF clauses and dated changes with separate original spans."""
from dataclasses import dataclass
import re
import sqlite3

from answer_review import Reading
from revision_evidence import _DATE, _interval
from detail_evidence import _LABEL, _RESTRICTION, _CORRECTION, _UNSAFE, _UNIT, _match, _query
from evidence_gate import FEE_FIELDS

_CHANGE = r"调整为|修改为|改为|变更为|更正为|修订为|调至|改至"
_NOTICE = r"补充协议|补充条款|修订通知|更正通知|变更通知|勘误|修订条款|更正"
_HEADER = re.compile(rf"^(?:{_NOTICE})[：:]\s*")
_DAY = r"(?:19|20)\d\d年\d{1,2}月\d{1,2}日"
_EFFECTIVE = re.compile(rf"(?:本次|该|本)(?:变更|调整|修订|补充协议)自({_DAY})起生效。")
_UPDATE = re.compile(rf"(?:(?:自|从)(?P<date>{_DAY})起[，,]?)?"
                     rf"(?:(?:由|从)(?P<old>.{{1,40}}?))?(?:{_CHANGE})(?P<new>.{{1,48}})。")
_TIME = re.compile(r"修订前|修订后|变更前|变更后|调整前|调整后|原来的?|现行的?|目前的?|现在的?")
_CAUTION = re.compile(r"未生效|待批|拟定|拟改|失效|不适用|尚待|仅适用|仅限|适用于|草案|暂缓|附条件|"
                      r"仅供|仅对|仅在|仅用于|除外|不含|以外|废止|尚未|未签署|待确认|未确认|未批准|拟议|"
                      r"供讨论|未通过|有条件|无效|以[^。\n]{1,48}为准|如有|若|另行|另有|自[^。\n]{1,48}起|"
                      r"撤销|作废|取消|变更|更正|改为|调整|修订|生效|但须|须经|不含税|例外|前提|不再|待定")
_SENTENCE = re.compile(r"[^。！？；\n]+[。！？；]?")
_FIELD = "文档修订"


def _question(text):
    text = re.sub(r"^请问[，,]?", "", text.strip())
    date = re.match(rf"^({_DATE})[，,]?的?", text)
    asked = date[1] if date else ""
    if date:
        text = text[date.end():]
    # Time markers are accepted only at the start or directly before the field.
    field = "|".join([*FEE_FIELDS, "容量"])
    marker = re.search(rf"^(?:{_TIME.pattern})|(?:{_TIME.pattern})(?=的?(?:{field}))", text)
    when = ""
    if marker:
        when = "old" if marker[0].endswith("前") or marker[0].startswith("原来") else "new"
        if marker[0].startswith(("现行", "目前", "现在")):
            when = "current"
        text = text[:marker.start()] + text[marker.end():].lstrip("，,的")
    spec = _query(text)
    if spec and (spec.field in FEE_FIELDS or spec.field == "容量"):
        return spec, when, asked


def _dimension(value):
    period = re.match(r"每[年月日次]", value)
    return (period[0] if period else "", re.findall(_UNIT, value)[-1])


def _other_field(line, field):
    """Ignore an unrelated correction only if it explicitly names its own field."""
    named = re.fullmatch(rf"[\w-]{{2,32}}?的?(?P<field>{'|'.join(FEE_FIELDS)}|容量)"
                         rf"(?:{_CHANGE}|仅限|仅适用于|不适用于)[^，。]{{1,36}}。", line)
    return named and named["field"] != field and field not in line


@dataclass(frozen=True)
class _Fact:
    spans: tuple
    kind: str = "unsafe"
    value: str = ""
    old: str = ""
    effective: str = ""


def _span(source, page, text, start, hits):
    end = start + len(text)
    score = max((h["score"] for h in hits if h["page"] == page and h["source"] == source
                 and h["char_start"] <= start and end <= h["char_end"]), default=0.0)
    return dict(source=source, page=page, text=text, char_start=start, char_end=end, score=score)


def _warning(line, target, field):
    if target.search(line) or _other_field(_HEADER.sub("", line), field):
        return False
    return bool(_CORRECTION.search(line) or _RESTRICTION.search(line) or _CAUTION.search(line))


def _boundary(raw, page, pages, source, hits, target, field):
    """Return exact additional spans, joined sentence, and optional effective date.

    Inspect only the physically adjacent page. Never join two numeric fragments.
    A following condition is evidence for refusal, not a new unrestricted amount.
    """
    text = pages.get(page+1, "")
    following = (m for m in _SENTENCE.finditer(text) if m[0].strip())
    spans = []
    effective = ""
    if not raw.endswith("。"):
        if not raw.endswith(("为", "至", "每月", "每年", "每日", "每次", "不超过", "不少于", "至少", "至多")):
            return (), "", ""
        part = next(following, None)
        if not part or part.start() != 0 or not part[0].endswith("。") or len(part[0]) > 120:
            return (), "", ""
        spans.append(_span(source, page+1, part[0], 0, hits))
        raw += part[0]
    # Handle an explicit effective date, or an immediate exception after the amount.
    for part in following:
        line = part[0].strip()
        date_notice = _EFFECTIVE.fullmatch(line)
        if not date_notice and not _warning(line, target, field):
            break
        if len(line) > 240:
            return tuple(spans), "", ""
        start = part.start() + len(part[0]) - len(part[0].lstrip())
        spans.append(_span(source, page+1, line, start, hits))
        if not date_notice or effective:
            return tuple(spans), "", ""
        effective = date_notice[1]
    return tuple(spans), raw, effective


def _parse_fact(spec, target, raw, spans, effective):
    line = _LABEL.sub("", _HEADER.sub("", raw))
    match = target.match(line)
    if not match or len(raw) > 240 or not raw.endswith("。") or target.search(line[match.end():]):
        return _Fact(spans)
    tail = line[match.end():]
    change = _UPDATE.fullmatch(tail)
    if not change:
        value = _match(spec, line, "")
        if (effective or _HEADER.match(raw) or not value or _UNSAFE.search(line)
                or _CORRECTION.search(line)):
            return _Fact(spans)
        return _Fact(spans, "base", value)
    if change["date"] and effective:
        return _Fact(spans)
    effective = change["date"] or effective
    if effective:
        try:
            _interval(effective)
        except ValueError:
            return _Fact(spans)
    old, new = change["old"] or "", change["new"]
    for value in (new, old):
        if value and (_match(spec, line[:match.end()] + value + "。", "") != value
                      or _UNSAFE.search(value) or _RESTRICTION.search(value)):
            return _Fact(spans)
    return _Fact(spans, "change", new, old, effective)


def _passages(spec, pages, source, hits):
    target = re.compile(re.escape(spec.who) + "的?" + spec.field)
    implicit = re.compile(rf"^(?:(?:本|该|此)(?:项目|工程|合同|协议|仓库)?的?|其)?{spec.field}")
    for page, text in pages.items():
        if spec.field not in text:
            continue
        for m in _SENTENCE.finditer(text):
            raw = m[0].strip()
            line = _LABEL.sub("", _HEADER.sub("", raw))
            if not target.search(line) and not (
                    implicit.match(line) and (_warning(raw, target, spec.field) or _UPDATE.search(raw))):
                continue
            a = m.start() + len(m[0]) - len(m[0].lstrip())
            b = a + len(raw)
            spans = (_span(source, page, raw, a, hits),)
            before = text[:a].rstrip(" \t")
            if (not target.match(line) or len(raw) > 240
                    or (before and not before.endswith(("\n", "。", "！", "？")))):
                yield _Fact(spans)
                continue
            if not before.strip() and page-1 in pages:
                prior = pages[page-1].rstrip()
                tail = re.search(r"[^。！？；\n]+[。！？；]?$", prior)
                if tail and (not prior.endswith(("。", "！", "？"))
                             or (re.search(r"以下|下列|下一条|下页|草案", tail[0])
                                 and _warning(tail[0], target, spec.field))):
                    yield _Fact(spans)
                    continue
            others = text[:a] + "\n" + text[b:]
            if any(_warning(other[0].strip(), target, spec.field) for other in _SENTENCE.finditer(others)):
                yield _Fact(spans)
                continue
            effective = ""
            if not text[b:].strip():
                extra, raw, effective = _boundary(raw, page, pages, source, hits, target, spec.field)
                spans += extra
            yield _parse_fact(spec, target, raw, spans, effective)


def _refs(first, last):
    return "".join(f"[{i}]" for i in range(first, last+1))


def _select_change(changes, base, asked, when):
    """Choose a value only when every dated step can be checked."""
    if len(changes) > 1:
        if not asked or any(not c.effective or not c.old for c in changes):
            return "", "", "多次修订需指定日期，且每次变更均须写明生效日和原值"
    previous = base
    for c in changes:
        if (c.old and c.old != previous) or _dimension(c.value) != _dimension(base):
            return "", "", "修订前数值、单位或计费周期无法与原条款对应"
        previous = c.value
    if asked:
        if not changes[0].effective or when:
            return "", "", "缺少唯一的时间依据，无法核对指定期间"
        try:
            start, end = _interval(asked)
        except ValueError:
            return "", "", "请核对提问中的日期"
        dates = [_interval(c.effective)[0] for c in changes]
        if len(set(dates)) != len(dates):
            return "", "", "同一生效日有多条修订，无法确认适用版本"
        if any(start < d <= end for d in dates):
            return "", "", "所问期间跨越生效日，请指定具体日期"
        applicable = [c for c, day in zip(changes, dates) if day <= start]
        if len(changes) > 1:
            return asked + "适用", applicable[-1].value if applicable else base, ""
        when = "new" if applicable else "old"
    if changes[0].effective and when not in ("old", "new"):
        return "", "", f"条款自{changes[0].effective}起生效，需要指定日期或说明修订前后"
    if when == "old":
        return "修订前", base, ""
    return "修订后", changes[0].value, ""


def document_revision(question, hits, engine, *, require_date=False):
    """Return (reading, exact source spans), or None for the ordinary field path."""
    query = _question(question)
    if not query:
        return None
    spec, when, asked = query
    if require_date and not asked:
        return None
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
        if any(len(span["text"]) > 240 for span in row.spans):
            return stop("条款过长，无法可靠定位修订范围")
        facts.append(row)
        if len(facts) > 5:
            return stop("同一字段存在多处记录，请缩小提问范围")
    if not facts:
        return None
    bases = [f for f in facts if f.kind == "base"]
    changes = [f for f in facts if f.kind == "change"]
    if changes and all(c.effective for c in changes):
        changes.sort(key=lambda c: _interval(c.effective)[0])
    unsafe = [f for f in facts if f.kind == "unsafe"]
    ordered = bases + changes + unsafe
    spans = [h for f in ordered for h in f.spans]
    locs = tuple(dict(n=i, start=h["char_start"], end=h["char_end"], text=h["text"])
                 for i, h in enumerate(spans, 1))

    def gap(reason):
        return Reading(_FIELD, gap=reason, locations=locs), spans

    for fact in unsafe:
        if len(fact.spans) > 1:
            return gap(f"第{fact.spans[-1]['page']}页的续文或适用条件无法确认，不能直接采用该数值")
    if len(bases) != 1 or unsafe:
        return gap("缺少唯一原条款，或存在冲突、未确认的修订或适用条件")
    base = bases[0].value
    if not changes:
        if when or asked:
            return gap("缺少明确的修订依据，无法确认指定时间的数值")
        page = pages[spans[0]["page"]]
        if len(spans) == 1 and not (_RESTRICTION.search(page) or _CORRECTION.search(page)):
            return None
        text = "".join(h["text"] for h in spans)
        answer = _LABEL.sub("", text[:-1]) + _refs(1, len(spans)) + "。"
    else:
        if any("另计" in s["text"] for s in bases[0].spans):
            return gap("附加费用未明确，无法核对修订范围")
        stage, value, error = _select_change(changes, base, asked, when)
        if error:
            return gap(error)
        verb = "为" if re.match(r"每|[-0-9]", value) else ""
        k = len(bases[0].spans)
        evidence = f"原条款{_refs(1, k)}和变更条款{_refs(k+1, len(spans))}"
        day = changes[0].effective if len(changes) == 1 else ""
        timing = f"（自{day}起生效）" if day else ""
        answer = f"根据{evidence}{timing}，{spec.who}{stage}的{spec.field}{verb}{value}。"
    return Reading(_FIELD, answer=answer, locations=locs), spans
