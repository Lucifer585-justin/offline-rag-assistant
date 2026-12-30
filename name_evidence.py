"""Look up short Chinese names by explicit sentence heads, not arbitrary substrings."""
from dataclasses import dataclass
import re
import sqlite3

from answer_review import Reading, sentences
from bm25 import HAN
from detail_evidence import _pages

_CORRECTION = re.compile("勘误|撤销|作废|有误|更正|上述说法|不实|误称|原说法|不再使用|撤回|说法错误")
_NAME = rf"[{HAN}]"
_ALIAS = r"又称为?|又名|又叫做?|亦称|也叫做?|别名(?:为|是|有)?"
_SHORT = r"简称(?:为|是)?"
_QUERY = re.compile(
    rf"(?P<who>{_NAME}{{1,12}}?)的?(?:(?P<short>{_SHORT}什么)|"
    rf"(?:{_ALIAS})(?:什么|哪些)|(?:还)?有哪些别名)")
_CUE = re.compile(rf"{_ALIAS}|{_SHORT}")
_DANGER = re.compile(r"不叫|不再|并非|不是|未曾|曾经|传言|假设|错误|撤销|勘误|更正|有误|作废|"
                     r"误称|误传|否认|据说|仅限|暂定|如果|传说|可能|争议|示例|反例|不实|曾称|原称|但")
_UNCLEAR = re.compile(r"未知|不详|暂无|待定|未定|尚未|未确认|不确定|未公开|不明|未定名|尚无|无别名|没有|待查|"
                      r"或者|并不|除外|例外|已取消|仅在|并无|另有|并称|分别|仅供|并未|无效|有待|已被|尚待|存疑|尚无定论")
_VALUE = rf"{_NAME}{{1,16}}(?:、{_NAME}{{1,16}}){{0,7}}"
_CLAUSE = re.compile(
    rf"(?:[（(](?P<note>[^()（）\n。]{{1,64}})[）)])?[，,]?"
    rf"(?P<kind>{_ALIAS}|{_SHORT})[：:]?(?P<value>{_VALUE})"
    rf"(?:[，,](?:为|是|属|俗名|(?:{_NAME}{{2,6}})?俗称|学名|简称|号)[^。！？；]{{1,75}})?。")
_INLINE = re.compile(rf"[（(](?:{_SHORT})(?P<value>{_NAME}{{1,16}})[）)](?:[，,][^。？！；]{{1,90}})?。")


@dataclass(frozen=True)
class Name:
    who: str
    short: bool

    @property
    def field(self):
        return "简称" if self.short else "别名"


def name_query(question):
    q = re.sub(r"^请问[，,]?", "", question.strip()).rstrip("?？。")
    m = _QUERY.fullmatch(q)
    if not m or re.search(r"^(?:它|这|那|其|他们|她们|上述|该)|和|与|以及|分别|或者|是否|什么|哪些|根据|请|俗名|俗称|学名|^他$|^她$|^我$", m["who"]):
        return None
    return Name(m["who"], bool(m["short"]))


def missing_subject(q):
    return bool(re.fullmatch(r"(?:请问[，,]?)?(?:他|她|它)(?:司职什么位置|是做什么的|的职业是什么|又叫做?什么|又称什么|的别名是什么|叫什么名字)[?？。]?", q.strip()))


def index_names(rows):
    """Small, per-snapshot postings for sentences that mention a naming relation."""
    by_initial = {}
    for i, row in enumerate(rows):
        initials = {s[0] for raw in re.split(r"[。！？；\n]", row["text"])
                    if (s := raw.strip()) and _CUE.search(s)}
        for initial in initials:
            by_initial.setdefault(initial, []).append(i)
    return by_initial


def _tail(who, text):
    if not text.startswith(who):
        return None
    rest = text[len(who):].removeprefix("的")
    if not _CUE.search(rest):
        return None
    if _CUE.match(rest) or rest.startswith(("（", "(", "，", ",", "并非", "不是", "曾经", "原", "非", "并不", "未", "不再", "却", "据说", "未曾")):
        return rest


def candidates(spec, rows, index):
    for i in index.get(spec.who[0], ()):
        if any(_tail(spec.who, s.strip()) is not None
               for s in re.split(r"[。！？；\n]", rows[i]["text"])):
            yield i


def _value(spec, rest):
    if _DANGER.search(rest) or _UNCLEAR.search(rest) or rest.count("简称") > 1:
        return None
    m = _INLINE.fullmatch(rest) if spec.short else None
    if not m:
        m = _CLAUSE.fullmatch(rest)
        if not m or m["kind"].startswith("简称") != spec.short:
            return None
        if m["note"] and _CUE.search(m["note"]) and not re.fullmatch(rf"简称{_NAME}{{1,16}}", m["note"]):
            return None
    value = m["value"]
    # A final alternative can close a list. Reject an isolated A-or-B claim.
    if "或" in value and (value.count("或") != 1 or not re.fullmatch(
            rf"{_NAME}{{1,16}}(?:、{_NAME}{{1,16}})+或{_NAME}{{1,16}}", value)):
        return None
    if re.search(r"^(?:无|否|未知|不|未|暂|并非)|(?:又名|又叫|又称|简称|俗名|学名|别名|因为|的人|之一|而非|只是|是|的说法|没有|可以|称作|也叫|亦称|又被|等等|什么)", value):
        return None
    return value


def read_name(spec, hits, page_text):
    """Respond only from a unique value in an intact sentence inside the prompt."""
    try:
        pages = _pages(hits, page_text)
    except (OSError, LookupError, sqlite3.Error):
        pages = None
    if not pages:
        return Reading(spec.field, gap="无法核验名称原句在原页中的位置")
    values, uncertain, seen = {}, [], set()
    for loc in sentences(hits):
        h = hits[loc["n"]-1]
        key = h["source"], h["page"]
        identity = key, loc["start"], loc["end"]
        rest = _tail(spec.who, loc["text"])
        if rest is None or identity in seen:
            continue
        page = pages[key]
        before = page[:loc["start"]].rstrip(" \t")
        if before and not before.endswith(("。", "！", "？", "；", "\n")):
            continue
        seen.add(identity)
        val = _value(spec, rest)
        if not val or _CORRECTION.search(page):
            uncertain.append(loc)
        else:
            values.setdefault(val, loc)
    locs = tuple([*values.values(), *uncertain][:5])
    if uncertain or len(values) > 1:
        return Reading(spec.field, gap="名称存在冲突、限定或称谓类型不符，无法唯一确认"+spec.field, locations=locs)
    if not values:
        return Reading(spec.field, gap="未找到以完整名称开头、明确写出"+spec.field+"的原句")
    value, loc = next(iter(values.items()))
    return Reading(spec.field, answer=f"{spec.who}的{spec.field}是{value}[{loc['n']}]。", locations=(loc,))
