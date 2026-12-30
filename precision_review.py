"""Compare narrowly identified fields in completed replies. Never edit the answer."""
import re
import sqlite3

from answer_review import sentences
from claim_review import REF
from detail_evidence import _CORRECTION, _UNSAFE, _pages, _warn

_NAME = r"[一-鿿A-Za-z0-9·-]"
_FIELD = (r"占地面积|建筑面积|面积|长度|宽度|高度|海拔|重量|质量|人数|数量|容量|时长|"
          r"工期|期限|时间|费用|押金|预算|金额|学费|租金|费")
_AMOUNT = re.compile(rf"(?P<subject>{_NAME}{{2,24}}?)(?P<of>的)?"
                     rf"(?P<field>(?(of)[一-鿿]{{0,5}}?|)(?:{_FIELD}))"
                     r"(?:是|为|有)?(?:多少|多久|多长)(?:[一-鿿]{1,5}|%)?")
_AWARD = re.compile(rf"(?P<person>{_NAME}{{2,16}}?)(?P<age>\d{{1,3}}岁时)?"
                    rf"(?:凭借?|以)哪(?:一)?[部篇件首](?:作品|影片|小说|歌曲)?"
                    rf"(?:获得|赢得|荣获)(?P<award>{_NAME}{{2,30}}奖)")
_WORK = re.compile(rf"(?P<subject>{_NAME}{{2,24}}?)的(?P<field>指定教材|教材|指定读物|"
                   r"获奖作品|参赛作品|首部作品|参展作品)(?:是|为)(?:什么|哪一?[本部篇件])")
_ACTION = re.compile(rf"({_NAME}{{2,16}}?)(?:能否|可否|是否可以)({_NAME}{{2,18}})")
_TITLE = r"(?:《([^《》]{1,40})》|〈([^〈〉]{1,40})〉)"
_NUM = r"\d{1,12}(?:\.\d{1,8})?"
_UNIT = (r"[万亿千]?(?:平方米|平方公里|千克|公斤|厘米|毫米|千米|公里|公顷|米|吨|元|人|"
         r"分钟|小时|个月|工作日|天|日|年|升|件|台|个|%)")
_VALUE = re.compile(
    rf"(?:为|有|是|:|：)?(?P<mod>大约|约|将近|近|不超过|不高于|不低于|不少于|"
    rf"最多|至少|至多|超过|多于|低于|少于|高于)?(?:为|有|是)?"
    rf"(?P<a>{_NUM})(?:(?P<first>{_UNIT})?[至到~～—-](?P<b>{_NUM}))?"
    rf"(?P<unit>{_UNIT})(?P<suffix>左右|以上|以下|以内)?")
_EQUIV = {"大约": "约", "左右": "约", "将近": "近", "以上": "至少", "不少于": "至少",
          "不低于": "至少", "以下": "至多", "以内": "至多", "最多": "至多",
          "不超过": "至多", "不高于": "至多"}
_NEG = re.compile(r"否认|并未|并不|并非|没有|不曾|不得称|未曾|未获|未以|未凭|并无|不允许")
_PERMISSION = re.compile(r"不得|禁止|不可(?:以)?|不能|不允许|可以|允许|能够")


def _quantity(value):
    m = _VALUE.fullmatch(value)
    if not m or (m["mod"] and m["suffix"]):
        return None
    mod = m["mod"] or m["suffix"] or ""
    return (_EQUIV.get(mod, mod), m["a"], m["first"] or m["unit"], m["b"], m["unit"])


def _title(value):
    m = re.fullmatch(_TITLE, value)
    if m:
        return m[1] or m[2]
    if re.fullmatch(r"[\w·]{1,32}", value):
        return value


def _permission(value, action):
    m = _PERMISSION.match(value)
    if m and value[m.end():] == action:
        return "允许" if m[0] in ("可以", "允许", "能够") else "禁止"


def _topic(hit, subject):
    """Only use a page lead visible in this hit, with a boundary after the name."""
    return hit["char_start"] == 0 and re.match(
        re.escape(subject) + r"(?:[（(，,：:]|是|为|位于|生于)", hit["text"])


def _field_match(m, claim, is_work):
    subject, field = m["subject"], m["field"]
    prefix = re.escape(subject) + "的?" + re.escape(field)
    read = _title if is_work else _quantity
    value = re.sub(rf"^(?:{prefix}|{re.escape(field)})", "", claim)
    if is_work:
        value = re.sub("^(?:是|为)", "", value)
    got = read(value)
    if not got:
        return None

    def find(line, hit):
        for clause in re.split("[，,]", line):
            v = re.match(prefix, clause)
            if v:
                tail = clause[v.end():]
            elif (not is_work and _topic(hit, subject)
                  and (line.startswith((subject, field)) or line.lstrip("，,").startswith(("是", "为", "位于")))
                  and hit["text"].count(field) == 1 and clause.startswith(field)):
                # A field alone on a page headed by the subject is only a lead.
                tail = clause[len(field):]
            else:
                continue
            if is_work:
                tail = re.sub("^(?:是|为)", "", tail)
            if expected := read(tail):
                yield expected

    return got, find, "作品名称" if is_work else "数值、单位或限定词"


def _award_match(m, claim):
    who, age, award = m["person"], m["age"], m["award"]
    relation = rf"(?:凭借?|以){_TITLE}(?:获得|赢得|荣获){re.escape(award)}"
    full = re.fullmatch(re.escape(who) + relation, claim)
    got = (full[1] or full[2]) if full else _title(claim)
    if not got:
        return None

    def find(line, hit):
        direct = line.startswith(who)
        if age:
            if not line.startswith((who + age, age)):
                return
            direct = line.startswith(who + age)
        if not direct and not (age and _topic(hit, who)):
            return
        for clause in re.split("[，,]", line):
            prefix = re.escape(who) + re.escape(age or "")
            if age:
                prefix = rf"(?:{prefix}|{re.escape(age)})"
            work = re.fullmatch(rf"(?:{prefix}|并){relation}(?:第[一二三四五六七八九十\d]+名)?", clause)
            if work:
                yield work[1] or work[2]

    return got, find, "获奖作品名称"


def _comparison(question, claim):
    if m := _ACTION.fullmatch(question):
        who, action = m.groups()
        got = _permission(claim.removeprefix(who), action)
        if got:
            def find(line, hit):
                if line.startswith(who):
                    if expected := _permission(line[len(who):], action):
                        yield expected
            return got, find, "允许或禁止条件"
    elif not _NEG.search(claim):
        if m := _AMOUNT.fullmatch(question):
            return _field_match(m, claim, False)
        if m := _WORK.fullmatch(question):
            return _field_match(m, claim, True)
        if m := _AWARD.fullmatch(question):
            return _award_match(m, claim)


def check_precision(question, checks, hits, page_text):
    """A warning requires a unique reading, with offsets checked against the page."""
    if len(checks) != 1 or not hits:
        return
    check = checks[0]
    if check["status"] not in ("review", "literal") or not check["refs"] or check.get("coverage"):
        return
    q = re.sub(r"^请问[，,]?", "", question.strip()).rstrip("？?。")
    claim = REF.sub("", check["claim"]).strip(" 。.!！")
    if len(q) > 90 or len(claim) > 120 or _UNSAFE.search(q + claim):
        return
    spec = _comparison(q, claim)
    if not spec:
        return
    got, find, label = spec
    try:
        pages = _pages(hits, page_text)
    except (OSError, LookupError, sqlite3.Error):
        return
    if not pages or any(_CORRECTION.search(h["text"]) for h in hits):
        return
    readings = []
    for loc in sentences(hits):
        hit = hits[loc["n"] - 1]
        page = pages[hit["source"], hit["page"]]
        before = page[:loc["start"]].rstrip(" \t")
        text = loc["text"]
        if ((before and not before.endswith(("。", "！", "？", "；", "\n")))
                or not text.endswith(("。", "；")) or _UNSAFE.search(text)):
            continue
        line = re.sub(r"^[一-鿿]{2,12}[：:]", "", text[:-1])
        if label != "允许或禁止条件" and _NEG.search(line):
            continue
        readings.extend((v, loc) for v in find(line, hit))
    if len({v for v, _ in readings}) != 1:
        return
    expected = readings[0][0]
    cited = [loc for _, loc in readings if loc["n"] in check["refs"]]
    if cited and got != expected:
        _warn(check, cited, label + "与候选原句不一致")
    elif not cited and got == expected:
        _warn(check, [loc for _, loc in readings], "仅在其他片段找到所问对象与取值")
