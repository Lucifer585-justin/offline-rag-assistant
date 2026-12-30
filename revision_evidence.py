"""Scoped Chinese revision statements. Work only from this turn's admitted passages."""
import calendar
from dataclasses import dataclass
from datetime import date
import re

from answer_review import Reading, sentences

_DATE = r"(?:19|20)\d\d年(?:\d{1,2}月(?:\d{1,2}日)?)?"
_NUMBER = r"(?:\d{1,6}(?:\.\d+)?|[一二三四五六七八九十百千万两零]{1,8})"
_VALUE = _NUMBER + r"(?:个工作日|工作日|自然日|天|日|个月|年|小时|万元|元|次|人|件|箱)"
_ACTION = r"(?:改为|调整为|变更为|缩短至|延长至|提高至|降低至)"
_OLD = r"修订前|变更前|调整前|原规定|原版|旧版|原来|原先"
_NEW = r"修订后|变更后|调整后|新规定|新版|新规"
_FIELDS = (r"申请期限|申诉期限|办理时限|受理时限|公示期限|租赁期限|借阅期限|借阅期|"
           r"保修期|质保期|有效期|报销上限|补贴上限|借阅上限|赔偿上限|"
           r"申请时限|办理期限|退货期限|还款期限|保存期限|最长年限|最长期限|期限|限额")
_GROUP = r"展示机|样机|临时人员|正式员工|试用期员工|外包人员|加急申请|普通申请|学生|教师|会员|非会员"
_WHEN = rf"(?:{_DATE}|{_OLD}|{_NEW})"
_QUERY = re.compile(
    rf"(?:(?P<prefix>{_WHEN})[,，]?的?)?(?P<name>[\w·-]{{2,26}}?)"
    rf"(?:在|于)?的?(?P<when>{_WHEN})?的?(?P<group>{_GROUP})?的?"
    rf"(?:规定的?)?(?P<object>合约|合同)?(?:签订)?的?(?P<field>{_FIELDS})"
    rf"(?:最长)?(?:是|为|有)?(?:多少|几|多久|多长)(?P<unit>个工作日|工作日|自然日|天|日|个月|年|小时|万元|元|次|人|件|箱)?"
)
_EXCEPTION = (rf"(?:[，,](?:(?:其中|但)?(?P<special>{_GROUP})(?:则)?(?:为|是)"
              rf"(?P<value>{_VALUE})|(?P<excluded>{_GROUP})除外))?")
_CHANGE = re.compile(
    rf"(?:(?:原为|原是|原定为|原规定为|由|从)(?P<before>{_VALUE})[，,]?)?"
    rf"(?:(?:自|从)(?P<effective>{_DATE})起[，,]?)?"
    rf"(?:(?:由|从)(?P<was>{_VALUE}))?{_ACTION}(?P<after>{_VALUE})" + _EXCEPTION)
_PREVIOUS = re.compile(rf"(?:原为|原是|原定为|原规定为)(?P<before>{_VALUE})")
_EDITION = re.compile(
    rf"(?:为|是)(?P<before>{_VALUE})[（(](?P<label>(?P<year>(?:19|20)\d\d)年?"
    rf"(?:新版|修订版|新修订的|修订后)[一-鿿]{{0,12}}?){_ACTION}(?P<after>{_VALUE})[）)]")
_WARNING = re.compile(r"不再|并非|不是|作废|撤销|有误|未经|尚未|拟|预计|计划于|暂定|建议|传闻|可能|草案|待定|取消|错误|未予|不予|未曾|未改|不改|废止|无效|失效|暂缓|仅供|仅适用|不适用|尚待|另有|另行|计划将|也许|待批")
_CHANGE_HINT = re.compile(_ACTION + r"|修订|变更|调整|原为|原规定|除外|例外")


@dataclass(frozen=True)
class Change:
    before: str = ""
    after: str = ""
    effective: str = ""
    label: str = ""
    group: str = ""
    value: str = ""


def _interval(s):
    """Closed range at the precision actually stated in a question."""
    nums = [int(n) for n in re.findall(r"\d+", s)]
    year, month, day = (nums + [1, 1])[:3]
    start = date(year, month, day)
    if len(nums) == 1:
        return start, date(year, 12, 31)
    if len(nums) == 2:
        return start, date(year, month, calendar.monthrange(year, month)[1])
    return start, start


def _unit(value):
    return re.sub(r"^" + _NUMBER, "", value)


def _rule(tail):
    if m := _PREVIOUS.fullmatch(tail):
        return Change(before=m["before"])
    if m := _EDITION.fullmatch(tail):
        if _WARNING.search(m["label"]):
            return None
        return Change(m["before"], m["after"], label=m["label"])
    if m := _CHANGE.fullmatch(tail):
        if m["before"] and m["was"]:
            return None
        return Change(m["before"] or m["was"] or "", m["after"], m["effective"] or "",
                      group=m["special"] or m["excluded"] or "", value=m["value"] or "")
    return None


def _extract(q, hit, loc):
    """Return False for unrelated, None for a related but unsafe clause."""
    subject, field, obj = q["name"], q["field"], q["object"] or ""
    text = loc["text"]
    head = re.escape(subject) + r"(?:的|规定的?)?" + obj + r"(?:签订的?)?" + field + r"(?:最长)?"
    direct = re.match(head, text)
    if direct:
        if text[-1] != "。" or _WARNING.search(text[direct.end():]):
            return None
        return _rule(text[direct.end():-1])
    # An article may introduce the named clause in the opening definition.
    # Only a subsequent impersonal contract sentence in that same passage qualifies.
    if (obj and field == "最长年限" and subject.endswith(("条款", "公约", "协议"))
            and hit.get("char_start") == 0 and re.match(re.escape(subject) + r"(?:[（(，,]|是)", hit["text"])):
        lead = re.match(r"所签订" + obj + r"最长(?:" + obj + r")?年限", text)
        if lead:
            prefix = hit["text"][:loc["start"]]
            if re.search(r"另[一有]|另一|相反|改按|另见|其他条款|另行规定", prefix):
                return None
            value = re.split("[，,。]", text[lead.end():])[0]
            rule = _rule(value)
            if (rule and rule.label and text.endswith("。") and not _WARNING.search(text)
                    and not re.search(r"除外|例外|但是|另有|除非", text)):
                return rule
            return None
    if subject in text and field in text and _CHANGE_HINT.search(text):
        return None
    return False


def _select(change, when):
    if re.fullmatch(_OLD, when):
        return "old"
    if re.fullmatch(_NEW, when):
        return "new"
    if not when:
        return "all"
    if not change.effective:
        raise ValueError("资料未明确生效日期，不能把版本年份当作生效日期")
    try:
        start, end = _interval(when)
        cutoff = _interval(change.effective)[0]
    except ValueError:
        raise ValueError("问题或原文中的日期无效") from None
    if start < cutoff <= end:
        raise ValueError("所问时段跨越修订生效日，请指明生效前或生效后")
    return "old" if end < cutoff else "new"


def _format(q, old, new, side):
    target = q["group"]
    values = [v for v in (old, new.after, new.value) if v]
    units = {_unit(v) for v in values}
    if len(units) != 1 or (q["unit"] and q["unit"] not in units):
        raise ValueError("原文单位不一致或与提问不符")
    if target and target == new.group and not new.value and side != "old":
        raise ValueError(f"原文明确将{target}排除在外，未给出其单独标准")
    if target and (target != new.group or not new.value or side == "old"):
        raise ValueError("未明确该对象在所问条件下的单独标准，不能套用通用值")
    if side == "old":
        if not old:
            raise ValueError("原文没有给出修订前的标准")
        return "按文中修订前的规定，为" + old
    if not new.after:
        raise ValueError("未找到已经确定的修订结果")
    if target:
        when = "自" + new.effective + "起" if new.effective else "按文中修订后的规定"
        return when + "，" + target + "为" + new.value
    if side == "all" and old and new.label:
        return old + "（" + new.label + "改为" + new.after + "）"
    timing = "自" + new.effective + "起" if new.effective else new.label or "修订后"
    result = ("原为" + old + "，" if side == "all" and old else "") + timing + "为" + new.after
    if new.group:
        result += "，" + new.group + ("为" + new.value if new.value else "除外")
    return result


def _nearby_limit(hit, loc):
    """Keep nearby caveats for comparison, even if separated by a full stop."""
    text = hit["text"]
    pos = hit.get("char_start", 0)
    prefix = text[:loc["start"] - pos].rstrip()
    preceding = re.search(r"[^。！？；\n]{1,150}[。；]?$", prefix)
    if preceding and _WARNING.search(preceding[0]):
        return dict(n=loc["n"], start=pos+preceding.start(), end=pos+preceding.end(), text=preceding[0])
    suffix = text[loc["end"] - pos:]
    following = re.match(r"\s*([^。！？；\n]{1,200}[。！？；]?)", suffix)
    if following:
        clause = following[1]
        if (_WARNING.search(clause) or re.search(r"例外|除外|除非|除.*外|^但|^除|仅限|另按|不含", clause)
                or re.match(rf"(?:其中|{_GROUP}|(?:自|从){_DATE}起|本条|该条|上述条款|此条)", clause)):
            return dict(n=loc["n"], start=loc["end"]+following.start(1),
                        end=loc["end"]+following.end(1), text=clause)


_PERSONAL_LOAN = re.compile(
    rf"我?(?P<first>{_DATE})?在(?P<name>[\w·-]{{2,22}}?)(?P<mid>{_DATE})?"
    rf"借(?:了本|了|一本)?书[,，]?(?:(?:日期是|时间是)?(?P<last>{_DATE})[,，]?)?"
    r"(?:当时|那时)?(?:最多)?(?:能|可以)借(?:多久|几天|多少天)")
_PERSONAL_LIMIT = re.compile(
    rf"我?在(?P<name>[\w·-]{{2,22}}?)(?:做|是|当|属于)(?P<role>外包|临时工|老师|{_GROUP})"
    rf"[,，]?(?P<date>{_WHEN})?(?:我)?(?:最多|最高)(?:能|可以)?"
    r"(?P<verb>报销|领(?:到)?|申请)(?:多少(?:钱|元)?)(?P<benefit>补贴)?")
_ROLES = {"外包": "外包人员", "临时工": "临时人员", "老师": "教师"}


def personal_revision(question):
    """Expand only complete single-intent requests with explicit subject and time/role."""
    q = re.sub(r"^请问[，,]?", "", question.strip()).rstrip("？?。")
    if m := _PERSONAL_LOAN.fullmatch(q):
        dates = re.findall(_DATE, q)
        if len(dates) == 1 and not re.search(_WHEN, m["name"]):
            return dates[0] + m["name"] + "的借阅期是多久？"
    if m := _PERSONAL_LIMIT.fullmatch(q):
        if re.search(_WHEN, m["name"]):
            return ""
        if m["verb"] == "报销" and not m["benefit"]:
            field = "报销上限"
        elif m["verb"] != "报销" and m["benefit"]:
            field = "补贴上限"
        else:
            return ""
        role = _ROLES.get(m["role"], m["role"])
        return m["name"] + (m["date"] or "") + role + "的" + field + "是多少？"
    return ""


def _excluded_group(question, hits):
    """Even if a paraphrase is unclear, do not reuse an explicitly excluded amount."""
    if not re.search("多少|上限|额度|几元|多久|几天|几年", question):
        return None
    for loc in sentences(hits):
        text = loc["text"]
        m = re.search(rf"(?P<role>{_GROUP})除外", text)
        if not m:
            continue
        names = [m["role"]] + [a for a, b in _ROLES.items() if b == m["role"]]
        if not any(name in question for name in names):
            continue
        if any(word in question and word in text for word in ("补贴", "报销", "借阅", "保修", "申请期限")):
            return Reading("修订条件", gap=f"检索到的条文有“{m['role']}除外”的限定，无法确认对应标准",
                           locations=(loc,))


_FOLLOWUP = re.compile(rf"那?({_WHEN})呢[？?]?")


def expand_revision(question, history):
    """Resolve one explicit time follow-up. Never reuse facts from chat history."""
    followup = _FOLLOWUP.fullmatch(question.strip())
    if not followup:
        return ""
    for msg in reversed(history):
        if msg["role"] == "user":
            previous = msg["content"].strip()
            if len(previous) > 90:
                return ""
            if not _FOLLOWUP.fullmatch(previous):
                break
    else:
        return ""
    previous = personal_revision(previous) or previous
    q = _QUERY.fullmatch(re.sub(r"^请问[，,]?", "", previous.strip()).rstrip("？?。"))
    if not q or (q["prefix"] and q["when"]):
        return ""
    return (q["name"] + followup[1] + (q["group"] or "") + "的"
            + (q["object"] or "") + q["field"] + "是多少" + (q["unit"] or "") + "？")


def read_revision(question, hits):
    question = re.sub(r"^请问[，,]?", "", question.strip()).rstrip("？?。")
    if len(question) > 90:
        return None
    q = _QUERY.fullmatch(question)
    if not q:
        return _excluded_group(question, hits)
    when = q["prefix"] or q["when"] or ""
    relevant = []
    before, changes = {}, {}
    unsafe = bool(q["prefix"] and q["when"])
    for loc in sentences(hits):
        hit = hits[loc["n"] - 1]
        rule = _extract(q, hit, loc)
        if rule is False:
            continue
        if loc in relevant:
            continue
        relevant.append(loc)
        if rule is None:
            unsafe = True
            continue
        if limit := _nearby_limit(hit, loc):
            relevant.append(limit)
            unsafe = True
        if rule.before:
            before.setdefault(rule.before, loc)
        if rule.after:
            changes.setdefault(rule, loc)
    if not relevant and re.search(_WHEN, q["name"]):
        return Reading("修订条件", gap="无法将所问时段与对象对应到明确条文")
    if not when and not q["group"] and not changes and not before and not any(
            _CHANGE_HINT.search(l["text"]) for l in relevant):
        return _excluded_group(question, hits)

    def gap(reason):
        return Reading("修订条件", gap=reason, locations=tuple(relevant[:5]))

    if unsafe:
        return gap("条文含未确认的修订或其他限定，无法确定适用标准")
    if len(before) > 1 or len(changes) > 1:
        return gap("同一对象和字段出现多个修订结果，请核对适用文件")
    if not relevant:
        return gap("未找到同时明确所问对象、字段和修订条件的原句")
    new = next(iter(changes), Change())
    old = next(iter(before), "")
    try:
        if new.effective:
            try:
                _interval(new.effective)
            except ValueError:
                return gap("条文中给出的生效日期无效")
        side = _select(new, when)
        result = _format(q, old, new, side)
    except ValueError as exc:
        return gap(str(exc))

    locations = []
    if old and side != "new" and not q["group"]:
        locations.append(before[old])
    if new.after and (side != "old" or new.effective and when.endswith(("年", "月", "日"))):
        if changes[new] not in locations:
            locations.append(changes[new])
    refs = "".join(f"[{n}]" for n in dict.fromkeys(l["n"] for l in locations))
    return Reading("修订条件", answer=result + refs + "。", locations=tuple(locations))
