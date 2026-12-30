"""Conservative reading of explicit event totals in admitted Chinese sentences."""
from dataclasses import dataclass
import re
import sqlite3
import unicodedata

from answer_review import Reading, sentences
from claim_review import REF
from detail_evidence import _pages

FIELD = "事件数量"
_ACTION = "付款|支付|验收|培训|评审|测试|比赛|演练|检查|交付|审核|复核"
_UNIT = "阶段|步骤|批次|轮|期|次|场|步|批"
_TOTAL = "总共|一共|合计|共计|总计|共"
_Q = re.compile(
    rf"(?P<who>[\u3400-\u9fffA-Za-z0-9-]{{2,32}}?)的?"
    rf"(?:{_TOTAL})?(?:需要|须|需|安排|举行|进行)?(?P<action>{_ACTION})?(?:{_TOTAL})?"
    rf"(?:分为|分成|分|有|要|安排|进行|举行|举办|是)?(?:几|多少)(?:个)?"
    rf"(?P<unit>{_UNIT})(?P<after>{_ACTION})?")
_NUM = r"(?:[0-9]{1,6}|[零一二两三四五六七八九十百千]{1,8})"
_LIMIT = "至少|至多|不超过|不少于|最多|最少|约"
_NUMBER = rf"(?P<value>{_NUM}(?:[至到～~-]{_NUM})?)"
_COUNT = re.compile(
    rf"(?:{_TOTAL})?(?:分为|分成|分|有|为|是|设)?(?P<limit>{_LIMIT})?"
    rf"(?:安排|进行|举行|举办)?{_NUMBER}(?:个)?(?P<unit>{_UNIT})(?P<action>{_ACTION})?"
    r"(?P<tail>以上|以下|左右|以内)?")
_RISK = re.compile(r"不再|不含|并非|不是|未定|取消|撤销|更正|勘误|另有约定|作废|"
                   r"改为|调整为|变更|修订|原定|原为|暂定|预计|计划于|除外|例外|"
                   r"如果|若|除非|另计|视情况|待定|可能|假设|示例|错误|无效|仅限|但")
_REVISION = re.compile(r"不再|取消|撤销|更正|勘误|另有约定|例外|除外|作废|改为|变更|修订|追加|增至|增加|减少|另加|调整|另行通知|以.+为准|加赛|上述|无效")
_EXACT = r"(?:[1-9][0-9]{0,3}|[一二两三四五六七八九]?十[一二三四五六七八九]?|[一二两三四五六七八九])"
_PRODUCT = re.compile(rf"分({_EXACT})期(?:付款|支付)，每期(?:支付|付款)({_EXACT})次。")
_EQUAL = re.compile(r"(.{2,32}?)(?:的)?(?:每期|各期)(?:付款|支付)(?:的)?次数(?:是否|都)?(?:相同|一样|一致)吗?")
_SCHEDULE = re.compile(
    rf"分({_EXACT})期(?:付款|支付)，每期(?:支付|付款)({_EXACT})次"
    rf"(?:，(?:但)?(?:最后一期|末期|首期|第一期)(?:只|仅)?(?:付|支付|付款)({_EXACT})次)?。")
_OTHER_PAYMENT = re.compile(r"首期|最后一期|末期|第.{1,6}期|尾款|另付|另行支付|每期|付款|支付|免付|分期")
_CHANGE = re.compile(rf"原分({_EXACT})期(?:付款|支付)，现改为({_EXACT})期(?:付款|支付)。")


def _integer(text):
    if text.isascii():
        return int(text)
    digits = "零一二三四五六七八九"
    text = text.replace("两","二")
    if "十" in text:
        a, b = text.split("十")
        return (digits.index(a) if a else 1)*10 + (digits.index(b) if b else 0)
    return digits.index(text)


@dataclass(frozen=True)
class Event:
    subject: str
    action: str
    unit: str
    compare: bool = False

    @property
    def label(self):
        return self.subject + self.action


def event(question):
    q = re.sub(r"^请问[，,]?", "", question.strip()).rstrip("？?。")
    q = re.sub(r"(?:的)?(轮数|次数|期数|阶段数)(?:为|是)?多少$", lambda m: "共几"+m[1][:-1], q)
    compare = _EQUAL.fullmatch(q)
    if compare:
        q = compare[1] + "共付款几次"
    m = _Q.fullmatch(q)
    if not m or (m["action"] and m["after"]):
        return None
    who = m["who"]
    if who in ("比赛", "竞赛", "项目", "验收", "合同", "联赛", "工程", "计划", "付款"):
        return None
    if re.search(r"^(?:这|那|其|该|它|本次|上述)|分别|以及|或者|是否|每|第|不含|至少|最多|之后|之前|除了|和|与|还需|根据|请|为什么|如何|哪|什么|如果|预计|本来|原来|共计|总共|一共|需要|支付了|进行了|举行了|举办了", who):
        return None
    return Event(who, m["action"] or m["after"] or "", m["unit"], bool(compare))


def _action(a):
    return "付款" if a == "支付" else a


def _scope(spec, loc, hit):
    """Allow the short event name only immediately after a defining lead."""
    subject = re.escape(spec.subject)
    m = re.match(subject + r"的?", loc["text"])
    if m:
        return loc["text"][m.end():]
    if spec.action != "比赛" or not loc["text"].startswith("比赛"):
        return None
    prefix = hit["text"][:loc["start"]-hit["char_start"]]
    # A new topic or omitted page prefix cannot establish an antecedent.
    if (hit["char_start"] == 0 and re.fullmatch(
            subject + r"(?:（[^。\n]{1,30}）)?是[^。\n]{1,30}(?:竞赛|比赛|赛事)。", prefix)
            and not re.search("另一|其他|不同|之一|不是|并非", prefix)):
        return loc["text"]


def _parse(spec, line):
    """None means unrelated, empty string means no trustworthy explicit total."""
    action = _action(spec.action)
    head = re.match(rf"(?:{_TOTAL})?({_ACTION})", line)
    if head:
        if _action(head[1]) != action:
            return None
        line = line[head.end():]
    match = _COUNT.match(line)
    if not match:
        # An ordinal is not a total. It may coexist with a valid total.
        if re.match(rf"第{_NUM}(?:个)?{spec.unit}", line) and not _RISK.search(line):
            return None
        return "" if spec.unit in line else None
    after = _action(match["action"] or "")
    if (after and after != action) or (action and not head and not after):
        return None
    if match["unit"] != spec.unit:
        return None
    tail = line[match.end():]
    # Do not silently discard conditions in a trailing clause.
    if tail != "。" and not re.fullmatch(
            r"，(?:(?:接著|接着|随后|另有|另行|之后)[^。]{1,70}|每(?:期|次)[^，。]{1,24})。", tail):
        return ""
    if _RISK.search(line) or "," in tail or re.search(
            rf"{_NUM}(?:个)?{spec.unit}|追加|加赛|增加|减少|延期|改期", tail):
        return ""
    return match[0]


def _payment_conflict(text, subject):
    for clause in re.split(r"[。！？\n]", text):
        if _OTHER_PAYMENT.search(clause):
            return True
        # A different named project's application or review period cannot
        # revise this schedule. Keep ambiguous cancellations and bare counts.
        if subject not in clause and re.fullmatch(
                r"[\u3400-\u9fffA-Za-z0-9-]{2,32}的(?:申请|报名|公示|审核)期限"
                r"原为[0-9]+天，(?:自[0-9年月日]+起)?(?:现)?(?:改为|调整为)[0-9]+天", clause):
            continue
        if _RISK.search(clause) or _REVISION.search(clause) or re.search(
                rf"{_NUM}(?:期|次)|只付|仅付|停付|少付", clause):
            return True
    return False


def read_count(question, hits, page_text):
    spec = event(question)
    if not spec or not hits:
        return None
    try:
        pages = _pages(hits, page_text)
    except (OSError, LookupError, sqlite3.Error):
        pages = None
    if not pages:
        return Reading(FIELD, gap="无法确认计数原句在原页中的位置")
    # A conditional about a different event (e.g. a tie-break) does not
    # qualify the total. Revisions on the same page need explicit handling.
    unsafe = set()
    for h in hits:
        for clause in re.split(r"[。！？\n]", h["text"]):
            if (_REVISION.search(clause) or
                    (_RISK.search(clause) and (spec.label in clause or
                     spec.unit in re.sub(rf"第{_NUM}个?{spec.unit}", "", clause)))):
                unsafe.add((h["source"], h["page"]))
    values, uncertain, seen = [], [], set()
    for loc in sentences(hits):
        hit = hits[loc["n"]-1]
        key = hit["source"], hit["page"]
        identity = key, loc["start"], loc["end"]
        if identity in seen:
            continue
        line = _scope(spec, loc, hit)
        if line is None:
            continue
        seen.add(identity)
        # Strictly contiguous, same-sentence installment schedules only.
        product = _PRODUCT.fullmatch(line) if _action(spec.action) == "付款" and spec.unit == "次" else None
        change = _CHANGE.fullmatch(line) if _action(spec.action) == "付款" and spec.unit == "期" else None
        if spec.compare:
            schedule = _SCHEDULE.fullmatch(line)
            if not schedule or _integer(schedule[1]) < 2:
                uncertain.append(loc)
                continue
            same = not schedule[3] or _integer(schedule[2]) == _integer(schedule[3])
            value = ("相同" if same else "不相同") + "，" + loc["text"][:-1]
        elif product:
            a, b = map(_integer, product.groups())
            value = f"{spec.subject}分{product[1]}期付款，每期支付{product[2]}次，合计 {a} × {b} = {a*b}次"
        elif change:
            value = loc["text"][:-1]
        else:
            value = _parse(spec, line)
            if value:
                # Quote the exact first clause, including its original qualifiers.
                clause = loc["text"].split("，")[0].removesuffix("。")
                value = clause if clause.startswith(spec.subject) else spec.subject + clause
        if value is None:
            continue
        page = pages[key]
        before = page[:loc["start"]].rstrip(" \t")
        blocked = key in unsafe
        if product or spec.compare:
            # Never multiply or assert uniform payments over a separate exception.
            rest = page[:loc["start"]] + page[loc["end"]:]
            blocked = _payment_conflict(rest, spec.subject)
            for h in hits:
                if (h["source"], h["page"]) != key and (
                        h["source"] == key[0] or spec.subject in h["text"]):
                    if _payment_conflict(h["text"], spec.subject):
                        blocked = True
        if change:
            rest = page[:loc["start"]] + page[loc["end"]:]
            blocked = bool(_RISK.search(rest) or _REVISION.search(rest))
        if not value or blocked or (before and not before.endswith(("。","！","？","\n"))):
            uncertain.append(loc)
        else:
            values.append((value, loc))
    if len(values) == 1 and not uncertain:
        # A subsequent shorthand total on the same page may conflict with
        # the explicit one. Never use a detached shorthand as positive proof.
        for _, anchor in values:
            src = hits[anchor["n"]-1]
            for other in sentences(hits):
                h = hits[other["n"]-1]
                if ((h["source"], h["page"]) != (src["source"], src["page"])
                        or other["start"] == anchor["start"]):
                    continue
                short = re.match(r"(?:该|本次|本|此次)?(?:比赛|竞赛|工程|项目|计划|赛事|联赛|测试|培训|验收|评审|付款|支付)", other["text"])
                if short and _parse(Event("", "", spec.unit), other["text"][short.end():]) is not None:
                    if not spec.action or short[0].endswith(spec.action):
                        uncertain.append(other)
    if uncertain or len(values) > 1:
        return Reading(FIELD, gap="数量有冲突、修订或附加条件，无法唯一确认",
                       locations=tuple(([loc for _, loc in values] + uncertain)[:5]))
    if not values:
        return Reading(FIELD, gap=f"没有找到明确对应“{spec.label}”的总数（{spec.unit}），不能用序号或其他事件推算")
    value, loc = values[0]
    return Reading(FIELD, answer=f"{value}[{loc['n']}]。", locations=(loc,))


def explanation(answer):
    if answer.startswith(("相同，", "不相同，")):
        return "按同一句中的付款约定比较各期次数，保留原文中的例外"
    if " × " in answer:
        return "按原句中的期数和每期次数相乘，合计为计算结果"
    if "现改为" in answer:
        return "同时列出原约定和明确修订后的期数"
    return "按原句核对计数对象、单位和限定，序号不计入总数"


def _signature(text):
    """Compare a single explicit total. Ignore arithmetic and compound replies."""
    text = unicodedata.normalize("NFKC", text)
    if re.search("并非|不是|不为|未|不能|不可|没有|不含|假如|如果|或|而非", text):
        return None
    matches = list(_COUNT.finditer(text))
    if len(matches) != 1:
        return None
    m = matches[0]
    ends = re.split("[至到~-]", m["value"])
    if not all(re.fullmatch(_EXACT, n) for n in ends):
        return None
    before = text[:m.start()]
    if re.search(r"并非|不是|未|不含|不止|大约|接近|超过|至少|至多|最多|最少|每|仅限|[.0-9-]$", before):
        return None
    bounds = {"最多":"至多", "不超过":"至多", "最少":"至少", "不少于":"至少"}
    return (tuple(map(_integer, ends)), m["unit"], bounds.get(m["limit"], m["limit"]),
            m["tail"], before.endswith("第"))


def check_count(question, checks, hits, page_text):
    """Show the conflicting sentence without changing a model's reference."""
    if len(checks) != 1 or checks[0]["status"] not in ("review", "literal", "mismatch"):
        return
    c = checks[0]
    q = re.sub(r"^(?:根据原文|请告诉我|根据材料|请查一下)[，,]?", "", question)
    spec = event(q)
    if not spec or spec.compare or not c["refs"]:
        return
    reading = read_count(q, hits, page_text)
    if not reading or not reading.answer:
        return
    claim = REF.sub("", c["claim"]).strip(" 。")
    observed = _signature(claim)
    expected = _signature(REF.sub("", reading.answer))
    if not observed or not expected or (observed == expected and reading.locations[0]["n"] in c["refs"]):
        return
    c.update(status="mismatch", target=True, locations=reading.locations,
             reason="总数、计量单位、限定或引用位置与原句不一致，请核对")
