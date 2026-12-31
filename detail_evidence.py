"""Read a narrowly specified field from complete admitted sentences.

The page reader verifies offsets and sentence boundaries only. Subject context
must itself be present in the returned, contiguous passages on that page.
"""
from dataclasses import dataclass
import re
import sqlite3
import unicodedata

from answer_review import Reading, sentences
from claim_review import REF
from evidence_gate import FEE_FIELDS

_NAME = r"[\u3400-\u9fff\U00020000-\U0002fa1fA-Za-z0-9-]"
_SUB = rf"(?P<who>{_NAME}{{2,32}}?)的?"
_ALIAS = re.compile(_SUB + r"(?:有哪些俗名|有什么俗名|(?:俗名|俗称)(?:叫做?|为|是|有)(?:哪些|什么))")
_POPULATION = re.compile(
    rf"(?P<who>{_NAME}{{1,26}}?(?:的人|人员|会员|员工|居民|观众|学生|志愿者|人数))"
    r"(?:大?约)?(?:为|有|是)?多少人")
_PEOPLE_VALUE = re.compile(
    r"((?:(?:大?约|近|超过|至少|至多)(?:有|为|是)?|(?:有|为|是)(?:大?约)?)?"
    r"\d{1,9}(?:\.\d+)?(?:[万亿千百]人?|人))(?:，[^。]{1,140})?。")
_ITEM = rf"{_NAME}{{1,16}}(?:[（(][雌雄](?:性)?[）)])?"
_NAMES = re.compile(rf"[，,]?(?:(?:又名|又称){_ITEM}(?:、{_ITEM})*[，,])?"
                    rf"俗(?:名|称)(?:包括|为|是|有)?[：:]?(?P<value>{_ITEM}(?:、{_ITEM})*)"
                    r"\s*(?:，为[^，。]{1,48}|，是一种[一-鿿]{1,24})?。")
_FIELDS = "全长|营业收入|净利润|违约金|付款期限|交付期限|保修期|额定功率|额定电压|最大载荷|容量|有效期|截止日期|交付日期|" + "|".join(FEE_FIELDS)
_MEASURE = re.compile(_SUB + rf"(?P<field>{_FIELDS})(?:是|为|有)?(?:多少|多长|多久|哪天|哪一天|什么时候)"
                            r"(?P<unit>公里|千米|米|天|日|个月|年|万元|亿元|元|千瓦|瓦|伏|千克|公斤|吨|升)?")
_NUMBER = r"-?\d+(?:\.\d+)?"
_UNIT = r"亿元|万元|元|千米|公里|米|个工作日|工作日|自然日|天|日|个月|年|千瓦|瓦|伏|千克|公斤|吨|升|%|％"
_VALUE = (rf"(?:\d{{4}}年\d{{1,2}}月\d{{1,2}}日(?:前|起|止)?|"
          rf"(?:大约|约为?|近|至少|至多|不少于|不超过|不低于|不高于|低于|超过|高于)?"
          rf"{_NUMBER}(?:(?:{_UNIT})?[至到~～—-]{_NUMBER})?(?:{_UNIT})(?:左右|以上|以下|以内|之内|内)?)")
_AMOUNT = re.compile(rf"(?:为|是|[：:])?(?P<value>{_VALUE})。")
# Strip only neutral document labels for matching. Keep the original quote and offsets.
_LABEL = re.compile(r"^(?:(?:租赁|采购|服务)?合同(?:摘要|条款|说明)?|"
                    r"(?:使用|操作|产品|设备|仓储)?(?:说明书?|手册|规程)|"
                    r"(?:报名|收费|业务)?(?:公告|通知))[：:]\s*")
_FEE = re.compile(rf"(?:为|是|[：:])?(?P<period>每[年月日次])?(?P<value>{_VALUE})"
                  r"(?:，(?P<extra>[一-鿿]{1,6}费)另计)?。")
_RESTRICTION = re.compile(r"仅限|仅适用|除外|例外|另行约定|已变更|调整为|改为|不再|已废止|仅对|仅在|仅供|改成|以[^。\n]{1,32}为准")
_FEATURE = re.compile(_SUB + r"(?P<field>镇馆之宝|旗舰产品|代表作|主打产品)是(?:什么|哪一件|哪款)(?:动物的化石)?")
_CAR = re.compile(rf"(?P<model>{_NAME}{{2,22}}?\d+(?:\.\d+)?)(?P<unit>米?)[（(](?P<code>[A-Za-z0-9-]{{2,10}})[）)]"
                  r"(?:后|后来)?(?:改)?(?:被|由)(?:什么车|哪种车型|哪款车)取代")
_UNSAFE = re.compile(r"并非|不是|未定|未确定|无效|尚未|不叫|别称|误传|传说|不适用|未知|不详|无记载|没有|误称|可能|传言|据说|疑似|曾经|假设|如果|例外|除外|仅限|但|改为|暂定|预计")
_CORRECTION = re.compile(r"更正|勘误|作废|修正|无效|有误|错误|辟谣|不实|失实|否认|草案|反例|示例|撤销|上述说法|以下说法|仅供参考|以此为准|不再适用|已调整|已取消|补充条款|另有约定")
DETAILS = {"人数", "俗名", "替代车型", "镇馆之宝", "旗舰产品", "代表作", "主打产品", *_FIELDS.split("|")}


@dataclass(frozen=True)
class Query:
    who: str
    field: str
    unit: str = ""


def _query(q):
    q = re.sub(r"^请问[，,]?", "", q.strip()).rstrip("？?。")
    population = _POPULATION.fullmatch(q)
    if population:
        return Query(population["who"], "人数")
    car = _CAR.fullmatch(q)
    if car:
        return Query(car["model"] + "米（" + car["code"] + "）", "替代车型")
    m = _ALIAS.fullmatch(q) or _MEASURE.fullmatch(q) or _FEATURE.fullmatch(q)
    if m and not re.search(r"^(?:它|这|那|该|上述)|和|与|以及|或者|分别|是否|什么|哪些", m["who"]):
        return Query(m["who"], m.groupdict().get("field","俗名"), m.groupdict().get("unit","") or "")


_RELATION = re.compile(
    rf"(?:请问[，,]?)?(?P<who>{_NAME}{{2,32}}?)(?P<verb>受到|得到|获得|接受)(?:了)?"
    rf"(?:哪|什么|谁){_NAME}{{0,10}}?的(?P<relation>[一-鿿]{{2,8}})[？?]?")
_SCOPE_CHANGE = re.compile(
    r"改由|另一|其他|另有|转为|变更|改为|取消|作废|更正|误传|曾经|据说|并非|没有|不再|并未|未受|假设|可能|计划|目前|此前|后来|当年|现时"
    r"|本月|上月|去年|今年|明年|季度|上期|下期|截至|自从|原来|已经停止|否认|并不|从未|无权")


def adjacent_evidence(question, hits, page_text):
    """Verify a single contiguous sentence, without changing retrieval admission."""
    match = _RELATION.fullmatch(question.strip())
    if not match or len(hits) != 1:
        return hits
    h = hits[0]
    text, end = h["text"], h.get("char_end")
    who, verb, relation = match.groups()
    if (h.get("char_start") != 0 or end != len(text) or "prompt_text" in h
            or not text.startswith(who + "是") or not text.endswith("。")
            or "\n" in text or relation in text or _SCOPE_CHANGE.search(text)
            or _UNSAFE.search(who) or re.search(r"\d+年", who)):
        return hits
    try:
        page = page_text(h["source"], h["page"]) or ""
    except (OSError, LookupError, sqlite3.Error):
        return hits
    if not page.startswith(text) or page.count(relation) != 1 or _CORRECTION.search(page):
        return hits
    sentence = re.match(r"[^。\n！？；]{1,239}。", page[end:])
    if not sentence:
        return hits
    line = sentence[0]
    # An anaphor must name the same category without an intervening named peer.
    subject = who
    kind = None
    if not line.startswith(who):
        kind = re.search(r"(?:公司|机构|学校|项目|团队|产品|线路|线|馆|站|厂|社)$", who)
        if not kind or not line.startswith("本" + kind[0]):
            return hits
        subject = "本" + kind[0]
        peer = rf"(?:[0-9]+[A-Za-z]?{kind[0]}|[一-鿿]{{2}}{kind[0]}(?:是|为|在|于|则|也|由|获|受))"
        if re.search(peer, text[len(who):].replace("本" + kind[0], "")):
            return hits
    fact = re.search(rf"{verb}(?:了)?{_NAME}{{2,32}}的{relation}(?=[，,。])", line)
    if (not fact or line.count(verb) != 1 or _SCOPE_CHANGE.search(line)
            or (kind and re.search(peer, line[len(subject):fact.start()]))
            or not re.fullmatch(r"(?:(?:在|因|由于|面临|途经|位于|自)[^。]{1,100}，(?:再加上|加上|同时|并且|也|还)|也|还|同时)?",
                                line[len(subject):fact.start()])
            or _UNSAFE.search(line[:fact.end()]) or re.search(r"\d+年|该[一-鿿]|而是|别的", line)):
        return hits
    return [dict(h, text=text + line, char_end=end + len(line))]


def _alias_tail(tail):
    """Skip only a complete scientific name. Keep regional/time qualifiers."""
    match = re.match(r"^(?:（([^（）]{1,80})）|\(([^()]{1,80})\))(?=[，,])", tail)
    if match:
        note = unicodedata.normalize("NFKC", match[1] or match[2]).strip()
        note = re.sub(r"^学名\s*:\s*", "", note)
        if (note[:1], note[-1:]) in {('"', '"'), ("“", "”")}:
            note = note[1:-1]
        if re.fullmatch(r"[A-Z][a-z]{1,24}\s+[a-z]{2,30}(?:\s+[a-z]{2,30})?", note):
            return tail[match.end():]
    return tail


def _pages(hits, page_text):
    pages = {}
    for hit in hits:
        key = hit["source"], hit["page"]
        if key not in pages:
            pages[key] = page_text(*key)
        page = pages[key]
        a, b = hit.get("char_start"), hit.get("char_end")
        if not (isinstance(page, str) and type(a) is int and type(b) is int
                and 0 <= a < b <= len(page) and page[a:b] == hit["text"]):
            return None
    return pages


def _prefix(hits, key, start):
    # Never bridge omitted text, another page or a different file.
    text = ""
    for h in sorted(hits, key=lambda h:h["char_start"]):
        if (h["source"], h["page"]) != key:
            continue
        a = h["char_start"]
        if a <= len(text):
            text += h["text"][len(text)-a:]
    return text[:start] if len(text) >= start else ""


def _match(spec, text, prefix):
    """None for unrelated sentences, empty string for an ambiguous attempt."""
    who, field = spec.who, spec.field
    if field == "替代车型":
        line = text.replace("(", "（").replace(")", "）")
        if who not in line or "取代" not in line:
            return None
        head, _, suffix = line.partition(who)
        if head and not re.search(r"(?:引入|购入|采用)(?:一辆)?$", head):
            return ""
        m = re.fullmatch(r"(?:[^，。]{0,14}巴士，(?:取代一辆[^，。]{1,12}巴士，)?该车)?"
                         rf"(?:及后|后来|后)?改?[由被]({_NAME}{{2,24}}?\d+(?:\.\d+)?米（[A-Za-z0-9-]{{2,10}}）)取代。", suffix)
        return m[1] if m else ""
    if field == "人数":
        if who not in text or not re.search(r"[\d万亿]|不详|未知|未定|更正|调整", text):
            return None
        m = _PEOPLE_VALUE.fullmatch(text[len(who):]) if text.startswith(who) else None
        if not m or re.search(r"减少|增加|调整|改为|现为|其中仅|实际|另有|更正|修订|原有|仅为|实为|增至|降至|而非", text):
            return ""
        return m[1]
    if field == "俗名":
        if not re.search("俗名|俗称",text) or who not in text:
            return None
        if not text.startswith(who):
            return "" if _UNSAFE.search(text) else None
        m = _NAMES.fullmatch(_alias_tail(text[len(who):]))
        return m["value"] if m else ""
    if field in ("镇馆之宝","代表作","旗舰产品","主打产品"):
        if field not in text:
            return None
        head, _, tail = text.partition(field)
        if head not in (who, who+"的"):
            if head not in ("展出的藏品中包括","该馆的","本馆的","该公司的","其"):
                return "" if who in text else None
            if not re.match(re.escape(who)+r"[（(，是为]", prefix):
                return None
            # Only an explicit topic in this paragraph can license anaphora.
            if "\n" in prefix or re.search(r"(?:另|其他|另一|参观|隔壁)[^。]{0,18}(馆|公司|集团|作家)|(?:^|。)[^，。（）]{1,16}(?:馆|公司|集团)(?:是|为|位于|也|的)",prefix.replace(who,"")):
                return ""
        m = re.fullmatch(rf"(?:是|为|有)?(?:“[^”]{{1,18}}”)?({_NAME}{{2,24}}?)(?:的化石)?"
                         r"(?:，以及[^。]{1,90}等[^。]{0,60}化石)?。", tail)
        return m[1] if m else ""
    if field == "全长" and text.startswith("全路长") and who.endswith("路"):
        if not re.fullmatch(re.escape(who) + r"是[^。\n]{2,50}(?:道路|干道|公路)。"
                            r"(?:全路分[^。\n]{1,40}段(?:，[东西南北][起至接抵达][^，。\n]{1,16}){0,2}。)?",prefix):
            return None
        m = re.fullmatch(rf"全路长({_VALUE})(?:、宽{_NUMBER}米(?:，设置双向\d+车道)?)?。",text)
        return _quantity(spec, m[1]) if m else ""
    if field in FEE_FIELDS or field == "容量":
        line = _LABEL.sub("", text, count=1)
        subject = re.escape(who) + "的?" + field
        match = re.match(subject, line)
        if not match:
            # Do not silently ignore a competing qualified or superseded statement.
            return "" if re.search(subject, line) else None
        tail = line[match.end():]
        fee = field in FEE_FIELDS
        m = (_FEE if fee else _AMOUNT).fullmatch(tail)
        if not m or (fee and field in (m["extra"] or "")):
            return ""
        value = _quantity(spec, m["value"])
        if not value or len(set(re.findall(_UNIT, value))) != 1:
            return ""
        if fee and m["period"]:
            return m["period"] + value
        return value
    if not re.match(re.escape(who)+r"的?"+field,text):
        return None
    m = _AMOUNT.fullmatch(re.sub("^"+re.escape(who)+r"的?"+field,"",text))
    return _quantity(spec, m["value"]) if m else ""


def _quantity(spec, value):
    units = re.findall(_UNIT, value)
    if spec.field.endswith("日期"):
        return value if re.fullmatch(r"\d{4}年\d{1,2}月\d{1,2}日[前起止]?",value) else ""
    allowed = {
        "全长": {"公里","千米","米"}, "营业收入": {"亿元","万元","元"},
        "净利润": {"亿元","万元","元"}, "违约金": {"亿元","万元","元","%","％"},
        "额定功率": {"千瓦","瓦"}, "额定电压": {"伏"}, "最大载荷": {"千克","公斤"},
        "容量": {"升","吨"},
        **dict.fromkeys(FEE_FIELDS, {"亿元","万元","元","%","％"}),
    }.get(spec.field, {"天","日","个工作日","工作日","自然日","个月","年"})
    if not units or not set(units) <= allowed or (spec.unit and spec.unit != units[-1]):
        return ""
    return value


def read_detail(question, hits, page_text):
    spec = _query(question)
    if not spec:
        return None
    try:
        pages = _pages(hits, page_text)
    except (OSError, LookupError, sqlite3.Error):
        pages = None
    if not pages:
        return Reading(spec.field, gap="片段和原页无法对应，请核对原件")
    found, uncertain, seen = {}, [], set()
    date_notes = []
    for loc in sentences(hits):
        h = hits[loc["n"]-1]
        key = h["source"], h["page"]
        identity = key, loc["start"], loc["end"]
        if identity in seen:
            continue
        seen.add(identity)
        text = loc["text"]
        prefix = _prefix(hits, key, loc["start"])
        value = _match(spec, text, prefix)
        if value is None:
            continue
        before = pages[key][:loc["start"]].rstrip(" \t")
        # Keep the entire adjacent qualification. A separate source or
        # any other wording must not silently qualify a different date.
        if spec.field.endswith("日期") and text.count(spec.field) == 1 and re.fullmatch(
                re.escape(spec.who) + "的?" + spec.field +
                r"以(?:签署|正式)(?:文本|文件|原件)为准(?:，(?:验收|付款|交付)日期(?:另行|单独)约定)?。", text):
            date_notes.append(loc)
            continue
        if ((spec.field in FEE_FIELDS or spec.field == "容量") and
                (_CORRECTION.search(pages[key]) or _RESTRICTION.search(pages[key]))):
            value = ""
        if (not value or (before and not before.endswith(("。","！","？","\n")))
                or _UNSAFE.search(text) or any(_CORRECTION.search(v["text"]) for v in hits
                    if (v["source"],v["page"]) == key)
                or not text.endswith("。")):
            uncertain.append(loc)
        else:
            found[identity] = (value,loc)
    if date_notes:
        anchor = next(iter(found.values()))[1] if len(found) == 1 else None
        if (not anchor or len(date_notes) != 1 or anchor["n"] != date_notes[0]["n"]
                or anchor["end"] != date_notes[0]["start"]):
            uncertain.extend(date_notes)
    if uncertain or len(found)>1:
        return Reading(spec.field, gap="相关原句有多处或带有限定，无法唯一确认"+spec.field,
                       locations=tuple(([loc for _,loc in found.values()] + uncertain)[:5]))
    if not found:
        if spec.field == "人数":
            return Reading(spec.field, gap="未找到明确对应所问对象的完整人数原句")
        if spec.field == "俗名" and any(re.search("俗称|俗名",h["text"]) for h in hits):
            return Reading(spec.field, gap="未找到同时明确对象和俗名关系的完整原句")
        if spec.field in FEE_FIELDS or spec.field == "容量" or (
                spec.field in _FIELDS.split("|") and any(spec.field in h["text"] for h in hits)):
            return Reading(spec.field, gap="未找到同时对应对象、期间与所问字段的完整原句")
        return None
    value, loc = next(iter(found.values()))
    label = f"{spec.who}的{spec.field}" if spec.field != "替代车型" else f"{spec.who}后来的替代车型"
    if spec.field in FEE_FIELDS or spec.field == "容量":
        # Preserve the original wording including bounds, billing period and separate charges.
        line = _LABEL.sub("", loc["text"][:-1], count=1)
    elif spec.field == "人数":
        line = spec.who + value
    elif spec.field == "全长":
        line = f"{spec.who}全长{value}"
    elif spec.field == "镇馆之宝" and "的化石" in question and "化石" in loc["text"]:
        line = f"{label}是{value}的化石"
    else:
        line = f"{label}是{value}"
    if date_notes:
        line += "，" + date_notes[0]["text"][:-1]
        return Reading(spec.field, answer=f"{line}[{loc['n']}]。", locations=(loc, *date_notes))
    return Reading(spec.field, answer=f"{line}[{loc['n']}]。", locations=(loc,))


def _norm(text):
    return re.sub(r"\s+", "", unicodedata.normalize("NFC", text)).translate(str.maketrans("（）", "()"))


def _retained(spec, value, claim):
    if spec.field == "人数":
        return claim == spec.who + value
    if spec.field in _FIELDS.split("|"):
        # A substring would equate 10元 with 110元 or 至少10元 with 10元.
        return value in re.findall(_VALUE,claim)
    if spec.field == "俗名":
        return claim == value or bool(re.search(r"(?:俗名|俗称)(?:为|是|叫|有|包括)?[：:]?"+re.escape(value)+"$", claim))
    return value in claim


def _warn(check, locs, reason):
    check.update(status="uncertain" if len(locs)>1 else "mismatch", target=True,
                 reason=reason+"。原编号保留，请核对", locations=locs[:4])


def check_targets(question, checks, hits, page_text):
    """Flag but never rewrite a completed reply or promote a candidate to support."""
    if not checks or not hits:
        return
    spec = _query(re.sub(r"^(?:根据原文|请告诉我|请查一下|根据材料)[，,]?", "", question))
    # Quantity review compares equivalent bounds (e.g. 至多 and 不超过).
    # Do not let literal matching pre-empt it for newly supported fields.
    if spec and spec.field in FEE_FIELDS:
        spec = None
    pages = None
    for c in checks:
        if c.get("coverage") or c["status"] in ("missing","invalid","insufficient","extracted") or not c["refs"]:
            continue
        claim = _norm(REF.sub("",c["claim"])).strip("。，. ")
        if _UNSAFE.search(claim) or re.search("并不|非|未|无权|除了|除非",claim):
            continue
        # A literal answer value, excluding the subject and relation repeated
        # from the question. Similarity alone never identifies an alternative.
        tail = re.search(r"(?:是|为|叫|包括|位于|由|被|[:：])([^，,。；、]{3,48})$",claim)
        term = re.sub(r"的化石$|取代$", "", tail[1]) if tail else claim
        if len(term)<3 and not spec:
            continue
        if pages is None:
            try:
                pages = _pages(hits,page_text)
            except (OSError, LookupError, sqlite3.Error):
                return
            if not pages:
                return
        candidates, related, seen = [], [], set()
        # Only compare opposite modal verbs when both the actor and the
        # entire action agree. "乙方不得" says nothing about 甲方.
        action = re.fullmatch(rf"({_NAME}{{2,20}}?)(?:可否|能否|是否可以|是否允许)({_NAME}{{2,20}})[？?]?",question)
        if action:
            who, verb = map(re.escape, action.groups())
            positive = rf"(?:{who})?(?:可(?:以)?|能(?:够)?|允许){verb}"
            negative = rf"(?:{who})?(?:不可(?:以)?|不能|不允许|不得|禁止){verb}"
            opposite = (negative if re.fullmatch(positive,claim) else
                        positive if re.fullmatch(negative,claim) else None)
            opposing = []
            if opposite:
                for loc in sentences(hits):
                    h = hits[loc["n"]-1]
                    before = pages[h["source"],h["page"]][:loc["start"]].rstrip(" \t")
                    if (loc["n"] in c["refs"] and loc["text"].startswith(action[1])
                            and (not before or before.endswith(("。","！","？","\n")))
                            and re.fullmatch(opposite+"。",loc["text"]) and not _CORRECTION.search(h["text"])):
                        opposing.append(loc)
                if opposing:
                    _warn(c,opposing,"同一对象和操作的允许或禁止条件可能相反")
                    continue
        for loc in sentences(hits):
            h = hits[loc["n"]-1]
            key = h["source"],h["page"]
            before = pages[key][:loc["start"]].rstrip(" \t")
            if (not loc["text"].endswith("。") or (before and not before.endswith(("。","！","？","\n")))
                    or _UNSAFE.search(loc["text"]) or _CORRECTION.search(h["text"])):
                continue
            if spec:
                val = _match(spec,loc["text"],_prefix(hits,key,loc["start"]))
                if val and spec.field == "容量" and ("吨" in val or _LABEL.match(loc["text"])):
                    continue  # New capacity forms also use semantic quantity review.
                if val:
                    related.append((loc,_norm(val)))
            if len(term)>=4 and term not in _norm(question) and term in _norm(loc["text"]):
                if (key,loc["start"]) not in seen:
                    candidates.append(loc)
                    seen.add((key,loc["start"]))
        if related and len(checks)==1:
            cited = [(loc,val) for loc,val in related if loc["n"] in c["refs"]]
            if not cited:
                _warn(c,[loc for loc,_ in related],"所问字段只在其他片段找到")
            elif len({val for _,val in related})>1:
                _warn(c,[loc for loc,_ in related],"同一字段有多个取值")
            elif not any(_retained(spec, val, claim)
                         or claim == _norm(loc["text"]).rstrip("。") for loc,val in cited):
                reason = "称谓或限定与原句不同" if spec.field=="俗名" else "取值、单位或限定未按原句保留"
                _warn(c,[loc for loc,_ in cited],reason)
            continue
        if candidates and not any(term in _norm(hits[n-1]["text"]) for n in c["refs"]):
            _warn(c,candidates,"所引片段未找到回答中的“"+term+"”，其他片段有相同文字")
