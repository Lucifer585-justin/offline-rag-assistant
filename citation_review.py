"""Conservative end-of-stream checks for a small set of single-fact questions.

A citation is only appended when the *entire* reply expresses the requested
relation and covers exactly the names in one complete, page-verified sentence.
The page lookup is an integrity check; it never contributes new evidence.
"""
from dataclasses import dataclass
import re

from answer_review import sentences

_SUBJECT = r"(?P<subject>[一-鿿]{2,22}?)"
_ALIAS = re.compile(_SUBJECT + r"(?:(?:又(?:叫做?|被称为|称为?|名)|也叫)(?:什么|啥)"
                    r"|有(?:哪些|什么)别名|的?别名(?:是|有)(?:什么|哪些))")
_ROLE = re.compile(_SUBJECT + r"的?(?P<field>负责人|承办单位|主办单位|牵头单位|主管部门)(?:是|有)(?:谁|什么|哪些|哪家|哪几位)")
_LANGUAGE = re.compile(_SUBJECT + r"称(?P<object>(?:他们)?自己的语言)为什么")
_NAME_LIST = r"(?P<names>[一-鿿]{2,18}(?:、[一-鿿]{2,18}){0,11})"
_ALIAS_LINK = r"(?:又名|又叫做?|又称为?|也叫|亦称|的?别名(?:是|为|有|包括)[：:]?)"
_SCIENCE = r'(?:（学名：[“"]?[a-zA-Z .-]{0,60}[”"]?）)?'
# Keep local names and taxonomy in the displayed quotation, outside the alias list.
_TAIL = (r"(?:，[一-鿿]{2,6}俗称[一-鿿]{2,12})?"
         r"(?:，是一种[一-鿿]{2,14}(?:，属于[一-鿿]{2,14})?|，为[一-鿿]{3,32}科的其中一个种)?")
_SPELLING = r"(?P<names>[^\W\d_]{2,30}(?: \([^\W\d_]{1,30}\))?(?: \[[^\W\d_]{1,25}\])?)"
_UNSAFE = re.compile(
    r"不|未|非|无效|未知|无关|无人|没有|否认|否定|禁止|反例|错误|有误|误称|勘误|更正|纠正|辟谣|作废|"
    r"草案|拟定|拟由|暂定|曾任|原任|旧称|旧名|曾用|旧版|传说|传闻|疑似|或许|可能|据说|争议|传言|"
    r"下列|见下|前文|后文|上文|下文|属实|失实|有假|有待|谣言|伪造|虚构|反驳|推翻|"
    r"仅|除外|例外|限于|截至|起效|生效|如果|条件|前提|假设|例如|示例|举例|假如|假定|假名|以此为准|"
    r"但|然而|实际|更名|改称|改为|改由|变更|撤销|调整|取消|离任|接任|卸任|接替|另有|另称|另名|"
    r"还叫|还称|又被称|也称|及其|以及|等人|等地|分别|还有|待定|待确认|任期|已经|目前|现任|现为|"
    r"原为|原名|曾经|原来|过去|后来|如今|现已|之前|之后|此前|自从|年起|年[度份]|以下说法|上述说法|以上说法|？|\?"
)
_OTHER_SUBJECT = re.compile(r"^(?:那|它|这|该|上述|前述|其中|哪些)|(?:以及|还是|或者|和|与|分别|所有|一个|什么|哪里|在|当时|之前|以后|期间|当地|现任|曾经|据说)")
_REF = re.compile(r"\[(\d{1,9})\]")


@dataclass(frozen=True)
class Relation:
    subject: str
    field: str
    link: str
    prefix: str = ""
    tail: str = ""
    names: str = _NAME_LIST

    def pattern(self, source):
        return re.compile(re.escape(self.subject) + (self.prefix if source else "") +
                          self.link + self.names + (self.tail + "。" if source else ""))


def _relation(question):
    q = re.sub(r"^请问[，,]?", "", question.strip()).rstrip("?？。")
    if m := _ALIAS.fullmatch(q):
        return Relation(m["subject"], "别名", _ALIAS_LINK, _SCIENCE + r"，?", _TAIL)
    if m := _ROLE.fullmatch(q):
        return Relation(m["subject"], m["field"], "的?" + m["field"] + r"(?:是|为|有|包括)[：:]?")
    if m := _LANGUAGE.fullmatch(q):
        return Relation(m["subject"], "语言自称", "称" + m["object"] + "为 *",
                        tail=r"(?:（小心勿与[一-鿿]{2,16}混淆）)?", names=_SPELLING)


def _comparison(field, reason, locations):
    return dict(relation=field, state="uncertain", reason=reason, locations=locations[:4])


def check_citation(question, answer, hits, page_text):
    """Return an audit for the original reply, or None outside the narrow grammar."""
    if not hits or not answer or len(answer) > 220 or "\n" in answer or "\r" in answer:
        return None
    rel = _relation(question)
    if not rel or _OTHER_SUBJECT.search(rel.subject) or _UNSAFE.search(rel.subject):
        return None
    body = answer.strip()
    # One existing trailing reference may be checked, never changed or supplemented.
    reply = re.fullmatch(r"([^。]+?) *。? *(\[\d{1,9}\])?。?", body) if body.count("。") <= 1 else None
    if not reply or _REF.search(reply[1]):
        return None
    match = rel.pattern(False).fullmatch(reply[1].rstrip())
    if not match or _UNSAFE.search(reply[1]):
        return None
    got = match["names"].split("、")
    if len(set(got)) != len(got):
        return None

    source = rel.pattern(True)
    relevant = [h for h in hits if rel.subject in h["text"]]
    candidates = [(loc, source.fullmatch(loc["text"])) for loc in sentences(hits)
                  if loc["text"].startswith(rel.subject)]
    valid = [(loc, m) for loc, m in candidates if m]
    if not valid:
        return _comparison(rel.field, "未找到同时明确主体和所问关系的完整原句", [])
    locations = [loc for loc, _ in valid]
    if len(valid) != 1 or len(relevant) != 1:
        return _comparison(rel.field, "存在多处相关材料，无法唯一确定出处", locations)
    loc, ref = valid[0]
    h = hits[loc["n"] - 1]
    t = h["text"]
    # Treat fragment boundaries, prompt annotations and stale page offsets as unsafe.
    if (not h.get("source") or h.get("page") is None or h.get("char_start") != 0
            or h.get("char_end") != len(t) or h.get("prompt_text")
            or page_text(h["source"], h["page"]) != t):
        return _comparison(rel.field, "片段没有完整覆盖可核对的原页", [])
    before, after = t[:loc["start"]], t[loc["end"]:]
    others = before + after
    related = (r"又名|又叫|又称|亦称|别名|也叫" if rel.field == "别名" else
               r"语言为|自称|本族语|母语" if rel.field == "语言自称" else rel.field)
    # A note about outsiders' name for a people need not qualify the name
    # they use for their language. Still reject corrections and competing names.
    context = t
    if rel.field == "语言自称":
        context = loc["text"] + "".join(s for s in re.split("。", others)
            if re.search(r"以上|上述|下述|以下|上文|下文|前文|后文|此[条说言事段]|说法|有误|错误|更正|纠正|否认|改称|仅限|除外|无效|作废|传言|语言为|称自己|称他们|称呼为|并非|相反|未必|真实|实际|谣言|失实|虚构|假设|反例|示例|草案|争议称呼", s)
            or match["names"].split()[0] in s)
    if (_UNSAFE.search(context) or (loc["start"] and not before.rstrip().endswith("。"))
            or re.search(related, others)):
        return _comparison(rel.field, "附近有其他称谓、职务或限定，请核对上下文", locations)

    expected = ref["names"].split("、")
    if len(set(expected)) != len(expected):
        return _comparison(rel.field, "原文存在重复项，请核对清单", locations)
    missing = [v for v in expected if v not in got]
    extra = [v for v in got if v not in expected]
    audit = dict(relation=rel.field, locations=locations, matched=[v for v in expected if v in got],
                 missing=missing, extra=extra, state="complete", reason="逐项与同一原句核对")
    if missing or extra:
        audit.update(state="different", reason="回答与原句列举的内容不完全一致")
    elif reply[2]:
        if reply[2] != f"[{loc['n']}]":
            audit.update(state="wrong_source", reason="现有编号与逐项核对的出处不一致")
    else:
        audit["append"] = f"[{loc['n']}]"
    return audit


def annotate(checks, audit):
    """Keep existing invalid-reference warnings and distinguish comparisons from support."""
    if not audit or len(checks) != 1:
        return
    c = checks[0]
    c["coverage"] = {k: audit[k] for k in ("state", "matched", "missing", "extra") if k in audit}
    c["relation"] = audit["relation"]
    c["locations"] = audit["locations"]
    c.pop("alternative", None)
    c.pop("partial", None)
    if c["status"] == "invalid":
        return
    c["reason"] = audit["reason"]
    if audit["state"] == "complete":
        c["status"] = "verified_list"
        if audit.get("append"):
            c["auto_cited"] = True
            c["reason"] = "已按唯一原句逐项核对并补充引用"
    elif audit["state"] == "uncertain":
        c["status"] = "uncertain" if c["refs"] else "missing"
    else:
        c["status"] = "mismatch"
