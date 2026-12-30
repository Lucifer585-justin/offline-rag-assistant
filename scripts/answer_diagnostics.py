"""Independent failure labels. Never overwrite the legacy score."""
from decimal import Decimal
import re
import unicodedata

_UNITS = {"公里": ("m", 1000), "千米": ("m", 1000), "米": ("m", 1),
          "千克": ("g", 1000), "公斤": ("g", 1000), "克": ("g", 1),
          "万元": ("CNY", 10000), "元": ("CNY", 1)}
_NUM = re.compile(r"(?<![\d.,+-])([+-]?\d+(?:\.\d+)?)(公里|千米|米|千克|公斤|克|万元|元)(?!每|/|²|2|³|3|秒|厘|里|制)")
_TERMS = {"又称": "又名", "亦称": "又名", "也叫": "又名", "制造": "制作", "日历天": "自然日"}


def comparable(t, aliases=False):
    t = unicodedata.normalize("NFKC", t).casefold()
    t = re.sub(r"\[\d+(?:[,、]\s*\d+)*\]", "", t)
    t = re.sub(r"\s+", "", t).strip("。!?;，,")
    if aliases:
        for word, common in _TERMS.items():
            t = t.replace(word, common)
        def quantity(m):
            unit, factor = _UNITS[m[2]]
            value = (Decimal(m[1]) * factor).normalize()
            return f"<{value:f}:{unit}>"
        t = _NUM.sub(quantity, t)
    return t


def boundary_review(item, row, pages):
    """Flag a cited full clause clipped by the fixed anchor. Never award points."""
    if row["negative"] or row["anchored"] or row["refusal"] or not row["ok"]:
        return False
    for ev in item["evidence"]:
        key = (ev["source"], ev["page"])
        page = pages[key]
        value = row["expected"]
        if not value or page.count(value) != 1:
            continue
        pos = page.index(value)
        left = max(page.rfind(c, 0, pos) for c in "。！？；，\n") + 1
        right = re.search(r"[。！？；，\n]", page[pos+len(value):])
        end = pos + len(value) + (right.start() if right else len(page[pos+len(value):]))
        if pos-left < 2 or page[left:pos] not in item["q"]:
            continue
        for i, s in enumerate(row["sources"], 1):
            if ((s["source"], s["page"]) == key and f"[{i}]" in row["answer"]
                    and 0 <= s["start"] <= left < end <= s["end"] <= len(page)
                    and ev["anchor"] not in page[s["start"]:s["end"]]):
                return True
    return False


def diagnose(row):
    if row["negative"]:
        return ["correct_refusal" if row["refusal"] else "false_answer"]
    issues = []
    if not row["anchored"]:
        issues.append("anchor_absent")
    if row["refusal"]:
        return issues + ["false_refusal"]
    refs = [int(v) for ref in re.findall(r"\[(\d{1,9}(?:\s*[,、，]\s*\d{1,9})*)\]", row["answer"])
            for v in re.split(r"[,、，]", ref)]
    if not refs:
        issues.append("missing_ref")
    elif any(n < 1 or n > len(row["sources"]) for n in refs):
        issues.append("invalid_ref")
    elif row["anchored"] and not row["cited"]:
        issues.append("check_target")
    if not row["ok"]:
        def matches(aliases):
            k = comparable(row["expected"], aliases)
            return k and k in comparable(row["answer"], aliases)
        if row.get("normalized_ok") or matches(False):
            issues.append("format_review")
        elif ("·" in row["expected"] and "," in comparable(row["expected"])
              and comparable(row["expected"]).replace(",", "、") in comparable(row["answer"]).replace(",", "、")):
            issues.append("list_punctuation_review")
        elif matches(True):
            issues.append("equivalence_review")
        else:
            issues.append("check_answer")
    return issues
