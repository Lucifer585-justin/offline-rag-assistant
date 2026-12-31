"""Conservative pre-generation checks for Chinese questions. No model calls."""
from __future__ import annotations

from dataclasses import dataclass
import re
import unicodedata

from bm25 import HAN
from scope_evidence import resolve_scope
from focused_evidence import focus, supported, mentions_subject


@dataclass(frozen=True)
class Decision:
    state: str
    reason: str
    detail: str = ""
    scope: str = ""
    extract: str = ""

    @property
    def blocked(self):
        return self.state in {"empty", "insufficient"}

    def answer(self):
        return f"找到了相关资料，但{self.detail}。请补充包含该信息的原文或缩小提问范围。"


def normalize(text):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).casefold()).strip()


def terms(text):
    # Preserve boundaries between scripts and across stop words.
    text = re.sub(r"多少|哪[个种里些]|什么|如何|怎么|请问|请给出|讲义|教材|课件|这份|材料|具体|分别|是否|有关|关于|的是|是", " ", text)
    return {
        text[m.start():m.start()+2] for m in re.finditer(rf"(?=[{HAN}]{{2}})", text)
    } | set(re.findall(r"[a-z0-9]+", text))


# A request for a particular value needs both a matching field and a plausible value.
# Do not apply literal-value tests to conceptual or calculation questions.
FEE_FIELDS = "佣金|手续费|申请费|电费|服务费|管理费|运费|仲裁费".split("|")
_FIELDS = (
    ("fee", "|".join(FEE_FIELDS), r"(?:[$¥€]\s*\d|\d[\d,.]*\s*(?:元|美元|人民币|%|dollars?))", "费用及计量单位"),
    ("wallet", "比特币.{0,6}地址|加密货币.{0,6}地址", r"(?:bc1[a-z0-9]{25,80}|[13][a-z0-9]{25,34})", "收款地址"),
    ("emission", "碳排放|排放上限", r"\d[\d,.]*\s*(?:吨|kg|tons?|tonnes?|tco2)", "排放数据"),
    ("email", "邮箱|邮件地址|电子邮件|e-?mail", r"[\w.+-]+@[\w.-]+\.[a-z]{2,}", "电子邮箱"),
    ("url", "网址|链接|网站地址|仓库地址|在线入口|预约入口|报名入口|url", r"https?://[^\s一-鿿]+|www\.[\w.-]+", "网址"),
    ("price", "价格|单价|售价|报价|采购价|多少钱|费用", r"(?:[¥$€]\s*\d|\d[\d,.]*\s*(?:万?元|人民币|美元|欧元))", "金额"),
    ("date", "日期|哪天|截止时间|几月几[日号]|截止到", r"\d{4}\s*[-年/.]\s*\d{1,2}|[一二三四五六七八九十\d]+月[一二三四五六七八九十\d]+[日号]", "日期"),
    ("identifier", "序列号|编号|工单号|料号|资产号|批次号|条码", r"(?:序列号|编号|工单号|料号|资产号|批次号|条码|s/n)\s*[:#为是-]*\s*[a-z0-9][a-z0-9_-]*", "明确编号"),
    ("count", "人数|多少人|多少[名位]?(?:学生|同学)|几名|几位同学", r"[零一二三四五六七八九十百千两\d]+\s*[人名位]|人数\s*[:为是]*\s*\d+", "人数"),
    ("version", "版本|哪一?版", r"(?:版本|版号|version|v)\s*[:为是]*\s*\d+|[a-z]+\s+\d+\.\d+", "版本号"),
    ("model", "型号", r"型号\s*[:为是]*\s*[a-z0-9-]+|[a-z]{2,}[- ]?\d{2,}[a-z0-9-]*|(?<![a-z0-9])[a-z]-\d{2,}[a-z0-9-]*", "型号"),
    ("duration", "耗时|运行时间|延迟|用时", r"\d\s*(?:[微毫纳]?秒|[munμ]?s\b|分钟|小时)", "时长"),
    ("power", "额定功率(?:是|为|有)?多少", r"\d\s*(?:千?瓦|k?w(?![a-z]))", "功率及单位"),
    ("ratio", "[一-鿿]{1,4}率(?:是|为|有)?(?:多少|几成)|百分比", r"\d\s*%|百分之[一-鿿\d]+|0\.\d+", "比例"),
)
_CONCEPT = re.compile(r"为什么|为何|怎么(?:算|计算|定义|表示)|如何(?:计算|定义|表示)|含义|概念|什么是|定义|公式|作用|格式|区别|原理|怎样(?:计算|求)")
# Concrete identifiers, e.g. X900, 12400F. Exclude ordinary unit expressions.
_MODEL = re.compile(r"(?<![a-z0-9])(?:[a-z]{2,}[-_]?\d+[a-z0-9]*|[a-z]-?\d{2,}[a-z]*|\d{3,}[a-z]+)(?![a-z0-9])")
_UNIT = re.compile(r"\d+(?:[kmgt]?i?b|[kmgt]?hz|ms|ns|us|s|[kmgt]|bit|bits)")
_YEAR = re.compile(r"(?<!\d)((?:19|20)\d{2})\s*年")
_ASK_VALUE = re.compile(r"多少|几[秒分天时人名位]|哪[一款种天里个版条]|什么|何时|多久|谁|请给|列出|提供|给出|告诉我|查询|在哪|求")


def _has_id(token, text):
    return bool(re.search(r"(?<![a-z0-9])" + r"\s*".join(map(re.escape, token)) + r"(?![a-z0-9])", text))


def assess(question, hits, enabled=True):
    if not hits:
        return Decision("empty", "no_hits")
    if not enabled:
        return Decision("disabled", "off")
    parts = hits[0].get("subquestions")
    if parts:
        for i, part in enumerate(parts, 1):
            subset = [h for h in hits if i in h.get("part_ids", [])]
            reason = _check_one(part, subset).detail if subset else "没有可用的资料片段"
            if reason:
                return Decision("insufficient", "part_missing", f"第 {i} 个子问题{reason}")
        return Decision("candidate", "parts_checked")
    return _check_one(question, hits)


def _check_one(question, hits):
    scoped = resolve_scope(question, hits)
    if scoped:
        if scoped.gap:
            return Decision("insufficient", "scope_gap", scoped.gap, scoped.kind)
        return Decision("candidate", "scope_match", scope=scoped.kind, extract=scoped.answer)
    q = normalize(question)
    chunks = [normalize(h["text"]) for h in hits]
    spec = focus(q)
    if spec:
        if len(hits) == 1 and hits[0].get("support") and supported(spec, hits[0]):
            return Decision("candidate", "local_field")
        if not mentions_subject(spec, chunks):
            return Decision("insufficient", "subject_missing", "没有找到问题指定的完整主体")
    concepts = bool(_CONCEPT.search(q))
    keys = terms(q)
    identifiers = {v for v in _MODEL.findall(q) if len(v) <= 40 and not _UNIT.fullmatch(v)}
    for token in sorted(identifiers):
        # Allow whitespace from PDF extraction without matching X90 inside X900.
        if not any(_has_id(token, t) for t in chunks):
            return Decision("insufficient", "identifier_missing", "没有找到问题中指定的型号或标识")
    if not concepts and (_ASK_VALUE.search(q) or len(q) <= 8):
        years = set(_YEAR.findall(q))
        if len(years) == 1:
            # A neighbouring report may describe exactly the same metric for another year.
            year = next(iter(years))
            matching = []
            for t in chunks:
                if identifiers and _YEAR.search(t):
                    # Keep a leading device ID with its year. Do not take the value
                    # from another device in the next sentence or a different year.
                    for clause in re.split(r"[。！？；;]", t):
                        models = {v for v in _MODEL.findall(clause) if not _UNIT.fullmatch(v)}
                        if (set(_YEAR.findall(clause)) == {year} and models <= identifiers
                                and all(_has_id(v, clause) for v in identifiers)):
                            matching.append(clause)
                elif _YEAR.search(t):
                    matching.extend(m[0] for m in re.finditer(
                        r"(?<!\d)" + year + r"\s*年.*?(?=" + _YEAR.pattern + r"|$)", t))
                elif re.search(r"(?<![\d.,])" + year + r"(?!\d)", t):
                    # English releases often print the year after a value, without 年.
                    matching.append(t)
            chunks = matching
            if not chunks and identifiers:
                return Decision("insufficient", "period_subject_missing", "未找到同一对象和年份的对应记录")
            if not chunks:
                return Decision("insufficient", "year_missing", "没有找到指定年份的资料")
        named = {v for v in keys if v.isascii() and v.isalpha() and len(v) >= 4}
        source_names = [normalize(h.get("source", "") + " " + " ".join(h.get("doc_terms", [])))
                        for h in hits if h.get("bilingual")]
        if named and not any(v in t for v in named for t in chunks + source_names) and max(h.get("score", 0) for h in hits) < .65:
            return Decision("insufficient", "term_missing", "未发现问题中指定的英文名称")
        for code, ask, value, label in _FIELDS:
            # Keep other rates (including 成功率) in a compound power question.
            target = q.replace("额定功率", "    ") if code == "ratio" else q
            match = re.search(ask, target)
            if not match:
                continue
            if code == "duration" and not re.search("多少|多久|几[秒分时]|多长", q):
                continue
            subject = terms(q[:match.start()] + " " + q[match.end():])
            metric = ""
            if code == "ratio" and "率" in match[0]:
                metric = match[0].split("率")[0][-1:] + "率"
                if metric == "利率" and any(h.get("bilingual") for h in hits):
                    subject = subject | {"per annum", "interest"}
            elif code == "power":
                metric = "额定功率"
            elif code == "duration":
                metric = match[0]
            elif code == "fee":
                metric = match[0]
            # Locality matters. An unrelated URL on the next slide is not evidence.
            if not any(_supports_value(t, value, subject, identifiers, metric) for t in chunks):
                return Decision("insufficient", "missing_" + code, "没有找到与问题对象对应的" + label)
    if len(keys) >= 3:
        matched = sum(any(w in t for t in chunks) for w in keys)
        coverage = matched / len(keys)
        score = max(h.get("score", 0) for h in hits)
        if (score < .50 and coverage < .5) or (score < .60 and coverage < .18):
            if any(h.get("bilingual") for h in hits):
                from cross_language import RULES
                cues = [p for trigger, _, p in RULES if trigger.search(q)]
                if cues and any(all(p.search(t) for p in cues) for t in chunks):
                    return Decision("candidate", "translated_field")
            return Decision("insufficient", "weak_overlap", "片段与问题关键内容的重合度过低")
    return Decision("candidate", "no_gap_detected")


def _supports_value(text, pattern, subject, identifiers, metric):
    for match in re.finditer(pattern, text):
        window = text[max(0, match.start()-90):match.end()+90]
        if metric and metric not in window:
            equivalents = {"佣金":"commission|brokerage", "手续费":"service fee|handling fee",
                           "申请费":"filing fee|application fee", "电费":"electricity cost|electricity bill",
                           "服务费":"service fee", "管理费":"management fee", "运费":"shipping|freight",
                           "仲裁费":"arbitration fee", "利率":"interest|per annum"}
            if metric not in equivalents or not re.search(equivalents[metric], window):
                continue
        if identifiers and not all(_has_id(v, window) for v in identifiers):
            continue
        if not subject or identifiers or any(w in window for w in subject):
            return True
    return False
