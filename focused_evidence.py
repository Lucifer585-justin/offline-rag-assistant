"""Narrow subject checks for single Chinese questions. Never infer a value from a filename."""
from pathlib import Path
import re
import unicodedata


# The question must end with the requested field. Extra constraints disqualify the shortcut.
_FIELDS = (
    ("author", r"的?(?:作者|著者|原作者)(?:是|为)?谁|是由?谁写的", r"作者[为是：: ]*[\u4e00-\u9fff]{2,8}|[\u4e00-\u9fff]{2,8}(?:所作|所著|创作)"),
    ("serial", r"(?:在|于)?(?:什么时期|什么时候|何时|哪年)连载(?:的)?", r"(?:\d{4}年)[^。！？；]{0,48}连载|连载[^。！？；]{0,20}\d{4}年"),
    ("reading", r"(?:小时候|幼年|少时|年少时)(?:爱|喜欢|喜爱)(?:阅读|看|读)什么书", r"(?:少好|幼喜|自幼(?:爱读|喜读)|(?:幼年|小时候|少时)(?:喜欢|爱|喜爱)(?:阅读|看|读))[\u4e00-\u9fff]{1,10}"),
    ("family", r"的?(?:家境|家庭经济状况|家庭条件)(?:如何|怎么样|怎样)", r"家(?:境|庭经济状况)?(?:十分|很|较|颇为)?(?:贫|富|清贫|殷实|优渥|困顿|小康|困难|一般)"),
    ("lead", r"的?(?:负责人|项目经理)(?:是|为)?谁", r"(?:负责人|项目经理)[为是：: ]+[\u4e00-\u9fff]{2,8}"),
)
_PATTERNS = [(name, re.compile(r"(?:请问)?《?([一-鿿]{2,20}?)》?(?:" + query + r")[？?。]?$"),
              re.compile(cue)) for name, query, cue in _FIELDS]


def focus(query):
    q = unicodedata.normalize("NFKC", query).strip()
    for name, pattern, cue in _PATTERNS:
        match = pattern.fullmatch(q)
        if match and match[1] not in {"本书", "这本书", "这部作品", "该小说", "这个项目", "该项目", "这个人", "这篇文章"}:
            return name, match[1], cue
    return None


def title_match(spec, row):
    if not spec or spec[0] not in ("author", "serial"):
        return False
    if row.get("char_start") != 0 or row.get("page", 0) != 0:
        return False
    path = Path(row.get("source", ""))
    if path.suffix.lower() not in (".txt", ".md", ".markdown"):
        return False
    return path.stem.strip("《》") == spec[1]


def supported(spec, row):
    """Require a local field cue in a paragraph headed by the exact subject."""
    if not spec:
        return False
    _, subject, cue = spec
    text = row["text"].lstrip("# \t\n")[:150]
    from_title = title_match(spec, row) and text.startswith(("是", "由", "作者", "本书", "本作"))
    if not from_title and not re.match(r"《?" + re.escape(subject) + r"(?:》|[，,、（(：:。 \n]|是|由|的|字|生于)", text):
        return False
    # Avoid borrowing a fact from a sequel, a quoted work or a relative.
    local = re.split(r"\n|外传|续集|其父|其母|其子|另一|《", text.lstrip("《"), maxsplit=1)[0]
    if re.search(r"并非|不是|并不|不详|未载|未提及|不明|未知|没有|并未|非由", local):
        return False
    return bool(cue.search(local))


def single_supported(spec, row, score, next_score, bm, best_bm, threshold, margin):
    # Only recover an already above-threshold, uniquely leading result.
    return (score >= threshold and score - next_score >= max(.08, margin)
            and bm > 0 and bm >= best_bm and supported(spec, row))


def title_candidate(spec, rows):
    """Accept only an unambiguous text-file title with an explicit matching field."""
    if not spec or spec[0] not in ("author", "serial"):
        return None
    matches = [i for i, row in enumerate(rows) if title_match(spec, row)]
    if len(matches) == 1 and supported(spec, rows[matches[0]]):
        return matches[0]
    return None


def explicit_author(spec, row):
    """Identify a single author only in a conventional byline at the start of a named work."""
    if not title_match(spec, row) or spec[0] != "author" or not supported(spec, row):
        return ""
    text = row["text"].strip()
    match = re.match(r"(?:是由?|由)([一-鿿]{2,6})所(?:作|著)的(?:长篇|短篇|中篇|时代|历史|科幻|武侠|推理)?小说", text)
    if not match or re.search("和|与|及|而|或|共同|合著|据说|并非|争议|存疑|可能|不是|作家|作者|先生|女士|著名", text[:100]):
        return ""
    return match[1]

def mentions_subject(spec, chunks):
    """A two-character name can itself be the prefix of a different name."""
    name, subject, _ = spec
    if name in ("reading", "family"):
        pattern = re.compile(re.escape(subject) + r"(?=$|[^一-鿿]|字|是|为|家境|小时候|幼年|少时|的|生于|自幼)")
        return any(pattern.search(t) for t in chunks)
    return any(subject in t for t in chunks)
