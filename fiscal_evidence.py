"""Read a single labelled monetary row from paired fiscal periods in PDF text."""
from datetime import date
import re
import sqlite3

from answer_review import Reading

_FIELD = "财报期间"
_QUERY = re.compile(
    r"(?:请问[，,]?)?\s*((?:19|20)\d{2})(?:财年|年)\s*"
    r"(全年|末三个月|最后三个月|前三个月|上半年|下半年|第[一二三四]季度)\s*的?\s*"
    r"([A-Za-z][A-Za-z ,&'-]{1,95}?)\s*(?:的金额|的数值)?(?:是|为)?多少百万美元[？?]?"
)
_TITLE = re.compile(r"\bstatements? of (?:operations|income|earnings)\b", re.I)
_PERIOD = re.compile(r"(three|twelve) months ended", re.I)
_DATE = re.compile(r"([a-zA-Z]+) (\d{1,2}),")
_YEAR = re.compile(r"(?:19|20)\d\d")
_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_CELL = re.compile(rf"(?:{_NUMBER}|\({_NUMBER}\)|-{_NUMBER})")


def _date(s):
    # English month names without relying on the process locale.
    m = _DATE.fullmatch(s)
    if not m:
        return None
    months = ("january february march april may june july august september "
              "october november december").split()
    if m[1].lower() in months:
        return months.index(m[1].lower()) + 1, int(m[2])


def _columns(header):
    """Accept repeated date/year pairs, or two shared dates above four years."""
    if len(header) not in (8, 10):
        return None
    shared = len(header) == 8
    periods = [header[0], header[2 if shared else 1]]
    if not all(_PERIOD.fullmatch(p) for p in periods) or periods[0] == periods[1]:
        return None
    if shared:
        dates = [_date(header[i]) for i in (1, 1, 3, 3)]
        years = header[4:]
    else:
        dates = [_date(d) for d in header[2::2]]
        years = header[3::2]
    if (not all(dates) or dates[:2] != dates[2:] or years[:2] != years[2:]
            or years[0] == years[1] or not all(_YEAR.fullmatch(y) for y in years)):
        return None
    try:
        for y, d in zip(years, dates):
            date(int(y), *d)
    except ValueError:
        return None
    return [(y, "全年" if periods[i//2].startswith("twelve") else "末三个月")
            for i, y in enumerate(years)]


def _row(text, label, year, period):
    """Return original row and header offsets. Skip neither gaps nor extra cells."""
    lines = [(m.start(), m.end(), " ".join(m[0].lower().split()))
             for m in re.finditer(r"[^\n]+", text) if m[0].strip()]
    cols = [i for i, (_, _, s) in enumerate(lines) if _PERIOD.fullmatch(s)]
    rows = [i for i, (_, _, s) in enumerate(lines) if s == label]
    if not cols or not rows:
        return None
    if len(cols) != 2 or len(rows) != 1 or rows[0] <= cols[-1]:
        raise ValueError
    start, i = cols[0], rows[0]
    head = text[:lines[start][0]].lower()
    if (not _TITLE.search(head) or not re.search(r"\(\s*in millions(?:,|\))", head)
            or re.search(r"\b(?:cad|aud|hkd|rmb|eur|canadian|australian|hong kong)\b", head)
            or re.search(r"\b(?:per share|shares|percent|ratio|margin rate)\b", label)):
        raise ValueError
    fields = [s for _, _, s in lines]
    options = [_columns(fields[start:start+n]) for n in (8, 10)]
    valid = [(n, v) for n, v in zip((8, 10), options) if v and (year, period) in v]
    if len(valid) != 1:
        raise ValueError
    # A second scale or period section invalidates the scope of the first header.
    width, columns = valid[0]
    between = fields[start+width:i]
    if between and re.match(r"[\d$]", between[0]):
        raise ValueError
    if any(re.search(r"months ended|in thousands|in billions|per share:|percentages", s) for s in between):
        raise ValueError
    values = []
    end = None
    for _, b, line in lines[i+1:]:
        if line == "$":
            continue
        cell = line.strip("$ ").strip()
        if not _CELL.fullmatch(cell):
            if re.match(r"[-–—$(\d]", line):
                raise ValueError
            break
        values.append(cell)
        end = b
    if len(values) != 4 or "$" not in text[:end]:
        raise ValueError
    value = values[columns.index((year, period))]
    if value.startswith("("):
        value = "-" + value[1:-1]
    return value, lines[i][0], end, lines[start+width-1][1]


def fiscal_reading(question, engine):
    """Bound exact lookup to a single indexed PDF, even if vector retrieval missed."""
    if len(question) > 200:
        return None
    q = _QUERY.fullmatch(question.strip())
    if not q:
        return None
    year, period, name = q.groups()
    period = period.replace("最后三个月", "末三个月")
    label = " ".join(name.lower().split())

    def gap():
        return Reading(_FIELD, gap="无法唯一核对财报中的指标、期间、单位和四列金额"), []

    try:
        docs = engine.list_documents()
        if not any(d["source"].lower().endswith(".pdf") for d in docs):
            return None
        if len(docs) != 1:
            return gap()
        source = docs[0]["source"]
        pages = engine.revision_pages(source)
        if not pages:
            return gap()
        matches = []
        for page, text in pages.items():
            if not _TITLE.search(text[:350]):
                continue
            result = _row(text, label, year, period)
            if result:
                matches.append((page, text, result))
    except (ValueError, OSError, sqlite3.Error):
        return gap()
    if len(matches) != 1:
        return gap()
    page, text, (value, row, end, header) = matches[0]
    if end > 3500:
        return gap()
    hit = dict(source=source, page=page, text=text[:end], char_start=0, char_end=end, score=0.)
    locations = tuple(dict(n=1, start=a, end=b, text=text[a:b]) for a, b in ((0, header), (row, end)))
    answer = f"{year}财年{period}，{name} 为 {value} 百万美元 [1]。"
    return Reading(_FIELD, answer=answer, locations=locations), [hit]
