"""Attach period labels to complete rows of quarter/year PDF tables for the prompt."""
import re
from decimal import Decimal

_PERIOD = {"first quarter": "第一季度", "second quarter": "第二季度",
           "third quarter": "第三季度", "fourth quarter": "第四季度", "full year": "全年"}
_YEAR = re.compile(r"(?:19|20)\d{2}")
_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_VALUE = re.compile(rf"(?:[$€£]\s*)?(?:-?{_NUMBER}%?|\({_NUMBER}\))")
_LABEL = re.compile(r"(.{2,140}?)\s*\.{3,}")


def delimited_rows(page):
    """Recognise year-only headers. Reject missing, duplicate or shifted cells."""
    years, delim = [], None
    for m in re.finditer(r"[^\r\n]+", page):
        line = m[0].strip(" ")
        sep = "|" if "|" in line else "\t" if "\t" in line else None
        if not sep or ("\t" in line and sep == "|"):
            years = []
            continue
        if sep == "|":
            line = line.removeprefix("|").removesuffix("|")
        fields = [s.strip() for s in line.split(sep)]
        cols = [s.removesuffix("年").strip() for s in fields[1:]]
        if re.fullmatch(r"指标|项目|年份|年度|名称|科目|metric|year|item|", fields[0], re.I):
            valid = 2 <= len(cols) <= 6 and all(map(_YEAR.fullmatch, cols)) and len(set(cols)) == len(cols)
            delim, years = sep, cols if valid else []
            continue
        if not years or sep != delim or len(cols) != len(years) or not fields[0]:
            years = []
            continue
        if all(re.fullmatch(r":?-{2,}:?", s) for s in fields):
            continue
        if not all(map(_VALUE.fullmatch, fields[1:])):
            years = []
            continue
        yield m.start(), m.end(), fields[0] + " | " + " | ".join(
            f"{y}年全年 = {v}" for y, v in zip(years, fields[1:]))


def period_rows(page):
    """Yield exact spans only for two groups with the same two distinct years."""
    yield from delimited_rows(page)
    lines = [(m.start(), m.end(), m[0].strip()) for m in re.finditer(r"[^\r\n]+", page) if m[0].strip()]
    for i in range(len(lines) - 6):
        periods = [v.casefold() for _, _, v in lines[i:i+2]]
        if "full year" not in periods or len(set(periods)) != 2 or not all(p in _PERIOD for p in periods):
            continue
        years = [v for _, _, v in lines[i+2:i+6]]
        if years[:2] != years[2:] or years[0] == years[1] or not all(map(_YEAR.fullmatch, years)):
            continue
        j = i + 6
        while j + 4 < len(lines):
            start, _, label = lines[j]
            if label.endswith(":") and len(label) <= 100:
                j += 1
                continue
            name = _LABEL.fullmatch(label)
            cells = [v for _, _, v in lines[j+1:j+5]]
            if not name or not all(map(_VALUE.fullmatch, cells)):
                break
            if j + 5 < len(lines) and _VALUE.fullmatch(lines[j+5][2]):
                break
            end = lines[j+4][1]
            values = [f"{year}年{_PERIOD[periods[k//2]]} = {val}" for k, (val, year) in enumerate(zip(cells, years))]
            yield start, start + len(page[start:end].rstrip()), name[1] + " | " + " | ".join(values)
            j += 5


def with_periods(engine, hits, question=""):
    """Expand a split table within one page and keep citation offsets exact."""
    years = set(re.findall(r"(?<!\d)(?:19|20)\d{2}(?!\d)", question))
    year = next(iter(years)) + "年" if len(years) == 1 else ""
    period = ""
    if year and not re.search(r"同期|相比|同比|环比|比较|分别|变化|增长|上年|去年|半年|月|前[一二三四]", question):
        quarters = re.findall(r"第?([一二三四1234])季|[qQ]([1-4])", question)
        if len(quarters) == 1 and "全年" not in question:
            n = "".join(quarters[0]).translate(str.maketrans("1234", "一二三四"))
            period = "第" + n + "季度"
        elif not quarters and not re.search(r"季|quarter|[qQ]\d", question, re.I):
            period = "全年"
    pages = {}
    result = []
    for hit in hits:
        text = hit["text"]
        start = hit.get("char_start")
        cells = []
        if start is not None and start >= 0 and hit.get("page") is not None and (
                ("..." in text and re.search(r"\d\s*\n", text)) or "|" in text or "\t" in text):
            key = (hit["source"], hit["page"])
            if key not in pages:
                page = engine.page_text(*key) or ""
                pages[key] = (page, sorted(period_rows(page)))
            page, rows = pages[key]
            if rows and page.startswith(text, start):
                if year and not hit.get("part_ids"):
                    # Stop at intervening prose or another table. Never cross a page.
                    first, last = rows[0][0], rows[-1][1]
                    adjacent = all(not page[left[1]:right[0]].strip() or
                                   page[left[1]:right[0]].strip().endswith(":")
                                   for left, right in zip(rows, rows[1:]))
                    if (adjacent and last - first <= 2000 and year in rows[0][2]
                            and any(start <= a and b <= start + len(text) for a, b, _ in rows)):
                        end = max(start + len(text), last)
                        start = min(start, first)
                        prefix = page[max(0, first - 360):first]
                        if re.search(r"(?:full year|\||\t).*?\b(?:19|20)\d{2}", prefix, re.I | re.S):
                            start = min(start, first - len(prefix))
                        text = page[start:end]
                        hit = dict(hit, char_start=start, char_end=end, text=text)
                end = start + len(text)
                for a, b, row in reversed(rows):
                    if a >= start and b <= end:
                        if period and not hit.get("part_ids"):
                            label, *values = row.split(" | ")
                            matching = [v for v in values if v.startswith(year + period)]
                            unit = ""
                            if len(matching) == 1:
                                row = label + " | " + matching[0]
                                if ("dollar amounts are in millions" in " ".join(page[max(a-1600,0):a].lower().split())
                                        and "earnings" in label.lower() and not re.search(r"\bper\b", label, re.I)
                                        and "%" not in row):
                                    row += "（单位为百万美元）"
                                    unit = "百万美元"
                            cells.append((label, year + period, matching[0].split(" = ")[1] if len(matching) == 1 else "", unit))
                        text = text[:a-start] + row + text[b-start:]
        result.append(dict(hit, prompt_text=text, cells=cells) if text != hit["text"] else hit)
    return result


def dollars(text):
    def expand(m):
        amount = Decimal(m[1].replace(",", "")) * (10 if m[2].lower() == "billion" else Decimal("0.01"))
        return f"{amount:f} 亿美元"
    return re.sub(rf"(?<![A-Za-z])\$\s*({_NUMBER})\s+(billion|million)\b",
                  expand, text, flags=re.I)


def lookup_cell(question, hits):
    """Direct answer only for a single named field. Never perform arithmetic."""
    q = question.casefold()
    if not re.search(r"多少|几元|数值", q) or re.search(r"与|和|以及|或|[，,、]|增长|占比|比率|总和|合计|换算|原因|为什么|预测|约为|差额|同比|环比|人民币|欧元|增速|增幅|下降|减少|差值", q):
        return "", ""
    cls = re.search(r"([a-z])\s*类|class\s*([a-z])\b", q)
    share = "每股" in q
    op = bool(re.search("经营利润|营业利润|operating earnings", q))
    net = bool(re.search("净利润|净收益|亏损", q))
    if op and net:
        return "", ""
    found = {}
    requested = False
    for i, hit in enumerate(hits, 1):
        for label, period, raw, unit in hit.get("cells", []):
            name = label.casefold().replace(" (loss)", "")
            if re.search("[一-鿿]", label):
                field = re.sub(r"[（(][^()（）]+[)）]$", "", name)
                rest = re.sub(r"请问|请给出|多少|几元|数值|全年|[的为是年？?\s]|\d{4}", "", q.replace(name, "").replace(field, ""))
                if len(field) < 2 or field not in q or rest:
                    continue
            elif share and net:
                if not re.search(r"^net (earnings|income|loss).*?\bper\b.*\bshare$", name):
                    continue
                if cls and "class " + "".join(cls.groups("")) + " " not in name:
                    continue
                if not cls and "class " in name:
                    continue
            elif op and not share:
                if name not in ("operating earnings", "operating income", "operating profit"):
                    continue
            elif net and not share and "股东" in q:
                if not re.fullmatch(r"net (earnings|income|loss) attributable to .*shareholders", name):
                    continue
            else:
                continue
            if not re.search("[一-鿿]", label):
                residual = re.sub(r"请问|请给出|多少|几元|数值|全年|[的为是年？?\s]|第?[一二三四]季度|"
                                  r"类|股票|股东|归属[于]?|每股|净利润|净收益|净?亏损|经营利润|营业利润|股|美元", "", q)
                if re.search("[一-鿿]", residual):
                    continue
            requested = True
            subject = re.sub(r"\boperating earnings\b|class\s*[a-z]", "", q)
            if any(w not in (hit["source"] + " " + hit["text"]).casefold()
                   for w in re.findall(r"[a-z][a-z0-9_-]{2,}", subject)):
                continue
            if not raw:
                continue
            if raw.startswith("$"):
                if not share and not unit and "earnings" in name:
                    return "", ""
                unit = unit or "美元"
                raw = raw[1:].strip()
            if raw.startswith("("):
                raw = "-" + raw[1:-1]
            if "亏损" in q and not raw.startswith("-"):
                return "", "所选期间的数值不支持亏损这一前提"
            key = (name, period, raw, unit)
            found.setdefault(key, f"{period}，{label} 为 {raw} {unit} [{i}]。")
    if len(found) > 1:
        return "", "检索到的表格中有多个不同结果，无法唯一确定数值"
    if requested and not found:
        return "", "没有找到对应对象和期间的表格数值"
    return next(iter(found.values()), ""), ""
