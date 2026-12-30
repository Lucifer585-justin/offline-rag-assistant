"""Extract a value only when the requested scope is explicit in the returned text."""
from dataclasses import dataclass
import re
import unicodedata


@dataclass(frozen=True)
class Scope:
    kind: str
    answer: str = ""
    gap: str = ""


_ROUTE = re.compile(
    r"(?P<name>[\w·-]{1,25}?(?:高速公路|高速|铁路|公路|地铁|大桥|隧道|道路|线路|线)"
    r"(?:[一-鿿]{1,10}段)?)的?(?:全线|整条线路)?(?:总长度|全长|总长|长度|有多长|有多远|长)"
    r"(?:为|是|有)?(?:多少|几)?(?:公里|千米|米|km)?", re.I)
_REGION = re.compile(
    r"(?P<name>[一-鿿]{2,14}?)在(?P<place>[一-鿿]{2,10}?)"
    r"(?:一般|通常|多)?(?:被|又|也)?(?:称作|叫做|称为|叫作|叫|称)(?:什么|啥)(?:名字|名称)?")
# “在…称为” can be temporal, linguistic or domain-specific. Only apply a
# location constraint to plausible geographic qualifiers.
_NON_PLACE = re.compile(
    r"过去|以前|从前|此前|古代|古时|古时候|古籍|历史|当时|旧时|早期|近代|现代|如今|现在|"
    r"目前|后来|最初|原来|年代|世纪|时期|时代|年间|之后|之前|期间|朝代|"
    r"界|领域|行业|学术|书中|文中|口语|民间|语言|方言|语中|文里|国内外|[朝代时年]$")

_ID = r"[A-Za-z]{1,8}[-_]?\d{2,8}[A-Za-z0-9]{0,6}"
_YEAR = r"(?:19|20)\d{2}年"
_FIELD = r"采购价格|采购价|销售价格|售价|报价|单价|价格"
_PRICE = re.compile(
    rf"(?:(?P<first>{_YEAR})的?)?(?:设备|控制器|产品|型号)?(?P<device>{_ID})(?:型)?"
    rf"(?:在|于)?(?P<last>{_YEAR})?的?(?P<field>{_FIELD})(?:是|为)?(?:多少|几)(?:钱|元)?")
_SENTENCE = re.compile(r"[。!?；;\n]|(?<!\d)\.|\.(?!\d)")
_UNCERTAIN = re.compile(r"并非|不是|不再|未确认|未经|不详|未核实|错误|有误|误称|误传|误写|更正|作废|存疑|谣传|假设|据说|可能|预计|计划|拟建|暂定|尚未|不正确|并不|并未")
_DISTANCE = r"(\d+(?:\.\d+)?(?:公里|千米|米|km))"
_END = r"(?=$|[,、(])"


def _compact(s):
    return re.sub(r"[^\S\n]+", "", unicodedata.normalize("NFKC", s)).strip()


def _lengths(name, text):
    # Do not match a suffix of a longer name or sum partial lengths.
    suffix = "(?:公路)?" if name.endswith("高速") else ""
    pattern = re.compile(r"(?:^|,)" + re.escape(name) + suffix +
                         r"的?,?(?:全线)?(?:总长度|总长|全长|长度|长)(?:为|是|达|:)?"
                         + _DISTANCE + _END, re.I)
    if not re.search("截至|改建前|原为|原有|改造前|原计划|其中|现有", text.split(name, 1)[0]):
        yield from pattern.findall(text)


def _line_reference(name, text):
    # A generic subject can refer back to an opening definition within one paragraph.
    # A route change, a segment, or a second length closes this narrow exception.
    if text.startswith((name + "是", name + "位于", name + "起自")):
        m = re.search(r"。(?:线路|该线|全线)全长(?:为)?" + _DISTANCE + _END, text, re.I)
        if m:
            intro = text[:m.start()].split("。")
            if (len(intro) <= 2 and not re.search(r"段|支线|主线|全长|公里", text[:m.start()])
                    and (len(intro) == 1 or re.match(r"^(?:铁路|线路|全线|该线)(?:从|起|始|自)", intro[1]))):
                yield m[1]


def _names(name, place, text):
    # A list of regional names can share a single head, never a new sentence.
    if not re.match(re.escape(name) + r"(?=,|在|于|又称|俗称|亦称)", text):
        return
    prefix = re.escape(place) + ("" if place.endswith("地区") else "(?:地区)?")
    label = re.compile(r"(?:在|于)?" + prefix +
                       r"(?:一般|通常|多)?(?:又|也|被)?(?:称为|称作|叫做|叫作|称|叫)"
                       r"[「“]?([一-鿿]{1,12}(?:、[一-鿿]{1,12}){0,4})[」”]?(?:\([^)]*\))?")
    for item in text[len(name):].strip(",").split(","):
        found = label.fullmatch(item)
        if found:
            if not re.search("不详|未知|没有|有人|一种|之一|或者|等$|为首|的是", found[1]):
                yield found[1]
        elif not re.fullmatch(
                r"(?:也叫|或简称|简称|(?:亦|又|俗|别)称为?|(?:在|于)[一-鿿]{2,10}?(?:多|也|又)?称为?|"
                r"[一-鿿]{2,8}地区称为?)[一-鿿]{1,12}(?:、[一-鿿]{1,12}){0,4}(?:\([一-鿿]{1,12}\))?", item):
            break


def _prices(device, year, field, text):
    # Bind a device to a year, then each price to its own label. A comma can
    # continue a record but a new device or year resets the applicable fields.
    labels = {"采购价": "采购价格", "销售价格": "售价"}
    target = labels.get(field, field)
    quantity = re.compile(rf"({_FIELD})(?:是|为|:)?([0-9]+(?:\.[0-9]+)?元)")
    active = same_device = False
    record = re.compile(rf"(?:(?P<first>{_YEAR})的?)?(?:设备|控制器|产品|型号)?"
                        rf"(?P<id>{_ID})型?(?:在|于)?(?P<last>{_YEAR})?的?")
    for part in text.split(","):
        m = record.match(part)
        if m:
            years = [v for v in (m["first"], m["last"]) if v]
            same_device = m["id"].casefold() == device.casefold()
            active = same_device and years == [year]
            part = part[m.end():]
        elif same_device and (period := re.match(rf"在?({_YEAR})的?", part)):
            active = period[1] == year
            part = part[period.end():]
        price = quantity.fullmatch(part)
        if not price:
            active = same_device = False
        elif active and labels.get(price[1], price[1]) == target:
            yield price[2]


def resolve_scope(question, hits):
    """None means outside these supported query forms. A gap must block generation."""
    q = re.sub(r"^(?:请问|请告诉我|请查询)[,，]?", "", _compact(question)).rstrip("?。")
    route, region, price = (pattern.fullmatch(q) for pattern in (_ROUTE, _REGION, _PRICE))
    if route:
        name = route["name"]
        kind = "length"
        prefix = name + "全长为"
        gap = "未找到该路段的明确长度" if name.endswith("段") else "未找到所问线路的明确总长，不能用局部里程代替"
    elif region:
        name, place = region["name"], region["place"]
        if _NON_PLACE.search(place) or place.endswith(("中", "里", "上")):
            return None
        kind = "region"
        prefix = f"{name}在{place}称为"
        gap = "未找到该对象在指定地区的明确称谓"
    elif price and bool(price["first"]) != bool(price["last"]):
        device, year, field = price["device"], price["first"] or price["last"], price["field"]
        kind = "price"
        prefix = f"{device} 在{year}的{field}为"
        gap = "未找到型号、年份和价格类别同时对应的金额"
    else:
        return None

    values = {}
    for i, hit in enumerate(hits, 1):
        text = _compact(hit["text"])
        for sentence in _SENTENCE.split(text):
            if not sentence or _UNCERTAIN.search(sentence):
                continue
            if route:
                candidates = _lengths(name, sentence)
            elif region:
                candidates = _names(name, place, sentence)
            else:
                candidates = _prices(device, year, field, sentence)
            for value in candidates:
                values.setdefault(value, i)
        if route:
            for paragraph in text.splitlines():
                if not _UNCERTAIN.search(paragraph):
                    for value in _line_reference(name, paragraph):
                        values.setdefault(value, i)
    if not values:
        return Scope(kind, gap=gap)
    if len(values) != 1:
        return Scope(kind, gap="相同条件下出现多个不同结果，无法确定唯一答案")
    value, i = next(iter(values.items()))
    return Scope(kind, answer=f"{prefix}{value} [{i}]。")

