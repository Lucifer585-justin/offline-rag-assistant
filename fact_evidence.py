"""Limited citation-backed biographical and award excerpts."""
import re

from answer_review import Reading, sentences

_NATIVE = re.compile(r"(?P<person>[一-鿿·]{2,12})(?:是(?:什么地方|哪里|哪儿)人|的?籍贯(?:是|为)(?:哪里|什么))")
_PRIZE = re.compile(r"(?P<title>《[^《》\n]{1,28}》)(?:一书)?(?:曾)?(?:获得|荣获|获)(?:了)?第几届(?P<prize>[一-鿿]{2,16}奖)")
_DOUBT = re.compile(r"非|不|无|未|误|传言|据说|可能|争议|取消|提名|入围|候选|否认|弃权|作废")


_AREA = re.compile(
    r"^(?:北京|天津|上海|重庆|河北|山西|辽宁|吉林|黑龙江|江苏|浙江|安徽|福建|江西|山东|河南|湖北|湖南|"
    r"广东|海南|四川|贵州|云南|陕西|甘肃|青海|内蒙古|广西|西藏|宁夏|新疆|台湾|香港|澳门)|[省市县区州郡府镇乡]$")


def _native(person, hits):
    # In a short biography, allow explicit courtesy names between head and origin.
    line = re.compile(re.escape(person) + r"(?:[（(][）)])?[，,]"
                      r"(?:(?:字|号|谱名|本名|原名)[一-鿿]{1,8}[，,]){0,3}"
                      r"(?:籍贯(?:为|是)?)?(?P<place>[一-鿿]{2,12})人"
                      r"(?:[，,][^。]{1,35})?。")
    values = {}
    for loc in sentences(hits):
        text = loc["text"]
        match = line.fullmatch(text)
        if not match or _DOUBT.search(text):
            continue
        place = match["place"]
        if not _AREA.search(place) or re.search("生于|出生|移居|居住|现居|祖籍|工作|毕业|曾任|担任|著名|诗|作家|职业|创始|创办|负责|领导|代理|代表|艺人|演员|音乐|主持|商人|发起|发言|第一|合伙|籍贯|本地|外地|是|国籍", place):
            continue
        values.setdefault(place, loc)
    if len(values) > 1:
        return Reading("籍贯", gap="同名人物的籍贯记录不一致", locations=tuple(values.values()))
    if values:
        place, loc = next(iter(values.items()))
        return Reading("籍贯", answer=f"{person}是{place}人[{loc['n']}]。", locations=(loc,))


def _book(title, prize, hits):
    # A pronoun can only reference an opening definition on the same covered page.
    event = re.compile(r"(?:\d{4}年[，,])?(" + re.escape(title) +
                       r"|本书|该书)(?:一书)?(?:以全票通过[，,])?(?:荣获|获得|获)(?:了)?"
                       r"(第[一二三四五六七八九十百零\d]{1,5}届)" + re.escape(prize) + r"。")
    lines = list(sentences(hits))
    values = {}
    for loc in lines:
        m = event.fullmatch(loc["text"])
        if not m or _DOUBT.search(loc["text"]):
            continue
        locations = [loc]
        if m[1] != title:
            h = hits[loc["n"]-1]
            same = {i for i, item in enumerate(hits, 1)
                    if (h.get("source"), h.get("page")) == (item.get("source"), item.get("page"))}
            opening = next((s for s in lines if s["n"] in same and s["start"] == 0
                            and re.match(re.escape(title) + r"[，,]?(?:是|为).{1,45}(?:小说|著作|作品|图书)", s["text"])), None)
            if not opening or not h.get("source"):
                continue
            end = 0
            for i in sorted(same, key=lambda j: hits[j-1].get("char_start", -1)):
                part = hits[i-1]
                start, stop = part.get("char_start", -1), part.get("char_end", -1)
                if 0 <= start <= end and stop - start == len(part["text"]):
                    end = max(end, stop)
            if end < loc["end"] or any(
                    s["n"] in same and 0 < s["start"] < loc["start"] and
                    re.match(r"《[^》]+》(?:一书|[，,]?(?:是|为).{0,45}(?:小说|作品|著作|图书))", s["text"])
                    and not s["text"].startswith(title)
                    for s in lines):
                continue
            locations.append(opening)
        values.setdefault(m[2], locations)
    if len(values) > 1:
        return Reading("获奖届次", gap="同一作品出现不同获奖届次",
                       locations=tuple(v[0] for v in values.values()))
    if values:
        lines = next(iter(values.values()))
        loc = lines[0]
        answer = loc["text"][:-1] + f"[{loc['n']}]"
        if len(lines) > 1:
            pronoun = re.search("本书|该书", loc["text"])[0]
            answer += f"（“{pronoun}”指同页开头的{title}[{lines[1]['n']}]）"
        return Reading("获奖届次", answer=answer + "。", locations=tuple(lines))


def read_fact(question, hits):
    q = re.sub(r"^请问[，,]?", "", question.strip()).rstrip("？?。")
    if m := _NATIVE.fullmatch(q):
        return _native(m["person"], hits)
    if m := _PRIZE.fullmatch(q):
        return _book(m["title"], m["prize"], hits)
