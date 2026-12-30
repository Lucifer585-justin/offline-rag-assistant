"""Narrow extractive paths for named sales rights and explicit licence grants."""
import re

_SALE = re.compile(
    r"(?<![\w-])(?P<holder>[A-Z][\w-]*) shall have the exclusive right to "
    r"(?:market and )?sell (?P<product>[^.;]{1,85}?) to (?P<scope>.{2,300}?)"
    r"(?=\s+\d+\.\d+\.\d+\s|(?<!\b[A-Z])\.(?:\s|$)|$)")
_GRANT = re.compile(
    r"(?:^|[.;]\s+|License )(?P<condition>Upon [^,.;]{2,95}, )?"
    r"(?:[Tt]he )?(?P<giver>[A-Z][\w-]*(?: [A-Z][\w-]*){0,4}) grants (?:the )?"
    r"(?P<user>[A-Z][\w-]*(?: [A-Z][\w-]*){0,4}) an? "
    r"(?P<exclusive>non[- ]exclusive|exclusive),? (?P<revocable>irrevocable|revocable) "
    r"right to use (?P<scope>[^.;]{2,480})\.")


def _sales(question, texts):
    rows = {}
    for n, text in enumerate(texts, 1):
        for m in _SALE.finditer(text):
            name, product, target = m.group("holder", "product", "scope")
            if not re.search(r"(?<![a-z0-9_-])"+re.escape(name)+r"(?![a-z0-9_-])", question, re.I):
                continue
            if product.casefold() not in question.casefold() or m.end() == len(text):
                continue
            region = re.fullmatch(r"entities whose corporate headquarters are physically located outside (?:the )?(.+)", target)
            if region:
                place = region[1].replace("United States", "美国").replace(" and its territories", "及其领土")
                target = f"公司总部实际位于{place}以外的实体（{target}）"
            rows.setdefault((name, product, target), n)
    if len({key[:2] for key in rows}) != 1:
        return ""
    return "\n".join(f"{name} 对 {product} 的独家销售对象包括 {scope} [{n}]。"
                     for (name, product, scope), n in rows.items())


def extract_rights(question, hits):
    if not hits or len({h["source"] for h in hits}) != 1:
        return ""
    texts = [" ".join(h["text"].split()) for h in hits]
    if re.search(r"费用|违约|金额|期限|赔偿|是否可以修改|终止|多少钱|时间|日期|何时", question):
        return ""
    if any(x.lower() not in " ".join(texts).lower() for x in re.findall(r"[a-zA-Z][a-zA-Z0-9_-]+", question)):
        return ""
    if re.search(r"独家销售对象|独家销售给|独家销售范围", question):
        return _sales(question, texts)
    if not ("广告" in question and re.search("使用|授权", question)
            and re.search("独家|排他|撤销", question)):
        return ""
    rows = {}
    for n, text in enumerate(texts, 1):
        for m in _GRANT.finditer(text):
            if "advertising material" not in m["scope"].lower():
                continue
            exclusive = "独家" if m["exclusive"] == "exclusive" else "非独家"
            revoke = "可撤销" if m["revocable"] == "revocable" else "不可撤销"
            condition = (m["condition"] or "").strip(", ")
            prefix = f"生效条件为 “{condition}” [{n}]。\n" if condition else ""
            answer = (f"条款中由 {m['giver']} 授权 {m['user']} 使用广告材料，"
                      f"授权为{exclusive}、{revoke}。")
            rows.setdefault(m[0].strip(), (answer, prefix, m["scope"], n))
    if len(rows) != 1:
        return ""
    answer, prefix, scope, n = next(iter(rows.values()))
    return (f"{answer[:-1]} [{n}]。\n" + prefix +
            f"使用范围原文为 “{scope}” [{n}]。")
