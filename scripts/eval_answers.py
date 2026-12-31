"""End-to-end evaluation via isolated Flask sessions. No personal database is used."""
import argparse
import base64
from dataclasses import replace
from html import escape
import json
from pathlib import Path
import re
import tempfile
import time
from unittest.mock import patch

from eval_public import EVAL, Config, materials, load_set
from evidence_eval import canonical, corpus_id
from app import create_app


def ask(app, item, *, resource_mode=None):
    body = {"message": item["q"], "rerank": False}
    if resource_mode is not None:
        body["resource_mode"] = resource_mode
    started = time.perf_counter()
    response = app.test_client().post("/api/chat", json=body)
    answer = response.get_data(as_text=True)
    if response.status_code != 200 or "[后端错误]" in answer or not answer.strip():
        raise RuntimeError(f"{item['id']} 请求失败，停止评测")
    refs = json.loads(base64.b64decode(response.headers["X-Sources"]))
    ctx = json.loads(response.headers["X-Ctx"])
    if resource_mode and ctx.get("resources", {}).get("mode", resource_mode) != resource_mode:
        raise RuntimeError("上下文模式与请求不一致")
    return dict(id=item["id"], question=item["q"], answer=answer,
                sources=[{k: r[k] for k in ("source", "page", "start", "end")} for r in refs],
                resources=ctx.get("resources"), state=response.headers["X-Evidence"], table=ctx.get("table_answer", False),
                ms=round(1000 * (time.perf_counter() - started)))


def score(item, row, key, pages):
    if (row["id"], row["question"]) != (item["id"], item["q"]):
        raise ValueError("答案与当前题目或顺序不符")
    text = canonical(row["answer"]).replace(",", "").replace("*", "")
    refused = (row["state"] in {"insufficient", "empty"} or
               text.rstrip("。.") == "知识库中未找到相关内容")
    if item["expect"] == "miss":
        return dict(row, ok=refused, anchored=False, cited=False, expected="应拒答", negative=True)
    if not key or not key["patterns"]:
        raise ValueError("缺少答案规则 " + item["id"])
    ok = not refused and all(re.search(p, text) for p in key["patterns"])
    cited = {int(i) for i in re.findall(r"\[(\d+)\]", text)}
    anchors = []
    for ev in item["evidence"]:
        pair = ev["source"], ev["page"]
        page = pages[pair]
        anchors.append({i for i, s in enumerate(row["sources"], 1)
                        if (s["source"], s["page"]) == pair and 0 <= s["start"] < s["end"] <= len(page)
                        and canonical(ev["anchor"]) in canonical(page[s["start"]:s["end"]])})
    return dict(row, ok=ok, anchored=all(anchors), cited=all(a & cited for a in anchors),
                expected=key["title"], negative=False)


def summary(records):
    pos = [r for r in records if not r["negative"]]
    neg = [r for r in records if r["negative"]]
    return dict(positive=len(pos), negative=len(neg), passed=sum(r["ok"] for r in pos),
                supported=sum(r["ok"] and r["anchored"] for r in pos),
                cited=sum(r["ok"] and r["cited"] for r in pos),
                refused=sum(r["ok"] for r in neg))


def panel(row, name):
    refs = "　".join(f"[{i}] {r['source']} p.{r['page']} · {r['start']}–{r['end']}"
                    for i, r in enumerate(row["sources"], 1))
    state = "通过" if row["ok"] else "待复核"
    if not row["negative"]:
        state += " · " + ("引用覆盖标注" if row["cited"] else "返回片段含标注" if row["anchored"] else "标注未找齐")
    if row.get("table"):
        state += " · 表格取值"
    return (f'<div><b class="{"ok" if row["ok"] else "bad"}">{name}　{state}</b>'
            f'<p>{escape(row["answer"])}</p><small>{escape(refs)}</small></div>')


def render(report):
    current, prior = report["current"], report.get("baseline")
    data = [("基线", prior), ("V1.9", current)] if prior else [("V1.9", current)]
    html = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Offline RAG · 答案复核</title>
<style>
body{background:#f2f5f7;color:#18324b;max-width:1120px;margin:40px auto;padding:0 4%;font:15px/1.7 system-ui,sans-serif}
small{color:#52687a;overflow-wrap:anywhere}h1,h3,p{margin:6px 0 12px}h1{font-size:32px}
article,section{border-radius:14px;background:white;padding:20px;margin:16px 0;border:1px solid #dae4ea}
section{background:#17364e;color:white}main,section{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(320px,100%),1fr));gap:18px}
main p{white-space:pre-wrap;overflow-wrap:anywhere}main div{padding:12px 14px;background:#f5f8fa;border-radius:10px}
.ok{color:#086858}.bad{color:#a63e1b}button{color:#194662;background:white;border:1px solid #b9cbd7;border-radius:18px;padding:7px 17px;margin:4px;cursor:pointer}
button[aria-pressed=true]{background:#146e68;color:white}strong{font-size:22px}nav{position:sticky;top:0;background:#f2f5f7;padding:10px 0}
</style><body><small>OFFLINE RAG ASSISTANT　 /　 V1.9</small><h1>公开文档 · 逐题答案复核</h1>""",
            f'<p>{escape(report["model"])}　·　8 份英文 PDF　·　中文提问　·　每题独立会话　·　重排关闭</p><section>']
    for label, rows in data:
        s = summary(rows)
        html.append(f'<div>{label}　<strong>{s["passed"]} / {s["positive"]}</strong> 道可答题通过要点检查'
                    f'<br>同时返回全部标注片段 {s["supported"]}　·　正文引用覆盖标注 {s["cited"]}'
                    f'<br>无答案题拒答 {s["refused"]} / {s["negative"]}</div>')
    html.append("""</section><p>原题 30 道，补充 10 道，均参与开发。按规则检查数字、单位和关键表述，可能漏判或误判。
片段按文件、页码和字符区间复核，引用编号需指向标注原文。单个标注不一定覆盖所有条款。结果仅供逐题核对。</p>
<nav><button data-view="all" aria-pressed="true">全部</button><button data-view="bad">待复核</button>
<button data-view="gap">要点通过但引用不全</button>""")
    if prior:
        html.append('<button data-view="change">通过状态变化</button>')
    html.append("</nav>")
    for i, r in enumerate(current):
        tags = ["all"]
        if not r["ok"]:
            tags.append("bad")
        elif not r["negative"] and not r["cited"]:
            tags.append("gap")
        if prior and r["ok"] != prior[i]["ok"]:
            tags.append("change")
        html.append(f'<article class="{" ".join(tags)}"><small>{escape(r["id"])}　·　{escape(r["expected"])}</small>'
                    f'<h3>{escape(r["question"])}</h3><main>')
        if prior:
            html.append(panel(prior[i], "基线"))
        html.append(panel(r, "V1.9") + "</main></article>")
    html.append("""<script>
for (const b of document.querySelectorAll('button')) b.onclick=()=>{
 for(const btn of document.querySelectorAll('button'))btn.setAttribute('aria-pressed',btn===b);
 for(const a of document.querySelectorAll('article'))a.hidden=!a.classList.contains(b.dataset.view);
 window.scrollTo(0,0);
};
</script></body></html>""")
    return "".join(html)


def evaluate(app, out, baseline=None):
    engine = app.extensions["engine"]
    items = [it for name in ("public", "transfer")
             for it in load_set(EVAL / (name + ".json"), engine._rows)["items"]]
    keys = json.loads((EVAL / "answer_keys.json").read_text("utf8"))
    pairs = {(e["source"], e["page"]) for it in items for e in it["evidence"]}
    pages = {p: engine.page_text(*p) for p in pairs}
    report = dict(model=engine.cfg.model, embed=engine.cfg.embed_model, corpus=corpus_id(engine._rows))
    def grade(rows):
        if len(rows) != len(items):
            raise ValueError("答案数量与题集不匹配")
        return [score(it, r, keys.get(it["id"]), pages) for it, r in zip(items, rows)]
    if baseline:
        report["baseline"] = grade([json.loads(line) for line in baseline.read_text("utf8").splitlines()])
    out.mkdir(parents=True, exist_ok=False)
    with (out / "answers.jsonl").open("x", encoding="utf8") as f:
        for item in items:
            row = ask(app, item)
            print(json.dumps(row, ensure_ascii=False), file=f, flush=True)
    report["current"] = grade([json.loads(line) for line in (out / "answers.jsonl").read_text("utf8").splitlines()])
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), "utf8")
    (out / "index.html").write_text(render(report), "utf8")
    for k in ("baseline", "current"):
        if k in report:
            print(k, summary(report[k]), [r["id"] for r in report[k] if not r["ok"]])


def main():
    parser = argparse.ArgumentParser(description="在临时知识库评测公开 PDF 的最终答案")
    parser.add_argument("--docs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--baseline", type=Path, help="同题顺序的 answers.jsonl")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("报告目录已存在，请另选新目录")
    with tempfile.TemporaryDirectory() as temp, patch("app.setup_logging"):
        cfg = replace(Config.load(Path(temp)), rerank=False, evidence_gate=True, top_k=3,
                      multi_query=True, bilingual=True)
        app = create_app(cfg)
        for path in list(materials(args.docs)):
            print(app.extensions["engine"].add_document(path), flush=True)
        evaluate(app, args.out, args.baseline)


if __name__ == "__main__":
    main()
