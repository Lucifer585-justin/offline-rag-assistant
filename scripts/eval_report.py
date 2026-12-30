"""Standalone HTML report. No external JavaScript, fonts or APIs."""
from html import escape


NAMES = {"direct": "直接查询", "rewrite": "换种问法", "multi": "跨页综合",
         "near": "相关但缺证据", "outside": "范围外", "legacy": "旧版题库"}


def pct(value):
    return "—" if value is None else f"{value:.1%}"


def tr(*cells):
    return "<tr>" + "".join(f"<td>{x}</td>" for x in cells) + "</tr>"


def table(titles, rows):
    head = "".join(f"<th>{escape(x)}</th>" for x in titles.split())
    return f'<div class="wrap"><table><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table></div>'


def metrics(name, s):
    keys = ("return_rate", "hit_at_k", "recall_at_k", "full_at_k", "mrr_at_k", "ndcg_at_k", "rejection_rate")
    return tr(escape(NAMES.get(name, name)), s["questions"], *(pct(s[key]) for key in keys))


def render(report):
    data, s = report["dataset"], report["summary"]
    st, ms = report["settings"], report["latency_ms"]
    k = report["k"]
    parts = ["""<!doctype html><html lang="zh-CN"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Offline RAG · 证据检索评测</title>
<style>
body{background:#f4f6f8;color:#142d40;max-width:1160px;margin:38px auto;padding:0 4%;font:15px/1.65 system-ui,"Microsoft YaHei",sans-serif}
h1{font-size:clamp(24px,4vw,36px);margin:6px 0 8px}h2{font-size:21px;margin:30px 0 8px}
small,summary{color:#476372}small{letter-spacing:.06em}
section{display:grid;grid-template-columns:repeat(auto-fit,minmax(158px,1fr));gap:12px}
article,.wrap{background:white;border:1px solid #dde3e8;border-radius:12px;overflow:auto}
article{padding:15px 19px}b{display:block;color:#006d63;font-size:27px}
table{border-collapse:collapse;width:100%;font-size:14px}th,td{padding:11px;text-align:left;border-bottom:1px solid #e4eaf0}
th{background:#19384b;color:white;white-space:nowrap}td:first-child{white-space:nowrap}
td{vertical-align:top;overflow-wrap:anywhere}tr:hover{background:#f3fafa}
#detail table{min-width:830px}#detail td:nth-child(2){width:29%}
#detail td:nth-child(3){white-space:nowrap}em{color:#ae391d;font-style:normal}strong{color:#087666}
select,input{font:inherit;padding:7px;border:1px solid #c3d3df;border-radius:7px;margin:3px 8px 12px 0;max-width:94%}
@media print{.wrap{overflow:visible}#detail table{min-width:0}tr{break-inside:avoid}}
</style><body><small>OFFLINE RAG ASSISTANT　 /　 V0.9　 /　 EVIDENCE</small>""",
             f"<h1>证据检索评测 · {escape(data['split'])}</h1>",
             f"<p>{s['questions']} 道题　·　{report['chunks']} 个文本块　·　{escape(st['embed_model'])}　·　Top {k}"
             f"　·　向量阈值 {st['min_score']}　·　区分度 {st['min_margin']}　·　BM25 下限 {st['bm25_min']}</p>",
             "<p>原始检索回放 · 使用已记录的候选片段，耗时仅含证据检查。</p>" if report.get("mode") == "replay" else "<p>实时检索及证据检查</p>",
             "<p>拆分检索" + ("开启" if st.get("multi_query") else "关闭") +
             "，中英检索" + ("开启" if st.get("bilingual") else "关闭") +
             "，证据检查" + ("开启" if st.get("evidence_gate") else "关闭") + "。放行仅表示未发现明显缺口。</p><section>"]
    for label, value in [("正题有返回", f"{s['returned_positive']} / {s['positive']}"),
                         ("标注证据召回", pct(s["recall_at_k"])),
                         ("正题证据齐全", pct(s["full_at_k"])),
                         ("负题被拦截", f"{s['rejected_negative']} / {s['negative']}"),
                         ("P95 检查耗时" if report.get("mode") == "replay" else "P95 总耗时", f"{ms['p95']} ms")]:
        parts.append(f"<article>{label}<b>{value}</b></article>")
    parts.append("</section><h2>分类表现</h2>")
    if data["split"] == "public":
        parts.append("<p>中文提问，英文 PDF。Berkshire 两期业绩公告、两篇论文、四份 CUAD 合同。"
                     "各类有 7 道正题和 3 道负题，样本较小。</p>")
    if report.get("mode") == "live":
        count = sum(r.get("rerank", {}).get("state") == "applied" for r in report["results"])
        mode = f"本地重排已开启，实际执行 {count} 题" if st.get("rerank") else "关闭重排"
        parts.append(f"<p>{mode}。检索及检查 P50 / P95 为 {ms['p50']} / {ms['p95']} ms，不含答案生成。</p>")
        stats = report.get("resources")
        if stats:
            parts.append(f"<p>重排预热 {stats['warmup_s']} 秒。Python 进程工作集从 {stats['cpu_before_mib'][0]} "
                         f"到 {stats['cpu_end_mib'][0]} MiB，进程历史峰值 {stats['cpu_end_mib'][1]} MiB。"
                         "CPU 推理，预热不计入逐题时间。</p>")
    if data["split"].startswith("domains"):
        extra = "及 8 份相似干扰资料" if data["split"] == "domains-stress" else ""
        parts.append(f"<p>8 份模拟文档{extra}，每类 3 道正题、2 道负题。基线关闭问题拆分，两组都开启证据检查。仅用于功能验证。</p>")
    groups = [metrics("本次全部", s)]
    changes = {}
    if "comparison" in report:
        diff = report["comparison"]
        groups.append(metrics("对照基线", diff["previous"]))
        for name, group in diff.get("previous_by_kind", {}).items():
            if name == "multi" or data["split"] == "public" or data["split"].startswith("domains"):
                groups.append(metrics("基线 · " + NAMES.get(name, name), group))
        base = diff["settings"]
        prev = diff.get("previous_latency_ms")
        if prev and report.get("mode") == "live":
            mode = "开启" if base.get("rerank") else "关闭"
            parts.append(f"<p>基线重排{mode}，P50 / P95 为 {prev['p50']} / {prev['p95']} ms。</p>")
        parts.append(f"<p>基线配置　{escape(base['embed_model'])}　·　向量阈值 {base['min_score']}　·　"
                     f"区分度 {base['min_margin']}　·　BM25 下限 {base['bm25_min']}</p>")
        changes = {c["id"]: c["direction"] for c in diff["changes"]}
        gains = list(changes.values()).count("提升")
        parts.append(f"<p>相对基线有 {gains} 题提升，{len(changes)-gains} 题退步。逐题变化先比较召回，再比较排序。</p>")
    groups.extend(metrics(name, group) for name, group in report["by_kind"].items())
    parts.append(table(f"题型 数量 有返回 Hit@{k} Recall@{k} 找齐 MRR@{k} nDCG@{k} 拦截率", groups))
    if data["version"] == 2:
        failed = [r for r in report["results"] if r["status"] == "误放行"]
        empty = sum(r["status"] == "误拒" and not r.get("candidates") for r in report["results"])
        blocked = sum(r["status"] == "误拒" for r in report["results"]) - empty
        missed = sum(r["status"] in ("部分命中", "未命中标注") for r in report["results"])
        parts.append(f"<h2>证据缺口</h2><p>正题中 {empty} 题没有检索结果，{blocked} 题被证据检查拦截，"
                     f"{missed} 题有返回但未找齐标注。负题中 {len(failed)} 题误放行。</p>")
        if failed:
            parts.append("<h3>资料不足却通过检查的问题</h3><ul>" + "".join(
                f"<li>{escape(r['id'])}　{escape(r['q'])}</li>" for r in failed) + "</ul>")
    parts.append("<p>正题按指定文件、页码和文本片段核对。Hit 表示至少找到一处，Recall 是每题找回的证据比例取平均。"
                 "MRR 看第一处证据的排名，nDCG 看所有证据的位置。负题在检索或证据检查时被拦截即计成功。— 表示不适用。</p>"
                 "<p>结果只衡量检索。未命中标注时，其他页仍可能包含同义证据。请结合原文复核，不能据此推断生成答案的准确率。</p>")
    if data["version"] == 1:
        parts.append(f"<p>旧题库未标注证据，首条结果的平均关键词覆盖为 {pct(s['keyword_coverage'])}，空结果按零计。</p>")
    parts.append("""<h2>逐题复核</h2>
<select id="mode" aria-label="筛选"><option value="all">全部题目</option><option value="bad">需要复核</option>
<option value="up">相对基线提升</option><option value="down">相对基线退步</option></select>
<input id="filter" placeholder="输入题型、题号或关键词" aria-label="搜索"><span id="count"></span><div id="detail">""")
    rows = []
    for r in report["results"]:
        good = r["status"] in ("完整命中", "正确拦截", "有返回")
        tag = "strong" if good else "em"
        verdict = f"<{tag}>{escape(r['status'])}</{tag}>"
        gold = "<br>".join(f"{escape(ev['source'])} · p.{int(ev['page'])} {escape(ev['anchor'])} · "
                            + (f"第 {ev['rank']} 位" if ev["rank"] else "缺失")
                            for ev in r.get("evidence", []))
        loc = "<br>".join(f"{escape(h['source'])} · p.{escape(str(h['page']))}"
                          + (" · 问" + ",".join(str(int(i)) for i in h["part_ids"]) if h.get("part_ids") else "")
                          for h in r.get("candidates", r["locations"]))
        split = "".join(f"<br><small>{i}. {escape(q)}</small>" for i, q in enumerate(r.get("subquestions", []), 1))
        why = r.get("detail") or {"empty":"无候选", "candidate":"通过检查", "disabled":"检查关闭"}.get(r.get("gate"), "")
        rows.append(tr(escape(r["id"])+"<br>"+escape(NAMES.get(r["kind"],r["kind"])),
                       escape(r["q"])+split, verdict+"<br>"+changes.get(r["id"], ""), escape(why), gold or "—", loc or "未返回"))
    parts.append(table("题号 问题 判定 检查依据 标注与排名 原始候选", rows))
    parts.append("""</div><script>
const mode=document.querySelector('#mode'), box=document.querySelector('#filter');
function show(){
 let n=0;
 for (const r of document.querySelectorAll('#detail tbody tr')){
   r.hidden=(mode.value==='bad'&&!r.querySelector('em'))||
            (mode.value==='up'&&!r.cells[2].textContent.includes('提升'))||
            (mode.value==='down'&&!r.cells[2].textContent.includes('退步'))||
            !r.textContent.toLowerCase().includes(box.value.trim().toLowerCase());
   if(!r.hidden)n++;
 }
 document.querySelector('#count').textContent='显示 '+n+' 题'
}
mode.onchange=box.oninput=show;show();
</script></body></html>""")
    return "".join(parts)
