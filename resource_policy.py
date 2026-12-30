"""Local prompt policy. All offsets refer to the original indexed page."""
MODES = ("auto", "compact", "off")


def coalesce(engine, hits):
    """Verify contiguous page ranges verbatim. Keep the original ranking order."""
    if len(hits) < 2 or any(
        any(k in h for k in ("prompt_text", "part_ids", "subquestions", "doc_terms",
                             "bilingual", "support")) or "|" in h["text"] or "\t" in h["text"]
        for h in hits
    ):
        return hits
    groups = []
    pages = {}
    for h in hits:
        groups.append(h)
        while len(groups) >= 2:
            a, b = groups[-2:]
            key = a["source"], a["page"]
            if key != (b["source"], b["page"]):
                break
            x, y = a.get("char_start", -1), a.get("char_end", -1)
            u, v = b.get("char_start", -1), b.get("char_end", -1)
            if not all(type(i) is int and i >= 0 for i in (x, y, u, v)):
                break
            if u < x or u > y or y-x != len(a["text"]) or v-u != len(b["text"]):
                break
            if key not in pages:
                pages[key] = engine.page_text(*key) or ""
            page = pages[key]
            if page[x:y] != a["text"] or page[u:v] != b["text"]:
                break
            left, right = min(x, u), max(y, v)
            groups[-2:] = [dict(a, text=page[left:right], char_start=left, char_end=right)]
    return groups


def context_plan(cfg, messages, mode):
    """Allow a smaller window only for short prompts on the tested model family."""
    limit = cfg.num_ctx
    # Byte fallback plus chat template allowance, including all retained turns.
    bound = 128 + sum(32 + len(m["content"].encode("utf8")) for m in messages)
    if mode == "compact" and limit > 4096:
        if cfg.model != "qwen2.5-coder:7b":
            return limit, "model"
        if bound + max(cfg.reserve_output, 1200) > 4096:
            return limit, "length"
        return 4096, "short"
    return limit, "configured"
