"""Local smoke benchmark. Fixed retrieval pair, real Ollama generation, no user data."""
import argparse
import base64
from dataclasses import replace
import json
from pathlib import Path
import re
import sys
import tempfile
import time
import urllib.request
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app import Config, create_app

BASE = "http://127.0.0.1:11434"
MODEL = "qwen2.5-coder:7b"


def fixture(i):
    count = 36 + i
    prefix = f"第{i+1}批次仓库领用制度。青松库在工作日每日限领{count}箱。"
    overlap = ("临时人员不得自行取货。周末不开放仓库，不能补领。请核对领用单、订单号以及相关凭据。"
               "纸质单据须由管理员复核后归档，保留期限为三年。出入库记录需要按日期保存，"
               "每日闭库前由当班人员核对货物。")
    suffix = "柳湾库工作日每日限领18箱。两个仓库分别核算，不可混用额度。"
    page = prefix + overlap + suffix
    hits = [dict(source="领用细则.txt", page=0, score=.84, text=page[a:b], char_start=a, char_end=b)
            for a, b in [(0, len(prefix+overlap)), (len(prefix), len(page))]]
    return page, hits, "青松库在工作日每日限领多少箱？", f"{count}箱"


def resident():
    with urllib.request.urlopen(BASE + "/api/ps", timeout=10) as resp:
        models = json.load(resp)["models"]
    model = next(m for m in models if m["name"] == MODEL)
    return {k: model.get(k) for k in ("size_vram", "context_length", "digest")}


def run(path, repeats):
    get = urllib.request.urlopen

    def seeded(req, *args, **kwargs):
        if getattr(req, "full_url", "") == BASE + "/api/chat":
            body = json.loads(req.data)
            body["options"]["seed"] = 700
            req.data = json.dumps(body).encode()
        return get(req, *args, **kwargs)

    with tempfile.TemporaryDirectory() as tmp, patch("app.setup_logging"), path.open("x", encoding="utf8") as out:
        cfg = replace(Config.load(Path(tmp)), model=MODEL, ollama_base=BASE, num_ctx=8192,
                      reserve_output=1200, evidence_gate=True, top_k=3)
        app = create_app(cfg)
        engine = app.extensions["engine"]
        engine._error, engine._matrix = None, object()
        # Reverse order in the last block, ending at the configured 8192.
        for block, mode in enumerate(("off", "auto", "compact", "auto", "off")):
            for j in range(repeats+1):
                page, hits, q, key = fixture(j)
                with patch.object(engine, "search", return_value=(hits, .84)), \
                        patch.object(engine, "page_text", return_value=page), \
                        patch("urllib.request.urlopen", seeded):
                    client = app.test_client()
                    start = time.perf_counter()
                    resp = client.post("/api/chat", json=dict(message=q, resource_mode=mode, review=True))
                    events = [json.loads(line) for line in resp.get_data().splitlines()]
                    ms = round((time.perf_counter()-start)*1000, 2)
                text = "".join(e.get("delta", "") for e in events)
                refs = json.loads(base64.b64decode(resp.headers["X-Sources"]))
                nums = [int(k) for k in re.findall(r"\[(\d+)\]", text)]
                cited = bool(nums) and all(0 < n <= len(refs) and
                    key in page[refs[n-1]["start"]:refs[n-1]["end"]] for n in nums)
                plan = json.loads(resp.headers["X-Ctx"])["resources"]
                row = dict(block=block, warmup=j == 0, answer=text, key=key, cited=cited,
                           matches=key in text.replace(" ", ""), ms=ms, **events[-1]["metrics"],
                           **plan, **resident())
                print(json.dumps(row, ensure_ascii=False), file=out, flush=True)
            print(mode, plan, resident(), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out", type=Path)
    p.add_argument("--repeats", type=int, default=6)
    args = p.parse_args()
    run(args.out, args.repeats)
