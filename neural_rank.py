"""Opt-in, offline CPU cross-encoder. No automatic downloads or GPU allocation."""
from functools import lru_cache
import hashlib
import logging
from pathlib import Path
import sys
import threading
import time

import numpy as np

REVISION = "280bcc27a84e0b898c251e06fddb25171bd9b101"
FILES = {
    "model_quantized.onnx": "dd98f3e67837d23210a6b7550c08cced4f61845b940ac45be3565840a10f3244",
    "tokenizer.json": "48564c5c7d3fa64d85d95e65414a542385f88b0f128fd8d4163fd7a57f2be05c",
}
DEPTH = 8
_lock = threading.Lock()
log = logging.getLogger(__name__)


def verify(folder):
    for name, digest in FILES.items():
        with (folder / name).open("rb") as stream:
            checksum = hashlib.sha256()
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                checksum.update(block)
            if checksum.hexdigest() != digest:
                raise ValueError(f"Unexpected model checksum: {name}")


@lru_cache(maxsize=1)
def _load(folder):
    folder = Path(folder)
    verify(folder)
    import onnxruntime as ort
    # Optional isolated dependency directory, adjacent to the model.
    lib = str(folder / "lib")
    if Path(lib).is_dir() and lib not in sys.path:
        sys.path.append(lib)
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
    tok.enable_truncation(max_length=384, strategy="longest_first")
    tok.enable_padding(pad_id=1, pad_token="<pad>")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 4
    opts.inter_op_num_threads = 1
    opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
    session = ort.InferenceSession(str(folder / "model_quantized.onnx"),
                                   opts, providers=["CPUExecutionProvider"])
    return tok, session


def score_pairs(folder, pairs):
    """Serialize CPU work across knowledge bases. Bound padding and batch memory."""
    with _lock:
        tok, session = _load(folder)
        values = []
        for start in range(0, len(pairs), 4):
            batch = tok.encode_batch(pairs[start:start+4])
            inputs = {"input_ids": np.asarray([e.ids for e in batch], dtype=np.int64),
                      "attention_mask": np.asarray([e.attention_mask for e in batch], dtype=np.int64)}
            values.extend(session.run(None, inputs)[0].reshape(-1).tolist())
        if len(values) != len(pairs) or not np.isfinite(values).all():
            raise ValueError("Invalid reranker output")
        return values


def rescore(folder, pairs, trace):
    """A failed batch leaves the entire original ranking intact."""
    if not folder or not pairs:
        return None
    start = time.perf_counter()
    try:
        scores = score_pairs(folder, pairs)
    except Exception as exc:
        log.warning("本地重排序不可用，保留原排序 (%s)", type(exc).__name__)
        trace.update(state="fallback", error=type(exc).__name__)
        return None
    finally:
        trace["ms"] = round((time.perf_counter() - start) * 1000, 2)
    trace.update(state="applied", pairs=len(pairs))
    return scores
