#!/usr/bin/env python3
"""Block local paths, private terms, forbidden paths, and oversized files."""

from __future__ import annotations

import argparse
import fnmatch
import re
import subprocess
import sys
from pathlib import Path

MAX_FILE_BYTES = 1024 * 1024
MAX_LINE_BYTES = 200 * 1024

# Build sensitive terms from pieces so this file never matches itself.
PRIVATE_TERMS = (
    "卢" + "知" + "微",
    "知" + "微",
    "开发" + "记忆",
    "Codex" + "插件",
    "简" + "历",
)
DEV_NOTES_COMPONENT = "开发" + "记忆"
PRIVATE_TERM_RE = re.compile(
    "|".join(
        re.escape(term)
        for term in sorted(PRIVATE_TERMS, key=len, reverse=True)
    )
)

# Existing public baseline uses of a generic term. Only this exact count in the
# named file is tolerated; any additional occurrence is reported.
BASELINE_ALLOWANCES = {
    (".gitignore", "开发" + "记忆"): 1,
    ("AGENTS.md", "简" + "历"): 1,
    ("data/eval/dev.json", "简" + "历"): 1,
    ("data/eval/questions.json", "简" + "历"): 1,
}

URL_RE = re.compile(r"https?://\S+", re.IGNORECASE)
DRIVE_RE = re.compile(
    r"[A-Za-z]:" + "\\\\" + r"[^\s'\"`<>|]*"
)
UNIX_HOME_PREFIXES = ("/Us" + "ers/", "/ho" + "me/")
UNIX_HOME_RE = re.compile(
    "(?:%s)[^\\s'\"`<>)]*"
    % "|".join(re.escape(prefix) for prefix in UNIX_HOME_PREFIXES)
)

FORBIDDEN_NAMES = (
    "*.db",
    "*.sqlite*",
    "*.onnx",
    "*.pt",
    "*.pth",
    "*.ckpt",
    "*.gguf",
    "*.pyc",
)


def git(root, args, text=False):
    proc = subprocess.run(
        ["git", "-C", str(root)] + args,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc.returncode != 0:
        message = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError("git %s failed: %s" % (" ".join(args), message))
    return proc.stdout if not text else proc.stdout.decode(
        "utf-8", errors="replace"
    )


def repo_root():
    proc = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
    )
    if proc.returncode != 0:
        raise RuntimeError(
            proc.stderr.decode("utf-8", errors="replace").strip()
            or "not inside a git repository"
        )
    return Path(proc.stdout.decode("utf-8", errors="replace").strip())


def list_files(root, scan_all):
    if scan_all:
        raw = git(root, ["ls-files", "-z"])
    else:
        raw = git(
            root,
            [
                "diff",
                "--cached",
                "--name-only",
                "-z",
                "--diff-filter=ACMR",
            ],
        )
    return [
        item.decode("utf-8", errors="surrogateescape")
        for item in raw.split(b"\0")
        if item
    ]


def path_reason(path):
    normalized = path.replace("\\", "/")
    if normalized.startswith("./"):
        normalized = normalized[2:]
    parts = normalized.split("/")
    name = parts[-1]
    lower_name = name.lower()
    lower_path = normalized.lower()

    if DEV_NOTES_COMPONENT in parts:
        return "禁止入库路径（开发记录目录）"
    if lower_name == ".env" or (
        lower_name.startswith(".env.") and lower_name != ".env.example"
    ):
        return "禁止入库路径（.env）"
    if "__pycache__" in parts:
        return "禁止入库路径（__pycache__）"
    for pattern in FORBIDDEN_NAMES:
        if fnmatch.fnmatch(lower_name, pattern):
            return "禁止入库路径（%s）" % pattern
    if lower_path.startswith("data/docs/") and lower_name.endswith(".pdf"):
        return "禁止入库路径（data/docs PDF）"
    return None


def is_vendor_js(path):
    normalized = path.replace("\\", "/").lower()
    return normalized.startswith("static/vendor/") and normalized.endswith(".js")


def clip(text, limit=160):
    if len(text) <= limit:
        return text
    return text[: limit - 3] + "..."


def staged_size(root, path):
    raw = git(root, ["cat-file", "-s", ":" + path])
    return int(raw.decode("ascii").strip())


def file_size(root, path, scan_all):
    if scan_all:
        return (root / path).stat().st_size
    return staged_size(root, path)


def read_content(root, path, scan_all):
    if scan_all:
        return (root / path).read_bytes()
    return git(root, ["show", ":" + path])


def scan_content(path, content, findings, seen, allowances):
    vendor_js = is_vendor_js(path)
    for line_no, raw_line in enumerate(content.splitlines(), 1):
        line = raw_line.decode("utf-8", errors="replace")

        for match in PRIVATE_TERM_RE.finditer(line):
            term = match.group(0)
            key = (path, term)
            if allowances.get(key, 0) > 0:
                allowances[key] -= 1
                continue
            add_finding(
                findings,
                seen,
                path,
                line_no,
                "私人字样",
                term,
            )

        if vendor_js or len(raw_line) > MAX_LINE_BYTES:
            continue

        # Links may legitimately contain path-like fragments.
        scan_line = URL_RE.sub("", line)
        for match in DRIVE_RE.finditer(scan_line):
            add_finding(
                findings,
                seen,
                path,
                line_no,
                "本机绝对路径",
                clip(match.group(0)),
            )
        for match in UNIX_HOME_RE.finditer(scan_line):
            add_finding(
                findings,
                seen,
                path,
                line_no,
                "本机绝对路径",
                clip(match.group(0)),
            )


def add_finding(findings, seen, path, line_no, reason, snippet):
    key = (path, line_no, reason, snippet)
    if key in seen:
        return
    seen.add(key)
    findings.append(key)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Check staged files (default) or all tracked files."
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="scan all files tracked by git (git ls-files)",
    )
    args = parser.parse_args(argv)

    try:
        root = repo_root()
        files = list_files(root, args.all)
    except Exception as exc:  # noqa: BLE001
        print("preflight: %s" % exc, file=sys.stderr)
        return 2

    findings = []
    seen = set()
    allowances = dict(BASELINE_ALLOWANCES)

    for path in files:
        reason = path_reason(path)
        if reason:
            add_finding(findings, seen, path, 0, reason, path)

        try:
            size = file_size(root, path, args.all)
        except Exception as exc:  # noqa: BLE001
            print("preflight: %s: %s" % (path, exc), file=sys.stderr)
            return 2

        if size > MAX_FILE_BYTES:
            megabytes = size / (1024.0 * 1024.0)
            add_finding(
                findings,
                seen,
                path,
                0,
                "文件超过 1MB",
                "%.2f MB" % megabytes,
            )
            continue

        try:
            content = read_content(root, path, args.all)
        except Exception as exc:  # noqa: BLE001
            print("preflight: %s: %s" % (path, exc), file=sys.stderr)
            return 2

        scan_content(path, content, findings, seen, allowances)

    for path, line_no, reason, snippet in findings:
        print("%s:%d: %s -> %s" % (path, line_no, reason, snippet))

    return 1 if findings else 0


if __name__ == "__main__":
    sys.exit(main())
