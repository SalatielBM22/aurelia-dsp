#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Refuse what must not be published in any file Git tracks.

Checked in every tracked text file except this script and `.github/workflows/ci.yml`:
- secrets and tokens (GitHub, OpenAI-style `sk-`, Google `AIza`, AWS `AKIA`, private keys);
- local paths and personal host names;
- internal agent documents and the names of private repositories;
- third-party trademarks;
- Rust files over the size budget: 550 lines under `src/`, 600 anywhere.

Private repository names are compared by the SHA-256 of each word, so this public script does not
spell them out. Findings print the file and line, never the secret itself.

Usage:
  python3 scripts/check_hygiene.py
  python3 scripts/check_hygiene.py --self-test
"""

from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXEMPT = {"scripts/check_hygiene.py", ".github/workflows/ci.yml"}

RULES: list[tuple[str, re.Pattern[str]]] = [
    ("GitHub token", re.compile(r"\bghp_[A-Za-z0-9]{36}\b|\bgithub_pat_[A-Za-z0-9_]{22,}")),
    ("API key", re.compile(r"\bsk-[A-Za-z0-9_-]{20,}|\bAIza[0-9A-Za-z_-]{35}|\bAKIA[0-9A-Z]{16}\b")),
    ("private key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----")),
    ("local path", re.compile(r"/data/data/com\.termux|/home/|/Users/|C:\\Users\\", re.IGNORECASE)),
    ("personal host name", re.compile(r"\bSALATIEL-[A-Z0-9]+\b", re.IGNORECASE)),
    ("agent document", re.compile(r"docs/superpowers/|REQUIRED SUB-SKILL")),
    ("third-party trademark", re.compile(r"fabfilter|pro-q|proq", re.IGNORECASE)),
]
PRIVATE_SHA256 = frozenset(
    {
        "349d576ba6cd169d3bf92f78396bad6b23b2943cf2ff7777eda622906979397c",
        "71f027cca2077478d716f787b30458d0b3721863d1be590ade6ce7b68be671ae",
    }
)
WORD_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]*")
SRC_LINES, ANY_LINES = 550, 600


def findings(text: str, private: frozenset[str] = PRIVATE_SHA256) -> list[tuple[int, str]]:
    """`(line, rule)` for every rule a line breaks."""
    found = []
    for number, line in enumerate(text.splitlines(), 1):
        found += [(number, name) for name, rule in RULES if rule.search(line)]
        words = WORD_RE.findall(line)
        if any(hashlib.sha256(w.lower().encode()).hexdigest() in private for w in words):
            found.append((number, "private repository name"))
    return found


def too_long(rel: str, lines: int) -> str | None:
    """Why a Rust file of that many lines breaks the size budget, if it does."""
    if not rel.endswith(".rs"):
        return None
    limit = SRC_LINES if "/src/" in f"/{rel}" else ANY_LINES
    return f"{lines} lines, over {limit}: split it" if lines > limit else None


def tracked() -> list[str]:
    out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, check=True, capture_output=True).stdout
    return [p for p in out.decode().split("\0") if p and p not in EXEMPT]


def self_test() -> int:
    # Built from pieces so that no scanner, ours or GitHub's, reads a token in this file.
    token = "gh" + "p_" + "a1B2" * 9
    hits = findings(f"ok\nkey = {token}\n")
    assert hits == [(2, "GitHub token")], hits
    assert findings("s" + "k-" + "x" * 24) == [(1, "API key")]
    assert findings("A" + "KIA" + "ABCDEFGHIJKLMNOP") == [(1, "API key")]
    assert findings("-----BEGIN RSA " + "PRIVATE KEY-----") == [(1, "private key")]
    assert findings("see /home/u/x and C:\\Users\\u") == [(1, "local path")]
    assert findings("built on salatiel-" + "box1") == [(1, "personal host name")]
    assert findings("docs/" + "superpowers/plan.md") == [(1, "agent document")]
    assert findings("like Pro" + "-Q 3") == [(1, "third-party trademark")]
    digest = frozenset({hashlib.sha256(b"example-private-repo").hexdigest()})
    assert findings("from Owner/Example-Private-Repo, see", digest) == [(1, "private repository name")]
    # Ordinary words that share a prefix with a rule are not findings.
    clean = "task-list disk-free risk-aware SalatielBM22 progress approach sk-short"
    assert findings(clean) == [] and findings(clean, digest) == [], findings(clean)
    assert too_long("crates/a/src/x.rs", 550) is None and too_long("crates/a/src/x.rs", 551)
    assert too_long("crates/a/tests/x.rs", 600) is None and too_long("crates/a/tests/x.rs", 601)
    assert too_long("docs/x.md", 5000) is None
    print("check_hygiene: self-test PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--self-test", action="store_true", help="run the checker's own tests and exit")
    if parser.parse_args().self_test:
        return self_test()

    files = tracked()
    failures = []
    for rel in files:
        data = (ROOT / rel).read_bytes()
        if b"\0" in data:
            continue
        text = data.decode("utf-8", "replace")
        failures += [f"  - {rel}:{line}: {rule}" for line, rule in findings(text)]
        if why := too_long(rel, text.count("\n")):
            failures.append(f"  - {rel}: {why}")
    if failures:
        sys.stderr.write("Hygiene audit FAILED:\n" + "\n".join(failures) + "\n")
        return 1
    print(f"Hygiene audit PASS: {len(files)} tracked files verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
