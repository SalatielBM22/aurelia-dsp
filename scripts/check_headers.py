#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
# SPDX-License-Identifier: AGPL-3.0-or-later
"""Verify the SPDX license and copyright header of every Rust and Python file in the repository.

Each `.rs` and `.py` file outside `target/` must carry, within its first lines:

    SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)
    SPDX-License-Identifier: AGPL-3.0-or-later

as `//` comments in Rust and `#` comments in Python. Further `SPDX-FileCopyrightText` lines for
third-party work (see `THIRD_PARTY.md`) are allowed alongside.

Usage:
  python3 scripts/check_headers.py
  python3 scripts/check_headers.py --self-test
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SKIP_DIRS = {".git", "target"}
HEAD_LINES = 8
COPYRIGHT_RE = re.compile(r"SPDX-FileCopyrightText: 2026(?:-20\d\d)? Salatiel Mangabeira Barbosa \(SM Acoustics\)$")
LICENSE_LINE = "SPDX-License-Identifier: AGPL-3.0-or-later"
COMMENT = {".rs": "//", ".py": "#"}


def collect(root: Path) -> list[Path]:
    files = []
    for path in sorted(root.rglob("*")):
        rel = path.relative_to(root)
        if path.suffix in COMMENT and path.is_file() and not SKIP_DIRS.intersection(rel.parts):
            files.append(path)
    return files


def missing(text: str, suffix: str) -> list[str]:
    """What the header of a file with this text and extension lacks."""
    prefix = COMMENT[suffix]
    head = [line.strip() for line in text.splitlines()[:HEAD_LINES]]
    comments = [line[len(prefix) :].strip() for line in head if line.startswith(prefix)]
    gaps = []
    if not any(COPYRIGHT_RE.match(c) for c in comments):
        gaps.append("SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)")
    if LICENSE_LINE not in comments:
        gaps.append(LICENSE_LINE)
    return gaps


def self_test() -> int:
    good_rs = (
        "// SPDX-FileCopyrightText: 2026 Salatiel Mangabeira Barbosa (SM Acoustics)\n"
        "// SPDX-FileCopyrightText: Someone Else (MIT)\n"
        "// SPDX-License-Identifier: AGPL-3.0-or-later\n\nfn main() {}\n"
    )
    assert missing(good_rs, ".rs") == [], missing(good_rs, ".rs")
    good_py = (
        "#!/usr/bin/env python3\n"
        "# SPDX-FileCopyrightText: 2026-2027 Salatiel Mangabeira Barbosa (SM Acoustics)\n"
        "# SPDX-License-Identifier: AGPL-3.0-or-later\n"
    )
    assert missing(good_py, ".py") == [], missing(good_py, ".py")
    assert len(missing("fn main() {}\n", ".rs")) == 2
    wrong_license = good_rs.replace("AGPL-3.0-or-later", "MIT")
    assert missing(wrong_license, ".rs") == [LICENSE_LINE]
    # The Python comment marker does not count in Rust, nor a header buried below the top.
    assert len(missing(good_py.replace("#!/usr/bin/env python3\n", ""), ".rs")) == 2
    assert len(missing("\n" * HEAD_LINES + good_rs, ".rs")) == 2
    print("check_headers: self-test PASS")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--self-test", action="store_true", help="run the checker's own tests and exit")
    if parser.parse_args().self_test:
        return self_test()

    files = collect(ROOT)
    failures = []
    for path in files:
        gaps = missing(path.read_text(encoding="utf-8"), path.suffix)
        if gaps:
            failures.append(f"  - {path.relative_to(ROOT)}: missing {', '.join(gaps)}")
    if failures:
        sys.stderr.write("Header audit FAILED:\n" + "\n".join(failures) + "\n")
        return 1
    print(f"Header audit PASS: {len(files)} Rust and Python files verified.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
