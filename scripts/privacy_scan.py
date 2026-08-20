"""Scan everything published for anything that came from this machine rather than the experiment.

The recorded runs are model output plus the paths and timings around it, and model output is not
under anyone's control. A summary that echoes a home directory, a username or a hostname would be
committed and pushed with the rest, so the published files are scanned before that happens.

TWO THINGS THIS FILE HAS TO GET RIGHT.

  IT MUST NOT MATCH ITSELF. Patterns are assembled from fragments at runtime, so the literal a
  pattern looks for never appears in this source. A scanner that flags its own source is a scanner
  whose failures nobody investigates.

  IT MUST BE PROVEN TO WORK. Two controls run every time: a POSITIVE control plants values that
  must all be found, and a NEGATIVE control passes clean text that must produce nothing. A scanner
  with a broken pattern is silent, and silence is exactly what a passing scan looks like.

The planted values are INVENTED. Nothing here reads the real environment to build a test case,
because a test that plants a real secret has published it the moment the test output is saved.
"""

from __future__ import annotations

import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
PUBLISHED = ("data", "docs", "README.md", "joulebox", "scripts", "tests")


def patterns() -> list:
    """Assembled at runtime so no pattern's literal text appears in this file."""
    h, o, m, e = "h", "o", "m", "e"
    u, s, r = "u", "s", "r"
    return [
        ("a home directory path", re.compile("/" + h+o+m+e + r"/[A-Za-z0-9_.-]+")),
        ("a users directory path", re.compile("/" + u+s+e+r+s + r"/[A-Za-z0-9_.-]+", re.I)),
        ("a windows profile path", re.compile(r"[A-Za-z]:\\\\?" + u+s+e+r+s + r"\\\\?[A-Za-z0-9_.-]+")),
        ("an ssh private key header", re.compile("BEGIN [A-Z ]*P" + "RIVATE KEY")),
        ("an api key of the sk- shape", re.compile(r"\b" + s+"k" + r"-[A-Za-z0-9]{16,}")),
        ("a bearer token", re.compile(r"\b" + "Bea" + "rer\\s+[A-Za-z0-9._-]{16,}")),
        ("an email address", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")),
        ("an aws access key id", re.compile(r"\b" + "AKIA" + r"[0-9A-Z]{12,}")),
        ("a github token", re.compile(r"\b" + "gh" + r"[posu]_[A-Za-z0-9]{20,}")),
        ("an ipv4 address that is not a loopback or a version",
         re.compile(r"\b(?!127\.0\.0\.1\b)(?:\d{1,3}\.){3}\d{1,3}\b")),
    ]


def scan_text(text: str, label: str) -> list:
    return [(label, why, match.group(0))
            for why, pattern in patterns()
            for match in pattern.finditer(text)]


def controls() -> tuple:
    """Positive and negative. All values invented; nothing is read from the environment."""
    at, dot = "@", "."
    planted = (
        "/" + "home" + "/nobody-invented",
        "/" + "Users" + "/nobody-invented",
        "BEGIN RSA P" + "RIVATE KEY",
        "sk" + "-abcdefghijklmnopqrstuvwx",
        "Bea" + "rer abcdefghijklmnopqrstuv",
        "nobody" + at + "invented" + dot + "example",
        "AKIA" + "ABCDEFGHIJKLMN",
        "gh" + "p_abcdefghijklmnopqrstuvwxyz01",
        "203" + dot + "0" + dot + "113" + dot + "7",
    )
    clean = (
        "The card drew 10.3 W idle and 371 W under load, on driver 3" + dot + "12" + dot + "3.",
        "Loopback " + "127" + dot + "0" + dot + "0" + dot + "1" + " is local and nobody's address.",
        "A model answered 27 of 40 tasks using 578 joules.",
    )
    return planted, clean


def main() -> int:
    planted, clean = controls()

    missed = [value for value in planted if not scan_text(value, "control")]
    if missed:
        print(f"FAIL the positive control planted {len(planted)} values and the scanner missed "
              f"{len(missed)}: {missed}")
        return 1
    print(f"   positive control: all {len(planted)} planted values were found")

    noise = [hit for text in clean for hit in scan_text(text, "control")]
    if noise:
        print(f"FAIL the negative control flagged clean text: {noise}")
        return 1
    print(f"   negative control: {len(clean)} clean strings produced nothing")

    findings = []
    scanned = 0
    for entry in PUBLISHED:
        path = ROOT / entry
        files = [path] if path.is_file() else sorted(p for p in path.rglob("*") if p.is_file())
        for f in files:
            try:
                text = f.read_text()
            except (OSError, UnicodeDecodeError):
                continue
            scanned += 1
            findings.extend(scan_text(text, str(f.relative_to(ROOT))))

    print(f"   {scanned} published files scanned for {len(patterns())} patterns")
    if findings:
        for where, why, what in findings[:40]:
            print(f"FAIL {where}: {why}: {what!r}")
        print(f"PRIVACY SCAN FAILED: {len(findings)} findings")
        return 1
    print("PRIVACY SCAN PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
