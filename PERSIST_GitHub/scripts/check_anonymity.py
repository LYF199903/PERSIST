from __future__ import annotations

import argparse
import re
from pathlib import Path


TEXT_SUFFIXES = {".py", ".toml", ".yaml", ".yml", ".md", ".txt", ".json", ".jsonl"}
PATTERNS = {
    "credential": re.compile(r"(?i)(api[_-]?key|secret|password)\s*[:=]\s*['\"]?[^\s'\"]+"),
    "email": re.compile(r"[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}", re.I),
    "absolute Windows path": re.compile(r"[A-Za-z]:[\\/]"),
    "home path": re.compile(r"(?i)(/home/[^/\s]+|/Users/[^/\s]+|\\Users\\[^\\\s]+)"),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("root", nargs="?", default=".")
    args = parser.parse_args()
    findings = []
    for path in Path(args.root).rglob("*"):
        if path.resolve() == Path(__file__).resolve():
            continue
        if path.is_file() and path.suffix.lower() in TEXT_SUFFIXES:
            text = path.read_text(encoding="utf-8", errors="replace")
            for label, pattern in PATTERNS.items():
                for match in pattern.finditer(text):
                    line = text.count("\n", 0, match.start()) + 1
                    findings.append(f"{path}:{line}: {label}")
    if findings:
        raise SystemExit("Anonymity scan failed:\n" + "\n".join(findings))
    print("Anonymity scan passed")


if __name__ == "__main__":
    main()
