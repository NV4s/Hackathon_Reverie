"""Inject the lookup table into the screening tool template.

Keeping the data in results/lookup_table.json and injecting it at build time
means the tool cannot drift from the model that produced it. Editing the
numbers by hand is not possible, which is the point.

Usage:
    python src/build_tool.py
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TEMPLATE = ROOT / "src" / "tool_template.html"
LOOKUP = ROOT / "results" / "lookup_table.json"

# Two outputs from one template, so they cannot drift apart.
#
# index.html is a complete standalone document -- the version a judge opens
# from the repository, or a volunteer runs offline from a USB stick.
#
# _artifact.html is the same page as a fragment, for hosts that supply their
# own <!doctype>/<html>/<head> wrapper and would otherwise nest a second one.
OUTPUT = ROOT / "tool" / "index.html"
FRAGMENT_OUTPUT = ROOT / "tool" / "_artifact.html"

PLACEHOLDER = "__LOOKUP_DATA__"

DOCUMENT_OPEN = '<!doctype html>\n<html lang="en">\n<head>\n'
DOCUMENT_MIDDLE = "</head>\n<body>\n"
DOCUMENT_CLOSE = "</body>\n</html>\n"

# Everything up to and including the closing </style> belongs in <head>.
HEAD_END_MARKER = "</style>"


def as_standalone_document(fragment: str) -> str:
    """Wrap the fragment into a valid HTML document.

    The template is written head-first (meta, title, style, then content), so
    the split point is the end of the stylesheet.
    """
    split_at = fragment.index(HEAD_END_MARKER) + len(HEAD_END_MARKER)
    head, body = fragment[:split_at], fragment[split_at:]
    return DOCUMENT_OPEN + head + "\n" + DOCUMENT_MIDDLE + body + DOCUMENT_CLOSE


def main() -> None:
    if not LOOKUP.exists():
        raise FileNotFoundError(
            f"{LOOKUP} not found. Run `python src/export_tool.py` first."
        )

    template = TEMPLATE.read_text()
    if PLACEHOLDER not in template:
        raise RuntimeError(f"{PLACEHOLDER} not found in {TEMPLATE}")

    data = json.loads(LOOKUP.read_text())

    # Compact, and safe to embed in a <script> block.
    payload = json.dumps(data, separators=(",", ":")).replace("</", "<\\/")

    OUTPUT.parent.mkdir(exist_ok=True)
    fragment = template.replace(PLACEHOLDER, payload)

    OUTPUT.write_text(as_standalone_document(fragment))
    FRAGMENT_OUTPUT.write_text(fragment)

    for path in (OUTPUT, FRAGMENT_OUTPUT):
        size_kb = path.stat().st_size / 1024
        print(f"Wrote {path} ({size_kb:.1f} KB, {len(data['table'])} cells embedded)")

        if PLACEHOLDER in path.read_text():
            print(f"ERROR: placeholder survived in {path}", file=sys.stderr)
            raise SystemExit(1)


if __name__ == "__main__":
    main()
