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
OUTPUT = ROOT / "tool" / "index.html"

PLACEHOLDER = "__LOOKUP_DATA__"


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
    OUTPUT.write_text(template.replace(PLACEHOLDER, payload))

    size_kb = OUTPUT.stat().st_size / 1024
    print(f"Wrote {OUTPUT} ({size_kb:.1f} KB, {len(data['table'])} cells embedded)")

    if PLACEHOLDER in OUTPUT.read_text():
        print("ERROR: placeholder survived the substitution", file=sys.stderr)
        raise SystemExit(1)


if __name__ == "__main__":
    main()
