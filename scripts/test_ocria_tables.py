from __future__ import annotations

import argparse
import re
from pathlib import Path


def _table_counts(markdown: str) -> tuple[int, int]:
    html_tables = len(re.findall(r"<table\b", markdown, flags=re.IGNORECASE))
    markdown_tables = 0
    in_table = False
    for line in markdown.splitlines():
        is_table_row = bool(re.match(r"^\s*\|.*\|\s*$", line))
        if is_table_row and not in_table:
            markdown_tables += 1
        in_table = is_table_row
    return html_tables, markdown_tables


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run OCRia-nano-1 on a PDF and save its Markdown for table review."
    )
    parser.add_argument("pdf", type=Path, help="PDF to parse")
    parser.add_argument(
        "--output",
        type=Path,
        help="Markdown output path (default: output/ocria-pilot/<name>.md)",
    )
    parser.add_argument(
        "--baseline",
        type=Path,
        help="Optional Markdown from the current parser; prints table counts for comparison",
    )
    args = parser.parse_args()

    pdf = args.pdf.expanduser().resolve()
    if not pdf.is_file():
        parser.error(f"PDF does not exist: {pdf}")

    try:
        from liteparse import LiteParse, models
    except ImportError as error:
        parser.error(
            "LiteParse is not installed in this Python environment. "
            "Install it with: python -m pip install liteparse "
            f"(import error: {error})"
        )

    models.pull("ocria-nano")
    result = LiteParse(
        ocr_backend="ocria-nano",
        output_format="markdown",
    ).parse(str(pdf))
    markdown = result.text

    project_dir = Path(__file__).resolve().parents[1]
    output = args.output or (
        project_dir / "output" / "ocria-pilot" / f"{pdf.stem}.md"
    )
    output = output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(markdown, encoding="utf-8")

    html_tables, markdown_tables = _table_counts(markdown)
    print(f"OCRia-nano output: {output}")
    print(f"Tables found: {html_tables} HTML, {markdown_tables} Markdown")

    if args.baseline:
        baseline_path = args.baseline.expanduser().resolve()
        baseline = baseline_path.read_text(encoding="utf-8")
        base_html, base_markdown = _table_counts(baseline)
        print(
            f"Baseline ({baseline_path}): "
            f"{base_html} HTML, {base_markdown} Markdown tables"
        )
        print("Compare the saved Markdown for table structure and cell accuracy.")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
