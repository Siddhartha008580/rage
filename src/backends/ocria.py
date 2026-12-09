from __future__ import annotations

from html import escape
from html.parser import HTMLParser
import importlib
from pathlib import Path
import re
from typing import Any


class _TableMarkupParser(HTMLParser):
    _allowed_tags = {
        "b", "br", "caption", "col", "colgroup", "div", "em", "i", "p",
        "span", "sub", "sup", "strong", "table", "tbody", "td", "tfoot",
        "th", "thead", "tr",
    }
    _void_tags = {"br", "col"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.markup: list[str] = []
        self.cells: list[str] = []
        self._cell_text: list[str] | None = None
        self._stack: list[str] = []
        self.table_count = 0
        self.valid = True

    def handle_starttag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        tag = tag.lower()
        if tag not in self._allowed_tags:
            self.valid = False
            return

        rendered_attrs = []
        for name, value in attrs:
            name = name.lower()
            if name in {"rowspan", "colspan"} and tag in {"td", "th"}:
                try:
                    span = int(value or "")
                except ValueError:
                    self.valid = False
                    return
                if span < 1:
                    self.valid = False
                    return
                rendered_attrs.append(f' {name}="{span}"')
            elif (
                name == "scope"
                and tag == "th"
                and value in {"row", "col", "rowgroup", "colgroup"}
            ):
                rendered_attrs.append(f' scope="{escape(value, quote=True)}"')
            # Unknown attributes are silently stripped, not rejected.

        if tag == "table":
            self.table_count += 1
            if self.table_count > 1:
                self.valid = False
                return
        elif tag in {"td", "th"}:
            if self._cell_text is not None:
                self.valid = False
                return
            self._cell_text = []
        elif tag == "br" and self._cell_text is not None:
            self._cell_text.append(" ")

        self.markup.append(f"<{tag}{''.join(rendered_attrs)}>")
        if tag not in self._void_tags:
            self._stack.append(tag)

    def handle_startendtag(
        self, tag: str, attrs: list[tuple[str, str | None]]
    ) -> None:
        self.handle_starttag(tag, attrs)
        if tag.lower() not in self._void_tags:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if (
            tag not in self._allowed_tags
            or tag in self._void_tags
            or not self._stack
            or self._stack[-1] != tag
        ):
            self.valid = False
            return

        self._stack.pop()
        self.markup.append(f"</{tag}>")
        if tag in {"td", "th"}:
            if self._cell_text is None:
                self.valid = False
                return
            self.cells.append(" ".join("".join(self._cell_text).split()))
            self._cell_text = None

    def handle_data(self, data: str) -> None:
        self.markup.append(escape(data))
        if self._cell_text is not None:
            self._cell_text.append(data)

    def handle_comment(self, _data: str) -> None:
        del _data
        # Silently strip comments; do not invalidate the table.

    def handle_decl(self, _decl: str) -> None:
        del _decl
        self.valid = False

    def unknown_decl(self, _data: str) -> None:
        del _data
        self.valid = False


_HTML_TABLE_RE = re.compile(r"<table\b[^>]*>.*?</table\s*>", re.IGNORECASE | re.DOTALL)


def _normalized_cell_text(value: str) -> str:
    return " ".join(value.split()).casefold()


def _is_subsequence(needle: list[str], haystack: list[str]) -> bool:
    """Return True if `needle` is an ordered subsequence of `haystack`."""
    if not needle:
        return False
    index = 0
    for item in haystack:
        if item == needle[index]:
            index += 1
            if index == len(needle):
                return True
    return False


def _page_html_tables(markdown: str) -> list[tuple[str, list[str]]]:
    tables = []
    for match in _HTML_TABLE_RE.finditer(markdown):
        parser = _TableMarkupParser()
        parser.feed(match.group())
        parser.close()
        if (
            not parser.valid
            or parser.table_count != 1
            or parser._stack
            or parser._cell_text is not None
        ):
            continue
        tables.append(
            (
                "".join(parser.markup),
                [
                    _normalized_cell_text(cell)
                    for cell in parser.cells
                    if _normalized_cell_text(cell)
                ],
            )
        )
    return tables


def _take_matching_html_table(
    rows: list[list[str | None]],
    candidates: list[tuple[str, list[str]]],
) -> str | None:
    """Match a block's rows to an HTML table on the same page."""
    cell_text = [
        _normalized_cell_text(cell or "")
        for row in rows
        for cell in row
        if _normalized_cell_text(cell or "")
    ]
    if not cell_text:
        return None

    exact_matches: list[tuple[int, str, list[str]]] = []
    for index, (markup, candidate_cells) in enumerate(candidates):
        if cell_text == candidate_cells:
            exact_matches.append((index, markup, candidate_cells))
    if exact_matches:
        # Prefer native merged-cell markup when multiple HTML tables flatten
        # to the same block cell sequence.
        index, markup, _ = max(
            exact_matches,
            key=lambda match: len(re.findall(
                r"\b(?:rowspan|colspan)\s*=", match[1], re.IGNORECASE
            )),
        )
        candidates.pop(index)
        return markup

    for index, (markup, candidate_cells) in enumerate(candidates):
        if (
            len(candidate_cells) >= 2
            and len(candidate_cells) >= len(cell_text) * 0.4
            and _is_subsequence(candidate_cells, cell_text)
        ):
            candidates.pop(index)
            return markup

    if candidates:
        return candidates.pop(0)[0]

    return None


def extract_tables_by_page(
    source: Path,
    pages: set[int] | None,
    warnings: list[str],
) -> dict[int, list[dict[str, Any]]]:
    if pages == set():
        return {}

    import pymupdf

    with pymupdf.open(source) as document:
        page_count = len(document)

    selected_pages = (
        None
        if pages is None
        else sorted(page for page in pages if 0 <= page < page_count)
    )
    if selected_pages == []:
        return {}

    try:
        liteparse = importlib.import_module("liteparse")
    except ImportError as error:
        raise RuntimeError(
            "OCRia table extraction requires LiteParse; install "
            '"liteparse>=2.21.3,<3"'
        ) from error

    try:
        parser = liteparse.LiteParse(
            ocr_backend="ocria-nano",
            output_format="markdown",
            extract_blocks=True,
            max_pages=page_count,
            target_pages=(
                ",".join(str(page + 1) for page in selected_pages)
                if selected_pages is not None
                else None
            ),
            num_workers=1,
            quiet=True,
        )
        result = parser.parse(str(source))
    except Exception as error:
        raise RuntimeError(
            "OCRia table extraction failed; ensure its model package is "
            f"installed with `lit models pull ocria-nano`: {error}"
        ) from error

    for page_error in result.page_errors:
        warnings.append(
            f"OCRia failed on PDF page {page_error.page_num}: "
            f"{page_error.message}"
        )

    tables_by_page: dict[int, list[dict[str, Any]]] = {}
    for page in result.pages:
        page_index = page.page_num - 1
        if selected_pages is not None and page_index not in selected_pages:
            continue
        html_tables = _page_html_tables(page.markdown or "")
        for block in page.blocks or []:
            if block.kind != "table":
                continue
            if block.bbox is None:
                warnings.append(
                    f"OCRia table on PDF page {page.page_num} had no "
                    "usable coordinates and was skipped"
                )
                continue
            rows = []
            if block.header:
                rows.append([cell.text for cell in block.header])
            rows.extend(
                [[cell.text for cell in row] for row in (block.rows or [])]
            )
            if not rows or not any(
                any(cell.strip() for cell in row) for row in rows
            ):
                warnings.append(
                    f"OCRia table on PDF page {page.page_num} had no "
                    "readable rows and was skipped"
                )
                continue

            bbox = block.bbox
            page_tables = tables_by_page.setdefault(page_index, [])
            page_tables.append(
                {
                    "bbox": (
                        bbox.x,
                        bbox.y,
                        bbox.x + bbox.width,
                        bbox.y + bbox.height,
                    ),
                    "page_height": page.height,
                    "rows": rows,
                    "html": _take_matching_html_table(rows, html_tables),
                    "table_index": len(page_tables) + 1,
                    "extractor": "ocria",
                }
            )
    return tables_by_page


def debug_page(source: Path, page_index: int) -> None:
    """Diagnostic: print what OCRIA produces for one page."""
    import pymupdf

    with pymupdf.open(source) as doc:
        page_count = len(doc)

    try:
        liteparse = importlib.import_module("liteparse")
    except ImportError as error:
        raise RuntimeError(
            "LiteParse not installed; pip install 'liteparse>=2.21.3,<3'"
        ) from error

    parser = liteparse.LiteParse(
        ocr_backend="ocria-nano",
        output_format="markdown",
        extract_blocks=True,
        max_pages=page_count,
        target_pages=str(page_index + 1),
        num_workers=1,
        quiet=True,
    )
    result = parser.parse(str(source))

    for page in result.pages:
        if page.page_num - 1 != page_index:
            continue
        markdown = page.markdown or ""
        html_matches = list(_HTML_TABLE_RE.finditer(markdown))
        print(
            f"Page {page.page_num}: {len(html_matches)} HTML tables "
            f"in markdown"
        )

        parsed_html: list[tuple[str, list[str]]] = []
        for i, match in enumerate(html_matches, 1):
            p = _TableMarkupParser()
            p.feed(match.group())
            p.close()
            ok = (
                p.valid
                and p.table_count == 1
                and not p._stack
                and p._cell_text is None
            )
            status = "VALID" if ok else "INVALID"
            print(
                f"  HTML table {i}: {status}  cells={len(p.cells)}  "
                f"head={match.group()[:120]}"
            )
            if ok:
                parsed_html.append(
                    (
                        "".join(p.markup),
                        [
                            _normalized_cell_text(c)
                            for c in p.cells
                            if _normalized_cell_text(c)
                        ],
                    )
                )

        tables = [b for b in (page.blocks or []) if b.kind == "table"]
        print(f"  Blocks: {len(tables)} table blocks")
        for i, block in enumerate(tables, 1):
            rows = []
            if block.header:
                rows.append([cell.text for cell in block.header])
            rows.extend(
                [[cell.text for cell in row] for row in (block.rows or [])]
            )
            matched = _take_matching_html_table(rows, parsed_html)
            print(
                f"  Block {i}: rows={len(rows)} "
                f"html={'MATCHED' if matched else 'NONE'}"
            )
