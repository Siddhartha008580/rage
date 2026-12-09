# PDF table extraction

PDF conversion uses OCRia-nano through LiteParse by default for table detection.
OCRia tables are inserted as inline HTML tables, regardless of complexity.
When LiteParse's rendered page Markdown contains a matching HTML table, its
safe table markup and `rowspan`/`colspan` attributes are retained. If no
matching HTML is available, the table is rendered as HTML from OCRia's cells
without inferring merged-cell spans. PDF page headings are also included
inline, so RAG can recover page references without a separate page-index file.
Table metadata is held during conversion for normalization and quality checks,
but no `.tables.json` or `.pages.json` sidecars are written.
When Docling or MinerU provides the page text, extracted OCRia tables replace
matching layout Markdown tables by their cell content. Unmatched tables remain
in the layout output and are reported as conversion warnings rather than
silently being presented as OCRia output.
When a row spans multiple detected columns, cell text is reassigned only when
the PDF word positions and a complete header grid establish the column
boundaries; when nearby column headings are available, their word positions
also guide recovery of merged rows. Only merged rows are rebuilt, and the
original row remains available to the in-memory normalization pipeline.
Captions detected next to a table are retained with the inline table.
Multiline text remains inside its original cell instead of being guessed into
additional rows. Blank row labels are carried forward in the normalized
representation. Sparse detections without multiple rows containing meaningful
values across columns are excluded to avoid emitting vector diagrams as
tables. Unfenced HTTP exchanges and multi-rule ABNF blocks are fenced when
their syntax is unambiguous; other text is left unchanged.

OCRia-nano is the default table extractor. pdfplumber remains available as
an explicit alternative (`PDF_TABLE_BACKEND=pdfplumber`), and OCRia or
Camelot can be used as an optional fallback:

```bash
PDF_TABLE_BACKEND=pdfplumber python src/ingest.py --source medical/d1.pdf
PDF_TABLE_BACKEND=pdfplumber PDF_TABLE_FALLBACK=ocria python src/ingest.py --source medical/d1.pdf
PDF_TABLE_BACKEND=pdfplumber PDF_TABLE_FALLBACK=camelot python src/ingest.py --source medical/d1.pdf
```

Camelot is a local, free parser for text-based PDFs; it does not perform OCR
and will not recover tables from scanned pages by itself. OCRia is provided
locally by LiteParse. Install its model package once before ingestion:

```bash
lit models pull ocria-nano
```

The package is about 60–75 MB. Fallback tables are merged with the selected
primary backend and errors are recorded as conversion warnings.

The LiteParse package is Apache-2.0 licensed, but OCRia-nano model weights and
configuration files use a separate restricted license. Review the
[OCRia-nano model license](https://huggingface.co/llamaindex/OCRia-nano-1/blob/main/LICENSE)
for commercial-use and competing-service restrictions before deployment.

Camelot is included in `requirements.txt`. Install it in the Python environment
used by ingestion before enabling that fallback:

```bash
python -m pip install "camelot-py>=2.0,<3"
```

Unstructured remains available for the optional `PDF_OCR_BACKEND=unstructured`
image-OCR mode; it is no longer used for table extraction:

```bash
python -m pip install "unstructured[pdf]>=0.18.32"
```

On Ubuntu/Debian, the PDF inference stack also needs the OpenGL runtime
library. Install it in the system environment used for ingestion:

```bash
sudo apt-get update
sudo apt-get install -y libgl1
```

Install Tesseract when OCR is needed:

```bash
sudo apt-get install -y tesseract-ocr
```

The backend configuration is included in output naming, so changing a setting
produces a distinct conversion output. No cloud API is used by these local
options.

## Docling and MinerU page extraction

Docling is the default PDF text and layout extractor for every page. MinerU is
enabled by default as a fallback when Docling cannot produce Markdown. PyMuPDF
is used only for low-level page and rendering utilities, not to extract PDF
content. If both layout engines fail on a page, conversion fails with the page
number rather than silently using the lower-quality text path.

```bash
# Use MinerU as the all-page primary extractor
DOCLING_ENABLED=0 python src/ingest.py --source medical/d1.pdf

# Enable OCR in Docling
DOCLING_OCR=1 python src/ingest.py
```

Docling OCR is disabled by default. MinerU receives one-page PDF copies, has a
configurable timeout, and its Markdown passes through native hyperlink
re-injection. `MINERU_TIER` accepts
`flash`, `basic`, `standard` (default), or `advanced`;
`MINERU_TIMEOUT_SECONDS` defaults to 300 and `MINERU_MAX_PAGES` defaults to 20.
The first use may download model weights. Backend and OCR settings are included
in output naming, so changing them causes a distinct conversion output.
At least one of Docling or MinerU must be enabled; disabling both is an explicit
error rather than a silent switch to PyMuPDF text extraction.
