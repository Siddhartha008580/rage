"""rag.py — chunk + index + retrieve for the ingest pipeline.
Chunking: content-type-aware, discourse-preserving & parser-fault-tolerant.
  - prose: section/page parents with syntactic, list-aware overlapping child windows,
           stateful paragraph/clause hierarchy tracking ((a)(1)(i)(A)),
           hard section/amendment boundaries, and cross-page sentence stitching
  - table: whole markdown table as one chunk (with cross-page caption/header recovery,
           multi-page table row stitching, unit-row merging, and table footnote capture)
  - table_row: one self-describing chunk per data row (linked to parent table + footnotes)
Usage:
  python src/rag.py chunks                    # preview, no embedding
  python src/rag.py build                     # embed + persist
    python src/rag.py add                       # incrementally sync sources
    python src/rag.py delete source.pdf         # remove one source
  python src/rag.py query "question"
  python src/rag.py query "question" --table  # tables/table_rows only
  python src/rag.py query "question" --page 9
  python src/rag.py stats
  python src/rag.py inspect <chunk_id>
"""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import sys
import tempfile
import threading
import time
from typing import Any, Iterator
try:
    import fcntl
except ImportError:
    fcntl = None
try:
    from .ingest_fixes import build_page_index
    from .spectrag import (
        ChunkGraph,
        build_chunk_graph,
        generate_utility_questions,
        load_utility_questions,
    )
except ImportError:
    from ingest_fixes import build_page_index
    from spectrag import (
        ChunkGraph,
        build_chunk_graph,
        generate_utility_questions,
        load_utility_questions,
    )
DEFAULT_OUTPUT = Path(os.environ.get("RAG_OUTPUT_DIR", "output"))
DEFAULT_INDEX = Path(os.environ.get("RAG_INDEX_DIR", "index"))
COLLECTION = "documents"
INDEX_MANIFEST = "index_manifest.json"
CORPUS_MANIFEST = "corpus_manifest.json"
EMBED_MODEL = "BAAI/bge-base-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
PARENT_MAX_TOKENS = 900
CHILD_MAX_TOKENS = 260
CHILD_OVERLAP_TOKENS = 55
EMBED_BATCH_SIZE = int(os.environ.get("RAG_EMBED_BATCH_SIZE", "32"))
CHROMA_UPSERT_BATCH_SIZE = int(os.environ.get("RAG_CHROMA_BATCH_SIZE", "1024"))
MAX_GRAPH_CHUNKS = int(os.environ.get("RAG_MAX_GRAPH_CHUNKS", "100000"))
MAX_MANIFEST_SECTIONS = 120
MAX_MANIFEST_TABLES = 100
MAX_CHUNKS_JSON_CACHE_BYTES = int(
    os.environ.get("RAG_MAX_CHUNKS_JSON_CACHE_BYTES", str(50 * 1024 * 1024))
)
SQLITE_PARAM_BATCH = 450
INDEX_VERSION = "v5"
SQLITE_BUSY_TIMEOUT_MS = 30000
XREF_EXTRACT_RE = re.compile(
    r"\b(?:refer(?:s|red)?\s+to|see|per|as\s+(?:defined|specified|described)\s+in|"
    r"subject\s+to|in\s+accordance\s+with|cross[- ]refer(?:ence|s|enced)?\s+to)\s+"
    r"(?:(?P<target_kind>Section|Table|Exhibit|Figure|Appendix|Annex|Schedule|"
    r"Clause|Rule|Item|Part|Article)\s+(?P<target_id>[\w.\-()]+)|"
    r"§+\s*(?P<section_id>[\w.\-()]+))"
    r"(?P<tail>[^\n]{0,200})",
    re.IGNORECASE,
)
XREF_NAME_FIRST_RE = re.compile(
    r"(?:refer\s+to|see|per|as\s+(?:defined|specified|described)\s+in)\s+"
    r"(?:the\s+)?"
    r"(?P<target_name>[A-Z][A-Za-z\s&/\-]{1,80}?)\s+"
    r"[Ss]ection\s+"
    r"(?:of|in|from)\s+"
    r"(?:the\s+)?"
    r"(?:package\s+insert|label|labeling|prescribing\s+information|documentation)\s+"
    r"(?:for|of)\s+"
    r"(?P<target_doc>[A-Za-z0-9_.\-]+)",
    re.IGNORECASE,
)
_ID_PATTERNS: list[tuple[re.Pattern[str], str]] = [
    (
        re.compile(
            r"(?P<name>[A-Z][A-Za-z\s&/\-]{1,80}?)\s+[Ss]ection\s+of\s+"
            r"(?:the\s+)?(?:package insert|label|labeling|prescribing information|documentation)\s+"
            r"(?:for|of)\s+(?P<doc>[A-Za-z0-9_.\-]+)",
            re.IGNORECASE,
        ),
        "name_section_doc",
    ),
    (
        re.compile(
            r"(?P<name>[A-Z][A-Za-z\s&/\-]{1,80}?)\s+"
            r"\(\s*(?P<num>\d+(?:\.\d+)+)\s*\)",
            re.IGNORECASE,
        ),
        "name_paren",
    ),
    (
        re.compile(
            r"(?P<kind>Section|Table|Exhibit|Figure|Appendix|Annex|Schedule|"
            r"Clause|Rule|Item|Part|Article)\s+(?P<id>[\w.\-()]+)"
            r"|§+\s*(?P<sid>[\w.\-()]+)",
            re.IGNORECASE,
        ),
        "kind_id",
    ),
    (
        re.compile(r"\(\s*(?P<num>\d+(?:\.\d+)+)\s*\)"),
        "bare_paren",
    ),
    (
        re.compile(
            r"(?:the\s+)?(?P<target_name>[A-Z][A-Za-z\s&/\-]{1,80}?)\s+"
            r"[Ss]ection\s+(?:of|in|from)\s+(?:the\s+)?"
            r"(?:package insert|label|labeling|prescribing information|"
            r"documentation)\s+(?:for|of)\s+"
            r"(?P<target_doc>[A-Za-z0-9_.\-]+)",
            re.IGNORECASE,
        ),
        "name_first",
    ),
    (
        re.compile(
            r"(?:package insert|label|labeling|prescribing information|"
            r"documentation)\s+(?:for|of)\s+(?P<doc>[A-Za-z0-9_.\-]+)",
            re.IGNORECASE,
        ),
        "named_doc",
    ),
]
_ANCHOR_RE = re.compile(
    r"(?:refer(?:s|red|ring)?\s+to|see|per|as\s+"
    r"(?:defined|specified|described|noted)\s+in|subject\s+to|"
    r"in\s+accordance\s+with|pursuant\s+to|"
    r"cross[- ]refer(?:ence|s|enced)?\s+to)",
    re.IGNORECASE,
)
_ANCHOR_WINDOW_CHARS = 140
XREF_DOCUMENT_RE = re.compile(
    r"\b(?:in|of|for)\s+(?P<target_doc>[A-Za-z0-9_./-]+\."
    r"(?:pdf|docx?|html?|md|txt))\b",
    re.IGNORECASE,
)
XREF_QUERY_INTENT_RE = re.compile(
    r"\b(?:which|what|list|enumerate|all|every)\b.{0,80}?"
    r"\b(?:sections?|parts?|tables?|entries?|items?|references?|clauses?|"
    r"rules?|exhibits?|figures?|appendices?|annexes?|schedules?)\b.{0,140}?"
    r"\b(?:refer|reference|cite|link|mention|point\s+to|direct|invoke|"
    r"incorporate\s+by\s+reference)\b",
    re.IGNORECASE,
)
XREF_QUERY_TARGET_RE = re.compile(
    r"\b(?:refer(?:s|red)?\s+to|references?\s+(?:to\s+)?|"
    r"cite(?:s|d)?\s+|point(?:s|ed)?\s+to|direct(?:s|ed)?\s+to|"
    r"mention(?:s|ed)?\s+|link(?:s|ed)?\s+to)\s*"
    r"(?:(?P<target_kind>Section|Table|Exhibit|Figure|Appendix|Annex|"
    r"Schedule|Clause|Rule|Item|Part|Article)\s+"
    r"(?P<target_id>[\w.\-()]+)|§+\s*(?P<section_id>[\w.\-()]+))",
    re.IGNORECASE,
)
XREF_FOOTNOTE_RE = re.compile(
    r"^\s*(?:footnote|endnote)\s*\d*|\[\s*\d+\s*\]\s*(?:footnote|note)\b",
    re.IGNORECASE | re.MULTILINE,
)
_EMBEDDER_LOCK = threading.RLock()
_CHROMA_LOCK = threading.RLock()
_CACHE_LOCK = threading.RLock()
_BUILD_LOCK = threading.RLock()
_CHROMA_CLIENTS: dict[str, Any] = {}
_FAISS_INDEX_CACHE: dict[str, tuple[int, int, Any]] = {}
_MANIFEST_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CORPUS_MANIFEST_CACHE: dict[str, tuple[float, dict[str, Any]]] = {}
_CHUNKS_BY_ID_CACHE: dict[str, tuple[float, dict[str, dict[str, Any]]]] = {}


@contextmanager
def _index_file_lock(index_dir: Path):
    index_dir.mkdir(parents=True, exist_ok=True)
    with (index_dir / ".index.lock").open("a+") as lock_file:
        if fcntl is not None:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            if fcntl is not None:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)


NOISE_LINE_RE = re.compile(
    r"^(?:"
    r"\d{1,2}/\d{1,2}/\d{2,4}(?:,\s*\d{1,2}:\d{2}(?::\d{2})?\s*(?:[AP]M)?)?"
    r"|VerDate\b.*"
    r"|Jkt\s+\d+.*"
    r"|PO\s+\d+.*"
    r"|Frm\s+\d+.*"
    r"|Fmt\s+\d+.*"
    r"|Sfmt\s+\d+.*"
    r"|[A-Z]:\\(?:FR|GPO|CFR)\\.*"
    r"|Q:\\.*"
    r"|Page\s+\d+\s+of\s+\d+\s*$"
    r")",
    re.IGNORECASE,
)
# Matches CFR / regulatory edition headers regardless of whether § or CFR comes first
CFR_RUNNING_HEADER_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*{1,2})?(?:"
    r"§+\s*\d+(?:\.[A-Za-z0-9\-()]+)*\s+\d+\s+CFR\s+Ch\.\s*[IVXLC0-9]+.*"
    r"|\d+\s+CFR\s+Ch\.\s*[IVXLC0-9]+(?:\s*\([^)\n]*Edition\))?(?:\s+§+\s*\d+(?:\.[A-Za-z0-9\-()]+)*)?"
    r"|\d+\s+CFR\s+Part\s+\d+(?:\s*\([^)\n]*Edition\))?"
    r")(?:\*{1,2})?\s*$",
    re.IGNORECASE,
)
# Matches agency / publication running headers at top/bottom of pages
PAGE_EDGE_AGENCY_HEADER_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*{1,2})?(?:"
    r"Food\s+and\s+Drug\s+Administration,\s*HHS"
    r"|Environmental\s+Protection\s+Agency"
    r"|Department\s+of\s+Health\s+and\s+Human\s+Services"
    r"|Department\s+of\s+the\s+Treasury"
    r"|Department\s+of\s+Labor"
    r"|Department\s+of\s+Commerce"
    r"|Department\s+of\s+Transportation"
    r"|Securities\s+and\s+Exchange\s+Commission"
    r"|Federal\s+Register\s*/\s*Vol\.\s*\d+.*"
    r")(?:\s+§+\s*\d+(?:\.[A-Za-z0-9\-()]+)*)?(?:\*{1,2})?\s*$",
    re.IGNORECASE,
)
# Bare section number or standalone page number at the top/bottom edge of a page
PAGE_EDGE_BARE_SECTION_RE = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*{1,2})?(?:"
    r"§+\s*\d+(?:\.[A-Za-z0-9\-]+)+"
    r"|\d{1,4}"
    r")(?:\*{1,2})?\s*$"
)
TOC_LINK_RE = re.compile(
    r"^<u>\s*table\s+of\s+contents\s*</u>$", re.IGNORECASE
)
TOC_DOT_LEADER_RE = re.compile(r"\.{4,}\s*\d+\s*$")
INLINE_TAG_RE = re.compile(
    r"</?(?:sup|sub|mark|u|em|b|strong|span|div)>", re.IGNORECASE
)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$", re.MULTILINE)
MD_EMPHASIS_STRIP_RE = re.compile(r"^[\s*_`~]+|[\s*_`~]+$")
BOLD_LINE_RE = re.compile(r"^(?:\*\*|__)\s*\S.*?\S\s*(?:\*\*|__)$")
DECIMAL_OUTLINE_RE = re.compile(
    r"^(\d{1,3}(?:\.\d{1,3})+)\b[\s.:–—\-]+([A-Z0-9][^\n]{2,140})$"
)
NAMED_STRUCTURAL_HEADING_RE = re.compile(
    r"^((?:Section|Article|Chapter|Part|Subpart|Appendix|Annex|Schedule|Exhibit|Rule|Item|Clause)\s+"
    r"[A-Za-z0-9]+(?:\.[A-Za-z0-9\-()]+)*|§+\s*\d+(?:\.[A-Za-z0-9\-()]+)*)"
    r"(?:[\s.:–—\-]+([A-Z0-9][^\n]{1,145}))?\.?$",
    re.IGNORECASE,
)
# Matches inline bold/plain section headings where paragraph (a) or body text starts on the same line:
# e.g. "**§ 73.85 Caramel.** (a) *Identity.* ..." or "§ 175.105 Adhesives. (a) Adhesives may be safely used..."
INLINE_SECTION_WITH_BODY_RE = re.compile(
    r"^\s*(?:\*{1,2})?((?:Section|Article|Rule)\s+\d+(?:\.[A-Za-z0-9\-]+)*|§+\s*\d+(?:\.[A-Za-z0-9\-]+)+)"
    r"[\s.:–—\-]+([^(\n]{2,95}?\.)(?:\*{1,2})?\s+"
    r"(\([a-zA-Z0-9]{1,4}\)\s+\S.*|[A-Z][a-z]+\s+\S.*)$"
)
# Matches regulatory/statutory history, amendment, and authority notes that close a section
AMENDMENT_OR_AUTHORITY_NOTE_RE = re.compile(
    r"^\s*(?:"
    r"\[(?:\d+\s+FR\s+\d+|Amdt\.|CGD\s+|Doc\.\s+No\.|Sec\.|Redesignated\s+at|Added\s+at)[^\]]*\]"
    r"|\((?:Sec\.\s*\d+|5\s+U\.S\.C\.|21\s+U\.S\.C\.|42\s+U\.S\.C\.|Pub\.\s*L\.)[^)]*\)"
    r"|(?:Authority|Source|Effective\s+Date\s+Note|Editorial\s+Note|Cross\s+Reference)\s*:\s*\S+"
    r")\s*$",
    re.IGNORECASE,
)
MAJOR_OUTLINE_RE = re.compile(
    r"^((?:\d{1,2}|[IVXLC]{1,5})\.?)\s+([A-Z][^\n]{2,120})$"
)
SENTENCE_END_RE = re.compile(r"[.;!?]\s*$")
INCOMPLETE_PAGE_TAIL_RE = re.compile(
    r"[,:;–—\-(\[/]\s*$|\b(?:and|or|to|of|in|for|with|by|that|which|than|as|if|unless|except)\s*$",
    re.IGNORECASE,
)
HEADING_WRAP_TRAILERS = (
    " and",
    " or",
    " for",
    " with",
    " in",
    " of",
    " to",
    " by",
    " on",
    " at",
    " from",
    ":",
    "-",
    "–",
    "—",
    "/",
)
TABLE_ROW_RE = re.compile(r"^\s*\|.*\|\s*$")
TABLE_SEP_RE = re.compile(r"^\s*\|(?:\s*:?-+:?\s*\|)+\s*$")
ESCAPED_PIPE_SPLIT_RE = re.compile(r"(?<!\\)\|")
GENERIC_HEADER_RE = re.compile(
    r"^(?:col(?:umn)?\s*\d+|field\s*\d+|unnamed:\s*\d+|c\d+|none|-+)?$",
    re.IGNORECASE,
)
UNIT_CELL_RE = re.compile(
    r"^\s*(?:\([^()\n]{1,30}\)|\[[^\[\]\n]{1,30}\]|(?:in\s+)?(?:\$|%|bps|ms|s|kg|mg|g|L|mL|Hz|kHz|MHz|GHz|W|kW|MW|V|mV|A|mA|°C|°F|K|ppm|ppb|thousands|millions|billions))\s*$",
    re.IGNORECASE,
)
TOKEN_SPAN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)
CAPTION_RE = re.compile(
    r"^\s*\*{0,2}((?:(?:Appendix\s+)?Table|Exhibit|Figure|Schedule|Matrix|Chart)\s+"
    r"(?:[A-Z0-9]+(?:\.[A-Za-z0-9\-]+)*|[IVXLC]+)\b[^\n]*?)\*{0,2}\s*$",
    re.IGNORECASE,
)
SCALE_UNIT_LINE_RE = re.compile(
    r"^\s*[\*(\[]*\s*(?:in\s+(?:thousands|millions|billions|percent|percentages)|"
    r"amounts?\s+in\b|values?\s+in\b|figures?\s+in\b|all\s+data\s+in\b|units?\s*:|"
    r"\$\s*in\s+(?:thousands|millions|billions)|except\s+per\s+share)\b[^\n]{0,100}[\*)\]]*\s*$",
    re.IGNORECASE,
)
TABLE_FOOTNOTE_LINE_RE = re.compile(
    r"^\s*(?:[*†‡§#]{1,3}|\(\d{1,2}\)|\[\d{1,2}\]|\d{1,2}/|"
    r"\([a-z]\)|Note\s*:|Notes\s*:|Source\s*:|Abbreviations?\s*:)\s+\S+",
    re.IGNORECASE,
)
LIST_ITEM_START_RE = re.compile(
    r"^\s*(?:[-*•‣▪]|\(\d{1,3}\)|\([a-zA-Z]\)|\([ivxlcIVXLC]{1,5}\)|\d{1,3}[.)]|[a-zA-Z][.)])\s+"
)
# Paragraph / Clause hierarchy markers: e.g. "(a)", "(1)", "(i)", "(A)" at line start or chained "(a)(1)"
LEADING_CLAUSE_CHAIN_RE = re.compile(
    r"^\s*(?:(?:\*{1,2})?(\([a-zA-Z0-9]{1,5}\))(?:\*{1,2})?\s*)+"
)
SINGLE_PAREN_MARKER_RE = re.compile(r"\(([a-zA-Z0-9]{1,5})\)")
INLINE_SUBCLAUSE_AFTER_TITLE_RE = re.compile(
    r"^\s*(?:\*{1,2})?\([a-zA-Z0-9]{1,5}\)(?:\*{1,2})?\s+"
    r"(?:\*{1,2}[^*\n]{2,60}?\.\*{1,2}|[A-Z][A-Za-z0-9\s,\-]{1,50}?\.)\s+"
    r"(\((?:\d{1,3}|[ivxlc]{1,5}|[A-Z])\))\s+\S"
)
ROMAN_LOWER_SET = frozenset(
    {
        "i", "ii", "iii", "iv", "v", "vi", "vii", "viii", "ix", "x",
        "xi", "xii", "xiii", "xiv", "xv", "xvi", "xvii", "xviii", "xix", "xx",
    }
)
ROMAN_UPPER_SET = frozenset(s.upper() for s in ROMAN_LOWER_SET)
DISCOURSE_CONTINUATION_RE = re.compile(
    r"^\s*(?:However|Provided\s+that|Except|Unless|Notwithstanding|Furthermore|"
    r"Moreover|In\s+addition|Specifically|For\s+example|Note\s*:|Caution\s*:|Warning\s*:)\b",
    re.IGNORECASE,
)
ABBREVIATIONS = frozenset(
    {
        "mr", "mrs", "ms", "dr", "prof", "sr", "jr", "st", "fig", "figs",
        "eq", "eqs", "sec", "secs", "art", "no", "nos", "vol", "vols",
        "pp", "ch", "pt", "dept", "est", "approx", "min", "max", "avg",
        "vs", "v", "etc", "al", "eg", "ie", "cf", "inc", "ltd", "co", "corp",
    }
)
FTS_TERM_RE = re.compile(r"[A-Za-z0-9]+(?:[.\-/][A-Za-z0-9]+)*", re.UNICODE)
FTS_STOPWORDS = {
    "a", "about", "above", "after", "again", "against", "all", "am", "an",
    "and", "any", "are", "as", "at", "be", "because", "been", "before",
    "being", "below", "between", "both", "but", "by", "can", "could", "did",
    "do", "does", "doing", "down", "during", "each", "few", "for", "from",
    "further", "had", "has", "have", "having", "he", "her", "here", "hers",
    "herself", "him", "himself", "his", "how", "i", "if", "in", "into", "is",
    "it", "its", "itself", "just", "me", "more", "most", "my", "myself",
    "no", "nor", "not", "now", "of", "off", "on", "once", "only", "or",
    "other", "our", "ours", "ourselves", "out", "over", "own", "same", "she",
    "should", "so", "some", "such", "than", "that", "the", "their", "theirs",
    "them", "themselves", "then", "there", "these", "they", "this", "those",
    "through", "to", "too", "under", "until", "up", "very", "was", "we",
    "were", "what", "when", "where", "which", "while", "who", "whom", "why",
    "will", "with", "would", "you", "your", "yours", "yourself", "yourselves",
}


# ---------------------------------------------------------------- atomic I/O & SQLite helpers
def _atomic_write_text(target_path: Path, content: str) -> None:
    """Write text atomically via a temporary file + fsync + os.replace."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=str(target_path.parent),
            prefix=f".{target_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            tmp_path = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    finally:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def _atomic_write_json(target_path: Path, payload: Any) -> None:
    """Serialize JSON atomically so concurrent readers never observe partial files."""
    _atomic_write_text(
        target_path,
        json.dumps(payload, indent=2, ensure_ascii=False) + "\n",
    )


def _connect_sqlite(
    db_path: Path,
    *,
    readonly: bool = False,
) -> sqlite3.Connection:
    """Open a SQLite connection configured for concurrent multi-threaded access."""
    if readonly:
        uri = f"{db_path.resolve().as_uri()}?mode=ro"
        conn = sqlite3.connect(
            uri,
            uri=True,
            timeout=SQLITE_BUSY_TIMEOUT_MS / 1000.0,
            check_same_thread=False,
        )
    else:
        conn = sqlite3.connect(
            str(db_path),
            timeout=SQLITE_BUSY_TIMEOUT_MS / 1000.0,
            check_same_thread=False,
        )
    conn.execute(f"PRAGMA busy_timeout={SQLITE_BUSY_TIMEOUT_MS};")
    conn.execute("PRAGMA temp_store=MEMORY;")
    if not readonly:
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
        except sqlite3.OperationalError:
            pass
    return conn


@contextmanager
def _sqlite_session(
    db_path: Path,
    *,
    readonly: bool = False,
) -> Iterator[sqlite3.Connection]:
    """Context manager that commits/rolls back and deterministically closes the SQLite connection."""
    conn = _connect_sqlite(db_path, readonly=readonly)
    try:
        if readonly:
            yield conn
        else:
            with conn:
                yield conn
    finally:
        conn.close()


def _get_chroma_client(index_dir: Path, *, reset: bool = False) -> Any:
    """Return a thread-safe cached ChromaDB PersistentClient for index_dir."""
    import chromadb
    key = str(index_dir.resolve())
    with _CHROMA_LOCK:
        if reset or key not in _CHROMA_CLIENTS:
            _CHROMA_CLIENTS[key] = chromadb.PersistentClient(path=str(index_dir))
        return _CHROMA_CLIENTS[key]


# ---------------------------------------------------------------- noise & running headers
def _is_running_header_line(
    plain: str,
    *,
    is_page_edge: bool = False,
    active_headings_lower: set[str] | None = None,
) -> bool:
    """Return True if a line is a running page header, edition banner, or printer artifact."""
    if not plain:
        return False
    if NOISE_LINE_RE.match(plain) or CFR_RUNNING_HEADER_RE.match(plain):
        return True
    if PAGE_EDGE_AGENCY_HEADER_RE.match(plain):
        return True
    if is_page_edge:
        if PAGE_EDGE_BARE_SECTION_RE.match(plain):
            return True
        cleaned = _clean_heading_candidate(plain)
        # If a page edge repeats an already-active Subpart/Part/Chapter header verbatim,
        # it is a running header and must not pop the active section off the stack.
        if (
            active_headings_lower
            and cleaned.lower() in active_headings_lower
            and re.match(r"^(?:subpart|part|chapter|title|section)\b", cleaned, re.IGNORECASE)
        ):
            return True
    return False


def strip_noise(
    text: str,
    *,
    active_headings: list[tuple[int, str]] | None = None,
) -> str:
    """Strip printer lines, running page headers, inline HTML tags, and split inline section headers."""
    raw_lines = text.splitlines()
    non_empty_indices = [
        idx for idx, ln in enumerate(raw_lines) if re.sub(r"<[^>]+>", "", ln).strip()
    ]
    edge_indices: set[int] = set()
    if non_empty_indices:
        edge_indices.update(non_empty_indices[:3])
        edge_indices.update(non_empty_indices[-2:])
    active_headings_lower = (
        {h.lower() for _, h in active_headings} if active_headings else set()
    )

    out: list[str] = []
    for idx, line in enumerate(raw_lines):
        plain = re.sub(r"<[^>]+>", "", line).strip()
        if not plain:
            out.append("")
            continue
        if _is_running_header_line(
            plain,
            is_page_edge=(idx in edge_indices),
            active_headings_lower=active_headings_lower,
        ):
            continue
        if plain.lower() == "table of contents":
            continue
        if TOC_LINK_RE.match(line.strip()):
            continue
        clean_line = INLINE_TAG_RE.sub("", line)
        # If an inline section heading has paragraph (a) or body sentences on the same line,
        # split the heading onto its own line so section detection and atom splitting are exact.
        inline_sec = INLINE_SECTION_WITH_BODY_RE.match(clean_line)
        if inline_sec and not TABLE_ROW_RE.match(clean_line):
            sec_id = inline_sec.group(1).strip()
            sec_title = inline_sec.group(2).strip()
            sec_body = inline_sec.group(3).strip()
            if out and out[-1].strip():
                out.append("")
            out.append(f"**{sec_id} {sec_title}**")
            out.append("")
            out.append(sec_body)
            continue
        out.append(clean_line)
    return "\n".join(out).strip()


# ---------------------------------------------------------------- headings & paragraph hierarchy
def _clean_heading_candidate(raw: str) -> str:
    cleaned = INLINE_TAG_RE.sub("", raw).strip()
    cleaned = re.sub(r"^#{1,6}\s*", "", cleaned)
    cleaned = re.sub(r"\*{1,3}|_{1,3}", "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return MD_EMPHASIS_STRIP_RE.sub("", cleaned).strip()


def _upper_ratio(text: str) -> float:
    alpha = [ch for ch in text if ch.isalpha()]
    if not alpha:
        return 0.0
    return sum(1 for ch in alpha if ch.isupper()) / len(alpha)


def _looks_like_wrapped_continuation(line: str) -> bool:
    stripped = line.strip()
    if not stripped or TABLE_ROW_RE.match(stripped) or HEADING_RE.match(stripped):
        return False
    if TOC_DOT_LEADER_RE.search(stripped):
        return False
    cleaned = _clean_heading_candidate(stripped)
    if not cleaned or len(cleaned) > 85:
        return False
    if re.match(r"^(?:\d{1,2}(?:\.\d{1,2})*\b|[-*•]|\([a-zA-Z0-9]{1,4}\))", cleaned):
        return False
    if SENTENCE_END_RE.search(cleaned):
        return False
    return bool(re.match(r"^[A-Z0-9(]", cleaned))


def _detect_heading_line(
    line: str,
    *,
    prev_blank: bool = True,
    next_blank: bool = True,
    active_headings_lower: set[str] | None = None,
) -> tuple[int, str] | None:
    stripped = line.strip()
    if not stripped or TABLE_ROW_RE.match(stripped):
        return None
    if TOC_DOT_LEADER_RE.search(stripped):
        return None
    plain = re.sub(r"<[^>]+>", "", stripped).strip()
    if _is_running_header_line(
        plain, is_page_edge=False, active_headings_lower=active_headings_lower
    ):
        return None

    # 1. Explicit Markdown '#' heading
    md_match = HEADING_RE.match(stripped)
    if md_match:
        level = len(md_match.group(1))
        title = _clean_heading_candidate(md_match.group(2))
        if not title or TOC_DOT_LEADER_RE.search(title):
            return None
        if _is_running_header_line(
            title, is_page_edge=True, active_headings_lower=active_headings_lower
        ):
            return None
        # Normalize level for named structural headings so a '# Subpart A' or '## § 73.1'
        # maintains a consistent hierarchy (Part/Subpart=2, Section/§=3)
        named_md = NAMED_STRUCTURAL_HEADING_RE.match(title)
        if named_md:
            prefix_low = named_md.group(1).strip().lower()
            if prefix_low.startswith(("part", "subpart", "chapter", "article", "appendix", "annex", "schedule", "exhibit")):
                level = 2
            elif prefix_low.startswith(("§", "section", "rule", "item", "clause")):
                level = 3
        return level, title

    if len(stripped) > 180:
        return None
    is_bold_line = bool(BOLD_LINE_RE.match(stripped))
    cleaned = _clean_heading_candidate(stripped)
    if not cleaned or len(cleaned) < 3 or len(cleaned) > 155:
        return None

    # 2. Universal named structural heading: "Section 4.2 ...", "Article IV ...", "§ 240.14a-8 ..."
    # Note: Do NOT require prev_blank=True for explicit named structural headings (§, Section, Subpart, Part, Article)
    # because PDF-to-Markdown converters frequently omit blank lines between Section A's amendment note and Section B.
    named_match = NAMED_STRUCTURAL_HEADING_RE.match(cleaned)
    if named_match:
        prefix_part = named_match.group(1).strip()
        rest_part = (named_match.group(2) or "").strip().rstrip(".")
        words = cleaned.split()
        # A bare "§ 73.1" with no title is only a heading if bounded by blank lines; with a title it is always a heading
        if len(words) <= 22 and (rest_part or (prev_blank and next_blank)):
            if not rest_part or rest_part[0].isupper() or rest_part[0].isdigit() or is_bold_line:
                low_pref = prefix_part.lower()
                if low_pref.startswith(("part", "subpart", "chapter", "article", "appendix", "annex", "schedule", "exhibit")):
                    level = 2
                elif low_pref.startswith("§") or low_pref.startswith("section"):
                    level = 3
                elif "." in prefix_part:
                    level = min(6, 2 + prefix_part.count("."))
                else:
                    level = 3
                full_heading = f"{prefix_part} {rest_part}".strip() if rest_part else prefix_part
                return level, full_heading

    # Other parser-dropped structural headings require prev_blank or bold line
    if not prev_blank and not is_bold_line:
        return None
    if SENTENCE_END_RE.search(cleaned):
        return None

    # 3. Multi-level decimal outline heading: e.g. "1.2 System Architecture"
    dec_match = DECIMAL_OUTLINE_RE.match(cleaned)
    if dec_match:
        sec_num, title_rest = dec_match.group(1), dec_match.group(2).strip()
        words = title_rest.split()
        first_word = re.split(r"[\s,:;()\-/]+", title_rest, maxsplit=1)[0]
        if (
            len(first_word) >= 2
            and first_word[0].isupper()
            and len(words) <= 16
            and (is_bold_line or next_blank or _upper_ratio(title_rest) >= 0.25)
        ):
            segments = sec_num.split(".")
            level = min(6, 1 + len(segments))
            return level, f"{sec_num} {title_rest}"

    # 4. Top-level numbered or Roman numeral heading: e.g. "1 INTRODUCTION", "**2. Overview**"
    maj_match = MAJOR_OUTLINE_RE.match(cleaned)
    if maj_match and prev_blank:
        sec_token = maj_match.group(1).rstrip(".")
        title_rest = maj_match.group(2).strip()
        if len(title_rest.split()) <= 14 and (
            is_bold_line or _upper_ratio(title_rest) >= 0.72
        ):
            return 2, f"{sec_token} {title_rest}"

    # 5. Standalone ALL-CAPS or Bold structural heading bounded by blank lines
    if prev_blank and next_blank and len(cleaned.split()) <= 12:
        alpha_count = sum(1 for ch in cleaned if ch.isalpha())
        if alpha_count >= 3 and _upper_ratio(cleaned) >= 0.85:
            return 2, cleaned
        if is_bold_line and cleaned[0].isupper():
            return 3, cleaned
    return None


def _extract_headings(
    text: str,
    *,
    active_headings: list[tuple[int, str]] | None = None,
) -> list[tuple[int, int, str]]:
    """Extract both Markdown '#' headings and parser-dropped structural headings."""
    lines = text.splitlines(keepends=True)
    offsets = _line_offsets(text)
    headings: list[tuple[int, int, str]] = []
    active_headings_lower = (
        {h.lower() for _, h in active_headings} if active_headings else set()
    )
    i = 0
    while i < len(lines):
        prev_blank = (i == 0) or (not lines[i - 1].strip())
        next_blank = (i + 1 >= len(lines)) or (not lines[i + 1].strip())
        detected = _detect_heading_line(
            lines[i],
            prev_blank=prev_blank,
            next_blank=next_blank,
            active_headings_lower=active_headings_lower,
        )
        if detected is None:
            i += 1
            continue
        level, title = detected
        start_offset = offsets[i]
        # Stitch wrapped multi-line headings (up to 2 continuation lines)
        wraps = 0
        while (
            wraps < 2
            and i + 1 < len(lines)
            and (
                title.lower().endswith(HEADING_WRAP_TRAILERS)
                or (
                    lines[i].strip().startswith("**")
                    and lines[i + 1].strip().startswith("**")
                )
            )
            and _looks_like_wrapped_continuation(lines[i + 1])
            and _detect_heading_line(
                lines[i + 1],
                prev_blank=False,
                next_blank=(i + 2 >= len(lines)) or (not lines[i + 2].strip()),
                active_headings_lower=active_headings_lower,
            )
            is None
        ):
            continuation = _clean_heading_candidate(lines[i + 1])
            if not continuation:
                break
            title = f"{title} {continuation}".strip()
            i += 1
            wraps += 1
        headings.append((start_offset, level, title))
        active_headings_lower.add(title.lower())
        i += 1
    return headings


class _ParagraphTracker:
    """Stateful tracker for nested paragraph/clause markers: (a) -> (1) -> (i) -> (A) -> (I)."""

    def __init__(self, initial_stack: list[tuple[int, str]] | None = None) -> None:
        self.stack: list[tuple[int, str]] = list(initial_stack) if initial_stack else []

    def copy(self) -> "_ParagraphTracker":
        return _ParagraphTracker(self.stack)

    def reset(self) -> None:
        self.stack.clear()

    def _classify_token(self, token: str) -> int | None:
        if not token:
            return None
        if token.isdigit():
            val = int(token)
            return 2 if 1 <= val <= 150 else None
        if token.islower() and token.isalpha():
            # Disambiguate (i), (v), (x): Roman numeral (level 3) vs lowercase letter (level 1)
            if token in ROMAN_LOWER_SET:
                if len(token) > 1:
                    return 3
                # Single char 'i', 'v', 'x':
                has_level2 = any(lvl == 2 for lvl, _ in self.stack)
                has_level3 = any(lvl == 3 for lvl, _ in self.stack)
                last_level1 = next((tok for lvl, tok in reversed(self.stack) if lvl == 1), "")
                expected_prev = {"i": "(h)", "v": "(u)", "x": "(w)"}.get(token, "")
                if has_level3:
                    return 3
                if has_level2 and last_level1 != expected_prev:
                    return 3
                if last_level1 == expected_prev and not has_level2:
                    return 1
                if has_level2:
                    return 3
                return 1
            return 1 if len(token) == 1 else None
        if token.isupper() and token.isalpha():
            if token in ROMAN_UPPER_SET and len(token) > 1:
                return 5
            return 4 if len(token) == 1 else None
        return None

    def _push_marker(self, raw_token: str) -> None:
        level = self._classify_token(raw_token)
        if level is None:
            return
        formatted = f"({raw_token})"
        while self.stack and self.stack[-1][0] >= level:
            self.stack.pop()
        self.stack.append((level, formatted))

    def observe_line(self, line: str) -> bool:
        """Update paragraph stack from a line; return True if a top-level (a)/(b) or (1) marker started."""
        stripped = line.strip()
        if not stripped or TABLE_ROW_RE.match(stripped):
            return False
        chain_match = LEADING_CLAUSE_CHAIN_RE.match(stripped)
        if not chain_match:
            return False
        prefix = chain_match.group(0)
        tokens = [m.group(1) for m in SINGLE_PAREN_MARKER_RE.finditer(prefix)]
        if not tokens:
            return False
        old_top = self.path_str()
        for tok in tokens:
            self._push_marker(tok)
        # Also check if a sub-clause marker follows an italicized paragraph title on the same line:
        # e.g., "(a) *Identity.* (1) The color additive..."
        inline_sub = INLINE_SUBCLAUSE_AFTER_TITLE_RE.match(stripped)
        if inline_sub:
            sub_tok = inline_sub.group(1).strip("()")
            self._push_marker(sub_tok)
        return self.path_str() != old_top

    def path_str(self) -> str:
        """Return compact paragraph coordinate like '(a)(1)(i)'."""
        return "".join(marker for _, marker in self.stack)


# ---------------------------------------------------------------- pages
@dataclass
class PageSpan:
    pdf_page: int
    printed_page: str
    char_start: int
    char_end: int


def load_pages(md_path: Path) -> list[PageSpan]:
    markdown = md_path.read_text(encoding="utf-8")
    data = build_page_index(markdown)
    if not data:
        p = md_path.with_suffix(".pages.json")
        if not p.is_file():
            return []
        data = json.loads(p.read_text(encoding="utf-8"))
    return [
        PageSpan(
            pdf_page=int(it["pdf_page"]),
            printed_page=str(it.get("printed_page") or ""),
            char_start=int(it["char_start"]),
            char_end=int(it["char_end"]),
        )
        for it in data
    ]


def _normalize_source_filename(raw_name: str) -> str:
    """Normalize source file names across conversion naming conventions."""
    cleaned = Path(str(raw_name).strip().replace("\\", "/")).name
    # Strip converter hash suffixes like "doc--a1b2c3d4.pdf" or "doc--a1b2c3d4"
    cleaned = re.sub(r"--[0-9a-fA-F]{6,32}(?=\.[A-Za-z0-9]+$|$)", "", cleaned)
    if not Path(cleaned).suffix:
        cleaned += ".pdf"
    return cleaned


def source_name(md_path: Path) -> str:
    t = md_path.with_suffix(".tables.json")
    if t.is_file():
        try:
            raw_src = json.loads(t.read_text(encoding="utf-8")).get("source_file")
            if isinstance(raw_src, str) and raw_src.strip():
                return _normalize_source_filename(raw_src)
        except json.JSONDecodeError:
            pass
    stem_base = md_path.stem.split("--")[0]
    return _normalize_source_filename(stem_base + ".pdf")


def _document_id(md_path: Path, output_dir: Path) -> str:
    relative_path = md_path.relative_to(output_dir).as_posix()
    return hashlib.sha256(relative_path.encode("utf-8")).hexdigest()[:12]


def _source_fingerprint(md_path: Path) -> str:
    digest = hashlib.sha256()
    for path in (
        md_path,
        md_path.with_suffix(".pages.json"),
        md_path.with_suffix(".tables.json"),
    ):
        digest.update(path.name.encode("utf-8"))
        if path.is_file():
            digest.update(b"\0")
            digest.update(path.read_bytes())
        else:
            digest.update(b"\1")
    return digest.hexdigest()


def _resolve_ledger_output_path(ledger_path: Path, output_rel: str) -> Path:
    """Resolve an output path recorded in converted.jsonl across directory layouts."""
    candidate = Path(output_rel)
    if candidate.is_absolute():
        return candidate.resolve()
    ledger_dir = ledger_path.resolve().parent
    for base in (ledger_dir, ledger_dir.parent, Path.cwd().resolve()):
        resolved = (base / candidate).resolve()
        if resolved.exists():
            return resolved
    return (ledger_dir / candidate).resolve()


def select_markdown_files(output_dir: Path) -> list[Path]:
    candidates = sorted(
        path
        for path in output_dir.rglob("*.md")
        if ".progress" not in path.parts
    )
    grouped: dict[str, list[Path]] = {}
    for path in candidates:
        relative = path.relative_to(output_dir)
        source = (relative.parent / source_name(path)).as_posix()
        grouped.setdefault(source, []).append(path)
    ledger_path = output_dir.parent / "converted.jsonl"
    active_outputs: dict[str, Path] = {}
    if ledger_path.is_file():
        with ledger_path.open(encoding="utf-8") as ledger:
            for line_number, line in enumerate(ledger, start=1):
                if not line.strip():
                    continue
                try:
                    record = json.loads(line)
                except json.JSONDecodeError as error:
                    raise ValueError(
                        f"Invalid conversion ledger JSON at "
                        f"{ledger_path}:{line_number}: {error}"
                    ) from error
                if not isinstance(record, dict):
                    continue
                source = record.get("source")
                markdown = record.get("markdown")
                output = (
                    markdown.get("output")
                    if isinstance(markdown, dict)
                    and markdown.get("status") == "converted"
                    else None
                )
                if (
                    isinstance(source, str)
                    and isinstance(output, str)
                    and record.get("status")
                    in {"converted", "converted_with_warnings"}
                ):
                    resolved_out = _resolve_ledger_output_path(ledger_path, output)
                    active_outputs[source] = resolved_out
                    active_outputs[_normalize_source_filename(source)] = resolved_out
    selected: list[Path] = []
    ambiguous: list[str] = []
    for source, source_paths in sorted(grouped.items()):
        if len(source_paths) == 1:
            selected.extend(source_paths)
            continue
        active_path = active_outputs.get(source) or active_outputs.get(
            _normalize_source_filename(source)
        )
        matching = [
            path
            for path in source_paths
            if active_path is not None and path.resolve() == active_path
        ]
        if len(matching) == 1:
            selected.extend(matching)
            continue
        # If ledger is missing or did not disambiguate, prefer the newest non-empty conversion
        non_empty = [p for p in source_paths if p.stat().st_size > 0]
        if not ledger_path.is_file() and non_empty:
            newest = max(non_empty, key=lambda p: p.stat().st_mtime)
            selected.append(newest)
            continue
        ambiguous.append(
            f"{source}: "
            + ", ".join(
                path.relative_to(output_dir).as_posix()
                for path in source_paths
            )
        )
    if ambiguous:
        details = "\n".join(f"  - {item}" for item in ambiguous)
        raise ValueError(
            "Multiple Markdown conversions exist for the same source, but "
            f"{ledger_path} does not identify one active output. "
            "Reconvert those sources or update the ledger before indexing:\n"
            f"{details}"
        )
    return sorted(selected)


def verify_corpus_completeness(
    output_dir: Path,
    markdown_files: list[Path],
    chunks: list[Chunk],
) -> dict[str, Any]:
    """Audit indexed sources against input folder and conversion ledger to catch missing/failed files."""
    indexed_sources: dict[str, int] = {}
    for chunk in chunks:
        indexed_sources[chunk.source] = indexed_sources.get(chunk.source, 0) + 1

    md_sources = {source_name(path): path for path in markdown_files}
    empty_md_sources = [
        src for src, path in md_sources.items() if indexed_sources.get(src, 0) == 0
    ]

    # 1. Check input directory if present
    input_dir_candidates = [
        Path(os.environ["RAG_INPUT_DIR"]) if "RAG_INPUT_DIR" in os.environ else None,
        output_dir.parent / "input",
        output_dir.parent / "inputs",
        output_dir.parent / "data",
    ]
    input_files: set[str] = set()
    active_input_dir: Path | None = None
    for cand in input_dir_candidates:
        if cand is not None and cand.is_dir():
            found = {
                _normalize_source_filename(p.name)
                for p in cand.rglob("*")
                if p.is_file()
                and p.suffix.lower() in {".pdf", ".docx", ".doc", ".html", ".htm", ".txt", ".md"}
                and not p.name.startswith(".")
            }
            if found:
                active_input_dir = cand
                input_files = found
                break

    # 2. Check conversion ledger if present
    ledger_path = output_dir.parent / "converted.jsonl"
    ledger_failed: list[str] = []
    ledger_sources: set[str] = set()
    if ledger_path.is_file():
        try:
            with ledger_path.open(encoding="utf-8") as handle:
                for line in handle:
                    if not line.strip():
                        continue
                    record = json.loads(line)
                    if not isinstance(record, dict):
                        continue
                    raw_src = record.get("source")
                    if not isinstance(raw_src, str) or not raw_src.strip():
                        continue
                    norm_src = _normalize_source_filename(raw_src)
                    ledger_sources.add(norm_src)
                    status = str(record.get("status") or "")
                    if status not in {"converted", "converted_with_warnings"}:
                        ledger_failed.append(f"{norm_src} (status={status})")
        except Exception:
            pass

    expected_sources = input_files | ledger_sources | set(md_sources.keys())
    missing_from_index = sorted(
        src for src in expected_sources if indexed_sources.get(src, 0) == 0
    )

    audit = {
        "input_dir": str(active_input_dir) if active_input_dir else None,
        "input_file_count": len(input_files),
        "ledger_source_count": len(ledger_sources),
        "markdown_file_count": len(markdown_files),
        "indexed_source_count": len(indexed_sources),
        "indexed_sources": sorted(indexed_sources.keys()),
        "chunks_per_source": dict(sorted(indexed_sources.items())),
        "missing_or_unindexed_sources": missing_from_index,
        "failed_conversions": sorted(set(ledger_failed)),
        "empty_markdown_sources": sorted(empty_md_sources),
        "is_complete": len(missing_from_index) == 0 and len(ledger_failed) == 0,
    }
    if missing_from_index or ledger_failed:
        print(
            f"[audit] WARNING: Ingest completeness gap detected! "
            f"indexed={len(indexed_sources)}/{len(expected_sources)} expected sources. "
            f"missing_from_index={missing_from_index} failed_conversions={ledger_failed}",
            flush=True,
        )
    else:
        print(
            f"[audit] OK: all {len(indexed_sources)} source document(s) verified and non-empty.",
            flush=True,
        )
    return audit


# ---------------------------------------------------------------- chunk
@dataclass
class Chunk:
    chunk_id: str
    text: str
    source: str
    domain: str
    pdf_page: int
    printed_page: str
    section: str
    subsection: str
    section_path: list[str]
    chunk_type: str
    row_label: str
    caption: str
    citation: str
    char_start: int
    char_end: int
    parent_id: str = ""
    parent_text: str = ""
    document_id: str = ""
    document_title: str = ""

    def metadata(self) -> dict[str, Any]:
        metadata: dict[str, Any] = {
            "source": self.source,
            "domain": self.domain,
            "pdf_page": self.pdf_page,
            "printed_page": self.printed_page,
            "section": self.section,
            "subsection": self.subsection,
            "chunk_type": self.chunk_type,
            "row_label": self.row_label,
            "caption": self.caption,
            "citation": self.citation,
            "char_start": self.char_start,
            "char_end": self.char_end,
            "index_version": INDEX_VERSION,
        }
        if self.document_id:
            metadata["document_id"] = self.document_id
        if self.document_title:
            metadata["document_title"] = self.document_title
        if self.section_path:
            metadata["section_path"] = self.section_path
        if self.parent_id:
            metadata["parent_id"] = self.parent_id
            metadata["parent_text"] = self.parent_text
        return metadata


def _chroma_safe_metadata(meta: dict[str, Any]) -> dict[str, Any]:
    """Ensure metadata values conform to ChromaDB scalar constraints."""
    safe: dict[str, Any] = {}
    for key, value in meta.items():
        if isinstance(value, list):
            safe[key] = " > ".join(str(v) for v in value)
        elif isinstance(value, (str, int, float, bool)) or value is None:
            safe[key] = value
        else:
            safe[key] = str(value)
    return safe


def _cells(line: str) -> list[str]:
    s = line.strip()
    if s.startswith("|"):
        s = s[1:]
    if s.endswith("|") and not s.endswith(r"\|"):
        s = s[:-1]
    return [
        c.replace(r"\|", "|").strip()
        for c in ESCAPED_PIPE_SPLIT_RE.split(s)
    ]


def _line_offsets(text: str) -> list[int]:
    offsets = [0]
    for line in text.splitlines(keepends=True):
        offsets.append(offsets[-1] + len(line))
    return offsets


def _update_heading_stack(
    stack: list[tuple[int, str]], level: int, heading: str
) -> None:
    while stack and stack[-1][0] >= level:
        stack.pop()
    stack.append((level, heading))


def _section_path_at(
    pos: int,
    headings: list[tuple[int, int, str]],
    heading_context: list[tuple[int, str]],
) -> list[str]:
    stack = list(heading_context)
    for hpos, level, htext in headings:
        if hpos > pos:
            break
        _update_heading_stack(stack, level, htext)
    return [heading for _, heading in stack]


def _caption_near(
    text: str,
    start: int,
    *,
    leading_context: str = "",
) -> str:
    """Look at the lines right before the table (including prior page tail) for 'Table N...' and scale/unit descriptors."""
    before = text[max(0, start - 500) : start]
    if start < 350 and leading_context:
        before = leading_context[-350:] + "\n" + before
    lines = [line.strip() for line in before.splitlines() if line.strip()]
    caption_part = ""
    unit_part = ""
    for line in reversed(lines[-6:]):
        if not unit_part and SCALE_UNIT_LINE_RE.match(line):
            unit_part = _clean_heading_candidate(line)
            continue
        m = CAPTION_RE.match(line)
        if m:
            caption_part = _clean_heading_candidate(m.group(1))
            break
    if caption_part and unit_part and unit_part.lower() not in caption_part.lower():
        return f"{caption_part} ({unit_part})"
    return caption_part or unit_part


def _table_footnotes_after(text: str, end: int) -> str:
    """Capture immediate table footnotes (*, †, [1], Note:, Source:) following a table."""
    after = text[end : min(len(text), end + 650)]
    footnotes: list[str] = []
    blank_streak = 0
    for line in after.splitlines():
        stripped = line.strip()
        if not stripped:
            blank_streak += 1
            if blank_streak > 1 and footnotes:
                break
            continue
        blank_streak = 0
        if TABLE_ROW_RE.match(stripped) or HEADING_RE.match(stripped):
            break
        if TABLE_FOOTNOTE_LINE_RE.match(stripped) and len(stripped) <= 260:
            footnotes.append(stripped)
            if len(footnotes) >= 5:
                break
        else:
            break
    return "\n".join(footnotes)


def _is_generic_table_header(header: list[str]) -> bool:
    if not header:
        return True
    non_empty = [cell.strip() for cell in header if cell.strip()]
    if not non_empty:
        return True
    return all(GENERIC_HEADER_RE.match(cell) for cell in non_empty)


def _is_unit_qualifier_row(row: list[str]) -> bool:
    """Return True if a table's first body row consists purely of unit/scale qualifiers like '($ in M)' or '(%)'."""
    non_empty = [c.strip() for c in row if c.strip()]
    if not non_empty:
        return False
    return all(UNIT_CELL_RE.match(c) for c in non_empty)


def _is_real_sentence_break(
    spans: list[re.Match[str]],
    candidate_stop: int,
    text: str,
) -> bool:
    """Verify that a punctuation span is a true sentence end, not a decimal (3.14) or abbreviation (Fig. 1)."""
    if candidate_stop <= 0 or candidate_stop >= len(spans):
        return False
    prev = spans[candidate_stop - 1]
    foll = spans[candidate_stop]
    tok = prev.group()
    if tok not in {".", "!", "?", ";"}:
        return False
    gap = text[prev.end() : foll.start()]
    # Must be followed by whitespace (rules out decimals like 3.14 or § 240.14a)
    if not gap or not gap[0].isspace():
        return False
    if tok == "." and candidate_stop >= 2:
        word_before = spans[candidate_stop - 2]
        if word_before.end() == prev.start():
            w_low = word_before.group().lower()
            if w_low in ABBREVIATIONS or (len(w_low) == 1 and w_low.isalpha()):
                return False
    next_tok = foll.group()
    return bool(
        next_tok
        and (
            next_tok[0].isupper()
            or next_tok[0].isdigit()
            or next_tok[0] in {'"', "'", "(", "[", "§"}
        )
    )


def _token_windows(
    text: str,
    start: int,
    end: int,
    max_tokens: int,
    overlap_tokens: int = 0,
) -> list[tuple[int, int]]:
    """Slice text into token windows using a 4-tier syntactic & discourse boundary hierarchy."""
    spans = list(TOKEN_SPAN_RE.finditer(text, start, end))
    if not spans:
        return []
    windows: list[tuple[int, int]] = []
    token_start = 0
    while token_start < len(spans):
        token_stop = min(token_start + max_tokens, len(spans))
        if token_stop < len(spans):
            minimum_stop = token_start + max(1, int(max_tokens * 0.65))
            best_tier1: int | None = None  # Paragraph break (\n\n) not ending in ':'
            best_tier2: int | None = None  # Clean sentence break not before 'However/Unless/Except'
            best_tier3: int | None = None  # Single line break (\n) not ending in ':'
            best_tier4: int | None = None  # Fallback sentence/newline break
            for candidate_stop in range(token_stop, minimum_stop - 1, -1):
                previous = spans[candidate_stop - 1]
                following = spans[candidate_stop]
                gap = text[previous.end() : following.start()]
                prev_tok = previous.group()
                ends_with_colon = prev_tok == ":"
                if "\n\n" in gap:
                    if not ends_with_colon and best_tier1 is None:
                        best_tier1 = candidate_stop
                        break
                    if best_tier4 is None:
                        best_tier4 = candidate_stop
                if _is_real_sentence_break(spans, candidate_stop, text):
                    lookahead = text[following.start() : min(end, following.start() + 45)]
                    if not DISCOURSE_CONTINUATION_RE.match(lookahead) and best_tier2 is None:
                        best_tier2 = candidate_stop
                    elif best_tier4 is None:
                        best_tier4 = candidate_stop
                if "\n" in gap:
                    if not ends_with_colon and best_tier3 is None:
                        best_tier3 = candidate_stop
                    elif best_tier4 is None:
                        best_tier4 = candidate_stop
            chosen = best_tier1 or best_tier2 or best_tier3 or best_tier4
            if chosen is not None:
                token_stop = chosen
        window_start = spans[token_start].start()
        window_end = spans[token_stop - 1].end()
        if text[window_start:window_end].strip():
            windows.append((window_start, window_end))
        if token_stop == len(spans):
            break
        next_start = max(token_start + 1, token_stop - overlap_tokens)
        # Snap overlap start to the beginning of a sentence or line if nearby
        snap_limit = min(token_stop, next_start + 12)
        for cand in range(next_start, snap_limit):
            if cand > 0:
                gap = text[spans[cand - 1].end() : spans[cand].start()]
                if "\n" in gap or _is_real_sentence_break(spans, cand, text):
                    next_start = cand
                    break
        token_start = next_start
    return windows


def _extract_governing_leadin(parent_text: str) -> str:
    """If a parent block begins with a governing premise ending in ':' before a list, extract it."""
    lines = [ln.strip() for ln in parent_text.splitlines() if ln.strip()]
    if len(lines) < 2:
        return ""
    for idx in range(min(3, len(lines) - 1)):
        line = lines[idx]
        if line.endswith(":") and 15 <= len(line) <= 240:
            if LIST_ITEM_START_RE.match(lines[idx + 1]) or idx == 0:
                return line
    return ""


def _extract_incomplete_page_tail(text: str) -> str:
    """If a page ends mid-sentence, return the trailing incomplete sentence fragment."""
    cleaned = text.strip()
    if not cleaned:
        return ""
    last_line = cleaned.splitlines()[-1].strip()
    if not last_line or TABLE_ROW_RE.match(last_line) or HEADING_RE.match(last_line):
        return ""
    if AMENDMENT_OR_AUTHORITY_NOTE_RE.match(last_line):
        return ""
    if SENTENCE_END_RE.search(last_line) and not INCOMPLETE_PAGE_TAIL_RE.search(last_line):
        return ""
    tail_window = cleaned[-320:]
    parts = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(])", tail_window)
    fragment = parts[-1].strip()
    if 10 <= len(fragment) <= 280 and not SENTENCE_END_RE.search(fragment):
        return re.sub(r"\s+", " ", fragment)
    return ""


def _extract_leading_sentence_completion(text: str) -> str:
    """If a page starts by finishing the previous page's sentence, extract that completion."""
    cleaned = strip_noise(text)
    if not cleaned:
        return ""
    first_lines: list[str] = []
    for line in cleaned.splitlines():
        s = line.strip()
        if not s:
            if first_lines:
                break
            continue
        if TABLE_ROW_RE.match(s) or HEADING_RE.match(s):
            return ""
        if _detect_heading_line(s, prev_blank=True, next_blank=True) is not None:
            return ""
        first_lines.append(s)
        if SENTENCE_END_RE.search(s) or len(" ".join(first_lines)) >= 240:
            break
    if not first_lines:
        return ""
    joined = " ".join(first_lines)
    match = re.search(r"^(.+?[.!?])(?:\s|$)", joined)
    snippet = match.group(1).strip() if match else joined[:220].strip()
    return snippet if len(snippet) >= 5 else ""


def _build_line_paragraph_map(
    text: str,
    headings: list[tuple[int, int, str]],
    initial_tracker: _ParagraphTracker | None = None,
) -> tuple[list[tuple[int, int, str]], _ParagraphTracker]:
    """Track the active paragraph path ((a)(1)(i)) for every line in `text`."""
    tracker = initial_tracker.copy() if initial_tracker is not None else _ParagraphTracker()
    lines = text.splitlines(keepends=True)
    offsets = _line_offsets(text)
    heading_offset_set = {hpos for hpos, _, _ in headings}
    line_paths: list[tuple[int, int, str]] = []
    for idx, line in enumerate(lines):
        line_start = offsets[idx]
        line_end = offsets[idx + 1]
        if line_start in heading_offset_set:
            tracker.reset()
        else:
            tracker.observe_line(line)
        line_paths.append((line_start, line_end, tracker.path_str()))
    return line_paths, tracker


def _paragraph_range_label(
    start: int,
    end: int,
    line_paths: list[tuple[int, int, str]],
) -> tuple[str, str]:
    """Return (starting_paragraph_path, compact_paragraph_span_label) for a character span."""
    seen: list[str] = []
    start_path = ""
    for l_start, l_end, p_str in line_paths:
        if l_end <= start:
            continue
        if l_start >= end:
            break
        if p_str:
            if not start_path:
                start_path = p_str
            if not seen or seen[-1] != p_str:
                seen.append(p_str)
    if not seen:
        return "", ""
    if len(seen) == 1:
        return start_path, seen[0]
    return start_path, f"{seen[0]}–{seen[-1]}"


def _stamp_paragraph_continuations(
    text_slice: str,
    slice_start: int,
    active_section_label: str,
    line_paths: list[tuple[int, int, str]],
) -> str:
    """If a chunk/parent starts mid-paragraph without a visible marker, prepend its exact section+paragraph coordinate."""
    stripped = text_slice.lstrip()
    if not stripped:
        return text_slice
    # Find the active paragraph path at slice_start
    active_para = ""
    for l_start, l_end, p_str in line_paths:
        if l_start <= slice_start < l_end:
            active_para = p_str
            break
        if l_end <= slice_start and p_str:
            active_para = p_str
    if not active_para:
        return text_slice
    # Check if the slice already begins with that paragraph marker or a section heading
    first_line = stripped.splitlines()[0].strip()
    if first_line.startswith(active_para) or LEADING_CLAUSE_CHAIN_RE.match(first_line):
        return text_slice
    if _detect_heading_line(first_line, prev_blank=True, next_blank=True) is not None:
        return text_slice
    coord = f"{active_section_label} {active_para}".strip() if active_section_label else active_para
    return f"[Paragraph {coord} (continued)]\n{text_slice}"


def _format_scope_prefix(
    source: str,
    pdf_page: int,
    section: str,
    subsection: str,
    section_path: list[str],
    caption: str = "",
) -> str:
    cite = f"[{source} p.{pdf_page}]"
    scope = cite
    if section_path:
        scope += f" § {' > '.join(section_path)}"
    elif section:
        scope += f" § {section}"
        if subsection:
            scope += f" > {subsection}"
    if caption and caption.lower() not in scope.lower():
        scope += f" — {caption}"
    return scope


def _make_chunk(
    *,
    body: str,
    page: PageSpan,
    source: str,
    section: str,
    subsection: str,
    section_path: list[str],
    domain: str,
    chunk_type: str,
    row_label: str,
    caption: str,
    char_start: int,
    char_end: int,
    ordinal: int,
    document_id: str,
    parent_id: str = "",
    parent_text: str = "",
) -> Chunk:
    cite = f"[{source} p.{page.pdf_page}]"
    scope = _format_scope_prefix(
        source=source,
        pdf_page=page.pdf_page,
        section=section,
        subsection=subsection,
        section_path=section_path,
        caption=caption if chunk_type == "table" else "",
    )
    prefix = scope + "\n"
    clean_body = body.strip()
    full_text = prefix + clean_body if not clean_body.startswith(cite) else clean_body
    enriched_parent_text = parent_text.strip()
    if enriched_parent_text and not enriched_parent_text.startswith(cite):
        enriched_parent_text = prefix + enriched_parent_text
    cid = (
        f"{Path(source).stem}--{document_id}--p{page.pdf_page}"
        f"--{chunk_type}--{ordinal}"
    )
    return Chunk(
        chunk_id=cid,
        text=full_text,
        source=source,
        domain=domain,
        pdf_page=page.pdf_page,
        printed_page=page.printed_page,
        section=section,
        subsection=subsection,
        section_path=section_path,
        chunk_type=chunk_type,
        row_label=row_label,
        caption=caption,
        citation=cite,
        char_start=char_start,
        char_end=char_end,
        parent_id=parent_id,
        parent_text=enriched_parent_text,
        document_id=document_id,
    )


def chunk_page(
    text: str,
    page: PageSpan,
    source: str,
    document_id: str = "",
    domain: str = "uncategorized",
    heading_context: list[tuple[int, str]] | None = None,
    *,
    leading_context: str = "",
    trailing_context: str = "",
    carryover_table: dict[str, Any] | None = None,
    paragraph_tracker: _ParagraphTracker | None = None,
) -> list[Chunk]:
    initial_heading_context = list(heading_context) if heading_context else []
    text = strip_noise(text, active_headings=initial_heading_context)
    if not text.strip():
        return []
    if not document_id:
        document_id = hashlib.sha256(source.encode("utf-8")).hexdigest()[:12]
    lines = text.splitlines(keepends=True)
    offsets = _line_offsets(text)
    # Detect tables (line ranges)
    tables: list[tuple[int, int]] = []
    i = 0
    while i < len(lines) - 1:
        if TABLE_ROW_RE.match(lines[i]) and TABLE_SEP_RE.match(lines[i + 1]):
            start = i
            j = i + 2
            while j < len(lines) and TABLE_ROW_RE.match(lines[j]):
                j += 1
            tables.append((start, j))
            i = j
        else:
            i += 1
    headings = _extract_headings(text, active_headings=initial_heading_context)
    heading_offsets = [heading[0] for heading in headings]

    # Also detect closing amendment/authority notes (e.g. "[34 FR ...]") so any prose after
    # a section's closing citation note cannot merge with the next section!
    amendment_end_offsets: list[int] = []
    for line_idx, line in enumerate(lines):
        if AMENDMENT_OR_AUTHORITY_NOTE_RE.match(line.strip()):
            amendment_end_offsets.append(offsets[line_idx + 1])

    line_paths, updated_tracker = _build_line_paragraph_map(
        text, headings, initial_tracker=paragraph_tracker
    )
    if paragraph_tracker is not None:
        paragraph_tracker.stack = list(updated_tracker.stack)

    atoms: list[dict[str, Any]] = []

    def add_prose_atoms(start: int, end: int) -> None:
        boundary_set = {
            offset
            for offset in (*heading_offsets, *amendment_end_offsets)
            if start < offset < end
        }
        points = [start, *sorted(boundary_set), end]
        atoms.extend(
            {"kind": "prose", "start": left, "end": right}
            for left, right in zip(points, points[1:])
            if text[left:right].strip()
        )

    cursor = 0
    for ts, te in tables:
        if cursor < ts:
            add_prose_atoms(offsets[cursor], offsets[ts])
        atoms.append(
            {
                "kind": "table",
                "start": offsets[ts],
                "end": offsets[te],
                "header": _cells(lines[ts]),
                "body": [
                    (_cells(lines[row_line]), offsets[row_line], offsets[row_line + 1])
                    for row_line in range(ts + 2, te)
                ],
            }
        )
        cursor = te
    if cursor < len(lines):
        add_prose_atoms(offsets[cursor], offsets[-1])

    # Cross-page sentence stitching fragments (only stitch when no heading starts at the boundary)
    prior_page_tail = _extract_incomplete_page_tail(leading_context) if leading_context else ""
    next_page_head = (
        _extract_leading_sentence_completion(trailing_context)
        if trailing_context and _extract_incomplete_page_tail(text)
        else ""
    )
    chunks: list[Chunk] = []
    for atom_idx, atom in enumerate(atoms):
        base_section_path = _section_path_at(
            atom["start"], headings, initial_heading_context
        )
        active_leaf_section = base_section_path[-1] if base_section_path else ""
        if atom["kind"] == "prose":
            parent_windows = _token_windows(
                text, atom["start"], atom["end"], PARENT_MAX_TOKENS
            )
            for parent_ordinal, (parent_start, parent_end) in enumerate(
                parent_windows
            ):
                _, parent_para_span = _paragraph_range_label(
                    parent_start, parent_end, line_paths
                )
                parent_raw_slice = text[parent_start:parent_end].strip()
                parent_text = _stamp_paragraph_continuations(
                    parent_raw_slice,
                    parent_start,
                    active_leaf_section,
                    line_paths,
                )
                # Stitch cross-page sentence fragments into boundary parents only if same section continues
                if (
                    atom_idx == 0
                    and parent_ordinal == 0
                    and prior_page_tail
                    and not any(hpos <= parent_start for hpos, _, _ in headings)
                ):
                    parent_text = f"{prior_page_tail} {parent_text}"
                if (
                    atom_idx == len(atoms) - 1
                    and parent_ordinal == len(parent_windows) - 1
                    and next_page_head
                    and not AMENDMENT_OR_AUTHORITY_NOTE_RE.search(parent_raw_slice.splitlines()[-1])
                ):
                    parent_text = f"{parent_text} {next_page_head}"
                governing_leadin = _extract_governing_leadin(parent_raw_slice)
                parent_id = (
                    f"{document_id}--p{page.pdf_page}--parent"
                    f"{atom['start']:08d}-{parent_ordinal:04}"
                )
                child_windows = _token_windows(
                    text,
                    parent_start,
                    parent_end,
                    CHILD_MAX_TOKENS,
                    CHILD_OVERLAP_TOKENS,
                )
                for child_idx, (s, e) in enumerate(child_windows):
                    raw_body = text[s:e].strip()
                    if not raw_body:
                        continue
                    _, child_para_span = _paragraph_range_label(s, e, line_paths)
                    para_tag = child_para_span or parent_para_span
                    child_section_path = list(base_section_path)
                    if para_tag and (
                        not child_section_path or para_tag not in child_section_path[-1]
                    ):
                        child_section_path.append(para_tag)
                    section = child_section_path[0] if child_section_path else ""
                    subsection = " > ".join(child_section_path[1:])

                    body = _stamp_paragraph_continuations(
                        raw_body,
                        s,
                        active_leaf_section,
                        line_paths,
                    )
                    if (
                        atom_idx == 0
                        and parent_ordinal == 0
                        and child_idx == 0
                        and prior_page_tail
                        and not any(hpos <= s for hpos, _, _ in headings)
                    ):
                        body = f"{prior_page_tail} {body}"
                    if (
                        atom_idx == len(atoms) - 1
                        and parent_ordinal == len(parent_windows) - 1
                        and child_idx == len(child_windows) - 1
                        and next_page_head
                        and not AMENDMENT_OR_AUTHORITY_NOTE_RE.search(raw_body.splitlines()[-1])
                    ):
                        body = f"{body} {next_page_head}"
                    # If a subsequent child window starts mid-list, attach the governing lead-in
                    if (
                        child_idx > 0
                        and governing_leadin
                        and governing_leadin not in body
                        and LIST_ITEM_START_RE.match(raw_body)
                    ):
                        body = f"[Context: {governing_leadin}]\n{body}"
                    chunks.append(
                        _make_chunk(
                            body=body,
                            page=page,
                            source=source,
                            section=section,
                            subsection=subsection,
                            section_path=child_section_path,
                            domain=domain,
                            chunk_type="prose",
                            row_label="",
                            caption="",
                            char_start=s,
                            char_end=e,
                            ordinal=len(chunks),
                            document_id=document_id,
                            parent_id=parent_id,
                            parent_text=parent_text,
                        )
                    )
            continue

        section_path = list(base_section_path)
        _, table_para_span = _paragraph_range_label(
            atom["start"], atom["end"], line_paths
        )
        if table_para_span and (
            not section_path or table_para_span not in section_path[-1]
        ):
            section_path.append(table_para_span)
        section = section_path[0] if section_path else ""
        subsection = " > ".join(section_path[1:])

        caption = _caption_near(
            text,
            atom["start"],
            leading_context=leading_context if atom["start"] < 350 else "",
        )
        footnotes = _table_footnotes_after(text, atom["end"])
        header = list(atom["header"])
        body_entries: list[tuple[list[str], int, int]] = list(atom["body"])
        if not header or not body_entries:
            continue

        # Recover caption/header and stitch rows for tables split across a page boundary
        is_continued_table = False
        if (
            atom["start"] < 340
            and carryover_table
            and carryover_table.get("pdf_page") == page.pdf_page - 1
        ):
            prev_header = carryover_table.get("header") or []
            if len(prev_header) == len(header):
                is_continued_table = True
                if not caption and carryover_table.get("caption"):
                    caption = str(carryover_table["caption"])
                if _is_generic_table_header(header) and not _is_generic_table_header(
                    prev_header
                ):
                    header = list(prev_header)

        # Merge unit-qualifier sub-header row (e.g. "($ in millions) | (%)") into column headers
        if len(body_entries) > 1 and _is_unit_qualifier_row(body_entries[0][0]):
            unit_row = body_entries[0][0]
            header = [
                f"{h} {unit_row[idx].strip()}".strip()
                if idx < len(unit_row) and unit_row[idx].strip()
                else h
                for idx, h in enumerate(header)
            ]
            body_entries = body_entries[1:]

        # Whole-table chunk
        md = []
        if caption:
            md.append(caption)
        md.append("| " + " | ".join(header) + " |")
        md.append("|" + "|".join(["---"] * len(header)) + "|")
        page_row_lines: list[str] = []
        for row, _, _ in body_entries:
            cells = row + [""] * max(0, len(header) - len(row))
            rendered_row = "| " + " | ".join(cells[: len(header)]) + " |"
            md.append(rendered_row)
            page_row_lines.append(rendered_row)
        if footnotes:
            md.append(f"Footnotes:\n{footnotes}")
        table_markdown = "\n".join(md)

        # If this table continues a table from the previous page, stitch both pages' rows
        # into a shared multi-page parent_text and backfill the prior page's table chunks!
        if is_continued_table and carryover_table is not None:
            table_parent_id = str(
                carryover_table.get("parent_id")
                or f"{document_id}--p{page.pdf_page}--tableparent{atom['start']:08d}"
            )
            accumulated_rows = list(carryover_table.get("rendered_rows") or []) + page_row_lines
            combined_footnotes = "\n".join(
                dict.fromkeys(
                    fn
                    for fn in [
                        str(carryover_table.get("footnotes") or "").strip(),
                        footnotes.strip(),
                    ]
                    if fn
                )
            )
            stitched_md: list[str] = []
            if caption:
                stitched_md.append(caption)
            stitched_md.append("| " + " | ".join(header) + " |")
            stitched_md.append("|" + "|".join(["---"] * len(header)) + "|")
            stitched_md.extend(accumulated_rows)
            if combined_footnotes:
                stitched_md.append(f"Footnotes:\n{combined_footnotes}")
            stitched_full = "\n".join(stitched_md)
            bounded_table_parent = (
                stitched_full if len(stitched_full) <= 9500 else stitched_full[:9500]
            )
            # Backfill prior page's chunks so hitting page 1 of a multi-page table also returns page 2's rows
            prior_chunks: list[Chunk] = carryover_table.get("chunk_refs") or []
            prior_start_page = int(carryover_table.get("start_page") or (page.pdf_page - 1))
            multi_page_cite_prefix = _format_scope_prefix(
                source=source,
                pdf_page=prior_start_page,
                section=section,
                subsection=subsection,
                section_path=section_path,
                caption=caption,
            )
            enriched_stitched_parent = f"{multi_page_cite_prefix}\n{bounded_table_parent}"
            for p_chunk in prior_chunks:
                p_chunk.parent_text = enriched_stitched_parent
        else:
            table_parent_id = (
                f"{document_id}--p{page.pdf_page}--tableparent"
                f"{atom['start']:08d}"
            )
            accumulated_rows = list(page_row_lines)
            combined_footnotes = footnotes.strip()
            bounded_table_parent = (
                table_markdown if len(table_markdown) <= 9500 else table_markdown[:9500]
            )

        current_table_chunks: list[Chunk] = []
        table_chunk = _make_chunk(
            body=table_markdown,
            page=page,
            source=source,
            section=section,
            subsection=subsection,
            section_path=section_path,
            domain=domain,
            chunk_type="table",
            row_label="",
            caption=caption,
            char_start=atom["start"],
            char_end=atom["end"],
            ordinal=len(chunks),
            document_id=document_id,
            parent_id=table_parent_id,
            parent_text=bounded_table_parent,
        )
        chunks.append(table_chunk)
        current_table_chunks.append(table_chunk)

        # One chunk per data row (carrying forward spanning divider group rows safely)
        active_group_label = str(
            carryover_table.get("active_group_label") or ""
        ) if is_continued_table and carryover_table else ""
        for row, row_start, row_end in body_entries:
            padded = row + [""] * max(0, len(header) - len(row))
            cells = [c.strip() for c in padded[: len(header)]]
            first_cell = cells[0] if cells else ""
            rest_empty = not any(cells[1:])
            if first_cell and rest_empty and len(header) > 1:
                active_group_label = first_cell
                continue
            fields = [
                f"{header[index]}: {cell}"
                for index, cell in enumerate(cells)
                if cell
            ]
            if not fields:
                continue
            if active_group_label and not first_cell:
                fields.insert(0, f"{header[0] or 'Group'}: {active_group_label}")
            elif active_group_label and first_cell != active_group_label:
                fields.insert(0, f"Group: {active_group_label}")
            row_lines = []
            if caption:
                row_lines.append(caption)
            if section_path:
                row_lines.append(f"Section: {' > '.join(section_path)}")
            row_lines.extend(
                [
                    f"Columns: {' | '.join(header)}",
                    f"Row: {' | '.join(fields)}",
                ]
            )
            if combined_footnotes and len(combined_footnotes) <= 280:
                row_lines.append(f"Footnotes: {combined_footnotes.replace(chr(10), ' ; ')}")
            row_label = first_cell or active_group_label
            row_chunk = _make_chunk(
                body="\n".join(row_lines),
                page=page,
                source=source,
                section=section,
                subsection=subsection,
                section_path=section_path,
                domain=domain,
                chunk_type="table_row",
                row_label=row_label,
                caption=caption,
                char_start=row_start,
                char_end=row_end,
                ordinal=len(chunks),
                document_id=document_id,
                parent_id=table_parent_id,
                parent_text=bounded_table_parent,
            )
            chunks.append(row_chunk)
            current_table_chunks.append(row_chunk)

        if carryover_table is not None:
            trailing_text = text[atom["end"] :].strip()
            has_heading_after = any(hpos >= atom["end"] for hpos, _, _ in headings)
            if len(trailing_text) < 200 and not has_heading_after:
                all_refs = (
                    list(carryover_table.get("chunk_refs") or []) + current_table_chunks
                    if is_continued_table
                    else current_table_chunks
                )
                start_pg = (
                    int(carryover_table.get("start_page") or page.pdf_page)
                    if is_continued_table
                    else page.pdf_page
                )
                carryover_table.clear()
                carryover_table.update(
                    {
                        "pdf_page": page.pdf_page,
                        "start_page": start_pg,
                        "parent_id": table_parent_id,
                        "header": header,
                        "caption": caption,
                        "section_path": section_path,
                        "rendered_rows": accumulated_rows,
                        "footnotes": combined_footnotes,
                        "active_group_label": active_group_label,
                        "chunk_refs": all_refs,
                    }
                )
            else:
                carryover_table.clear()
    return chunks


def build_chunks(
    output_dir: Path,
    markdown_files: list[Path] | None = None,
) -> list[Chunk]:
    out: list[Chunk] = []
    files = (
        markdown_files
        if markdown_files is not None
        else select_markdown_files(output_dir)
    )
    for md_path in files:
        text = md_path.read_text(encoding="utf-8")
        document_title = _extract_document_title(text)
        pages = load_pages(md_path)
        src = source_name(md_path)
        relative_path = md_path.relative_to(output_dir)
        domain = (
            relative_path.parts[0]
            if len(relative_path.parts) > 1
            else "uncategorized"
        )
        document_id = _document_id(md_path, output_dir)
        if not pages:
            pages = [PageSpan(1, "", 0, len(text))]
        heading_context: list[tuple[int, str]] = []
        paragraph_tracker = _ParagraphTracker()
        carryover_table: dict[str, Any] = {}
        previous_page_clean = ""
        for page_idx, page in enumerate(pages):
            page_text = text[page.char_start : page.char_end]
            next_page_text = (
                text[pages[page_idx + 1].char_start : pages[page_idx + 1].char_end]
                if page_idx + 1 < len(pages)
                else ""
            )
            page_chunks = chunk_page(
                page_text,
                page,
                src,
                document_id,
                domain,
                heading_context,
                leading_context=previous_page_clean,
                trailing_context=next_page_text,
                carryover_table=carryover_table,
                paragraph_tracker=paragraph_tracker,
            )
            for chunk in page_chunks:
                chunk.document_title = document_title or ""
            out.extend(page_chunks)
            cleaned_page = strip_noise(page_text, active_headings=heading_context)
            for _, level, heading in _extract_headings(
                cleaned_page, active_headings=heading_context
            ):
                _update_heading_stack(heading_context, level, heading)
            if cleaned_page:
                previous_page_clean = cleaned_page
    deduplicated: list[Chunk] = []
    seen_tables: set[tuple[str, int, str, str]] = set()
    removed_duplicates = 0
    for chunk in out:
        if chunk.chunk_type not in {"table", "table_row"}:
            deduplicated.append(chunk)
            continue
        key = (chunk.source, chunk.pdf_page, chunk.chunk_type, chunk.text)
        if key in seen_tables:
            removed_duplicates += 1
            continue
        seen_tables.add(key)
        deduplicated.append(chunk)
    if removed_duplicates:
        print(
            f"[chunks] removed {removed_duplicates} exact duplicate "
            "table chunk(s) within active documents"
        )
    return deduplicated


def _build_source_inventory(
    output_dir: Path,
    markdown_files: list[Path],
    chunks: list[Chunk],
) -> dict[str, dict[str, Any]]:
    paths_by_id = {
        _document_id(path, output_dir): path for path in markdown_files
    }
    chunk_ids_by_document: dict[str, list[str]] = {
        document_id: [] for document_id in paths_by_id
    }
    chunks_by_document: dict[str, list[Chunk]] = {
        document_id: [] for document_id in paths_by_id
    }
    for chunk in chunks:
        document_id = chunk.document_id
        if not document_id:
            match = re.search(r"--([0-9a-f]{12})--p\d+--", chunk.chunk_id)
            document_id = match.group(1) if match else ""
        if document_id in chunk_ids_by_document:
            chunk_ids_by_document[document_id].append(chunk.chunk_id)
            chunks_by_document[document_id].append(chunk)
    inventory: dict[str, dict[str, Any]] = {}
    for document_id, path in paths_by_id.items():
        relative_path = path.relative_to(output_dir).as_posix()
        document_chunks = chunks_by_document[document_id]
        relative_parts = path.relative_to(output_dir).parts
        document_title = next(
            (
                chunk.document_title
                for chunk in document_chunks
                if chunk.document_title
            ),
            None,
        )
        markdown = path.read_text(encoding="utf-8")
        if not document_title:
            document_title = _extract_document_title(markdown)
        aliases = _extract_document_aliases(markdown)
        profile = _document_profile(
            document_id=document_id,
            source=source_name(path),
            domain=(
                document_chunks[0].domain
                if document_chunks
                else (relative_parts[0] if len(relative_parts) > 1 else None)
            ),
            title=document_title,
            chunks=document_chunks,
        )
        inventory[relative_path] = {
            **profile,
            "document_id": document_id,
            "fingerprint": _source_fingerprint(path),
            "source": source_name(path),
            "aliases": aliases,
            "chunk_ids": chunk_ids_by_document[document_id],
        }
    return inventory


_PRODUCT_LABEL_ALIAS_RE = re.compile(
    r"^\s*(?P<name>[A-Z][A-Z0-9]*(?:[ -][A-Z0-9]+){0,3})"
    r"\s*(?:\u00ae|\u2122)?\s*\([^)]{2,120}\)"
    r".{0,180}?(?i:\b(?:for\s+[a-z]+\s+use|tablets?|capsules?|"
    r"injection|solution|suspension)\b)"
)


def _extract_document_aliases(markdown: str) -> list[str]:
    """Extract explicit branded product names from standard label header lines."""
    aliases: list[str] = []
    seen: set[str] = set()
    for line in markdown.splitlines()[:80]:
        match = _PRODUCT_LABEL_ALIAS_RE.search(line)
        if match:
            alias = match.group("name").strip()
            key = alias.casefold()
            if key not in seen:
                seen.add(key)
                aliases.append(alias)
    return aliases


def _extract_document_title(markdown: str) -> str | None:
    for line in markdown.splitlines():
        match = re.match(r"^\s*#\s+(.+?)\s*#*\s*$", line)
        if match:
            title = _clean_heading_candidate(match.group(1))
            if title:
                return title
    aliases = _extract_document_aliases(markdown)
    return aliases[0] if aliases else None


def _table_headers(text: str) -> list[str]:
    lines = text.splitlines()
    for index, line in enumerate(lines[:-1]):
        if TABLE_ROW_RE.match(line) and TABLE_SEP_RE.match(lines[index + 1]):
            return _cells(line)
    return []


def _document_profile(
    *,
    document_id: str,
    source: str,
    domain: str | None,
    title: str | None,
    chunks: list[Chunk],
) -> dict[str, Any]:
    sections: list[str] = []
    seen_sections: set[str] = set()
    section_paths: list[list[str]] = []
    seen_paths: set[tuple[str, ...]] = set()
    tables_by_id: dict[str, dict[str, Any]] = {}
    max_page = 0

    for chunk in chunks:
        max_page = max(max_page, chunk.pdf_page)
        path = [part.strip() for part in chunk.section_path if part.strip()]
        path_key = tuple(path)
        if path and path_key not in seen_paths:
            seen_paths.add(path_key)
            if len(section_paths) < MAX_MANIFEST_SECTIONS:
                section_paths.append(path)
        for section in path or ([chunk.section] if chunk.section else []):
            if (
                section
                and not section.startswith("(")
                and section not in seen_sections
            ):
                seen_sections.add(section)
                if len(sections) < MAX_MANIFEST_SECTIONS:
                    sections.append(section)

        if chunk.chunk_type != "table":
            continue
        table_id = chunk.parent_id or chunk.chunk_id
        summary = tables_by_id.setdefault(
            table_id,
            {
                "table_id": table_id,
                "caption": chunk.caption or None,
                "headers": _table_headers(chunk.text),
                "section_path": path,
                "pages": set(),
            },
        )
        summary["pages"].add(chunk.pdf_page)

    all_tables = [
        {
            **summary,
            "pages": sorted(summary["pages"]),
        }
        for summary in sorted(
            tables_by_id.values(),
            key=lambda item: (
                min(item["pages"]) if item["pages"] else 0,
                item["table_id"],
            ),
        )
    ]
    return {
        "document_id": document_id,
        "source": source,
        "title": title or next(
            (
                chunk.document_title
                for chunk in chunks
                if chunk.document_title
            ),
            None,
        ),
        "domain": domain if domain and domain != "uncategorized" else None,
        "chunk_count": len(chunks),
        "max_page": max_page,
        "table_count": len(all_tables),
        "sections": sections,
        "section_paths": section_paths,
        "section_paths_truncated": len(seen_paths) > len(section_paths),
        "tables": all_tables[:MAX_MANIFEST_TABLES],
        "table_inventory_truncated": len(all_tables) > MAX_MANIFEST_TABLES,
    }


def _build_and_save_corpus_manifest(
    index_dir: Path,
    chunks: list[Chunk] | None = None,
    audit: dict[str, Any] | None = None,
    source_inventory: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Build and atomically persist a compact corpus inventory for planning and routing."""
    docs: dict[str, dict[str, Any]] = {}
    if source_inventory is not None:
        for fallback_key, record in source_inventory.items():
            if not isinstance(record, dict):
                continue
            document_id = str(
                record.get("document_id")
                or hashlib.sha256(fallback_key.encode("utf-8")).hexdigest()[:12]
            )
            docs[document_id] = {
                "document_id": document_id,
                "source": str(record.get("source") or fallback_key),
                "title": record.get("title"),
                "aliases": list(record.get("aliases") or []),
                "domain": record.get("domain"),
                "chunk_count": int(record.get("chunk_count") or 0),
                "max_page": int(record.get("max_page") or 0),
                "table_count": int(record.get("table_count") or 0),
                "sections": list(record.get("sections") or []),
                "section_paths": list(record.get("section_paths") or []),
                "section_paths_truncated": bool(
                    record.get("section_paths_truncated", False)
                ),
                "tables": list(record.get("tables") or [])[:MAX_MANIFEST_TABLES],
                "table_inventory_truncated": bool(
                    record.get("table_inventory_truncated", False)
                )
                or len(record.get("tables") or []) > MAX_MANIFEST_TABLES,
            }
    elif chunks is not None:
        grouped_chunks: dict[str, list[Chunk]] = {}
        for chunk in chunks:
            document_id = chunk.document_id
            if not document_id:
                match = re.search(r"--([0-9a-f]{12})--p\d+--", chunk.chunk_id)
                document_id = (
                    match.group(1)
                    if match
                    else hashlib.sha256(chunk.source.encode("utf-8")).hexdigest()[:12]
                )
            grouped_chunks.setdefault(document_id, []).append(chunk)
        for document_id, document_chunks in grouped_chunks.items():
            first = document_chunks[0]
            docs[document_id] = _document_profile(
                document_id=document_id,
                source=first.source,
                domain=first.domain,
                title=None,
                chunks=document_chunks,
            )
            docs[document_id]["aliases"] = (
                [docs[document_id]["title"]]
                if docs[document_id]["title"]
                else []
            )
    else:
        lexical_path = index_dir / "lexical.sqlite3"
        if lexical_path.is_file():
            with _sqlite_session(lexical_path, readonly=True) as conn:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    """
                    SELECT
                        source,
                        domain,
                        COUNT(*) AS chunk_count,
                        MAX(pdf_page) AS max_page,
                        SUM(CASE WHEN chunk_type = 'table' THEN 1 ELSE 0 END) AS table_count
                    FROM chunk_meta
                    GROUP BY source, domain
                    ORDER BY source
                    """
                ).fetchall()
                for row in rows:
                    src = str(row["source"])
                    sec_rows = conn.execute(
                        """
                        SELECT DISTINCT section, subsection
                        FROM chunk_meta
                        WHERE source = ? AND section != ''
                        LIMIT 120
                        """,
                        (src,),
                    ).fetchall()
                    sec_list: list[str] = []
                    seen_sec: set[str] = set()
                    for sr in sec_rows:
                        for part in [sr["section"], *(str(sr["subsection"] or "").split(" > "))]:
                            part = str(part or "").strip()
                            if part and not part.startswith("(") and part not in seen_sec:
                                seen_sec.add(part)
                                if len(sec_list) < 120:
                                    sec_list.append(part)
                    docs[src] = {
                        "document_id": hashlib.sha256(
                            src.encode("utf-8")
                        ).hexdigest()[:12],
                        "source": src,
                        "title": None,
                        "aliases": [],
                        "domain": str(row["domain"] or "uncategorized"),
                        "chunk_count": int(row["chunk_count"] or 0),
                        "max_page": int(row["max_page"] or 0),
                        "table_count": int(row["table_count"] or 0),
                        "sections": sec_list,
                        "section_paths": [],
                        "section_paths_truncated": False,
                        "tables": [],
                        "table_inventory_truncated": False,
                    }

    total_chunks = sum(d["chunk_count"] for d in docs.values())
    payload: dict[str, Any] = {
        "index_version": INDEX_VERSION,
        "corpus_manifest_version": 2,
        "total_documents": len(docs),
        "total_chunks": total_chunks,
        "documents": [docs[k] for k in sorted(docs.keys())],
    }
    if audit is not None:
        payload["completeness_audit"] = audit
    manifest_file = index_dir / CORPUS_MANIFEST
    _atomic_write_json(manifest_file, payload)
    with _CACHE_LOCK:
        _CORPUS_MANIFEST_CACHE.pop(str(manifest_file.resolve()), None)
    return payload


def load_corpus_manifest(index_dir: Path) -> dict[str, Any]:
    """Load the compact corpus manifest in < 1 ms (rebuilding from SQLite if absent)."""
    manifest_file = index_dir / CORPUS_MANIFEST
    cache_key = str(manifest_file.resolve())
    if manifest_file.is_file():
        try:
            mtime = manifest_file.stat().st_mtime
            with _CACHE_LOCK:
                cached = _CORPUS_MANIFEST_CACHE.get(cache_key)
                if cached is not None and cached[0] == mtime:
                    return cached[1]
            data = json.loads(manifest_file.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                with _CACHE_LOCK:
                    _CORPUS_MANIFEST_CACHE[cache_key] = (mtime, data)
                return data
        except Exception:
            pass
    try:
        index_manifest_path = index_dir / INDEX_MANIFEST
        if index_manifest_path.is_file():
            try:
                index_manifest = json.loads(
                    index_manifest_path.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError):
                index_manifest = {}
            source_inventory = (
                index_manifest.get("sources")
                if isinstance(index_manifest, dict)
                else None
            )
            if isinstance(source_inventory, dict) and all(
                isinstance(record, dict)
                and "section_paths" in record
                and "tables" in record
                for record in source_inventory.values()
            ):
                return _build_and_save_corpus_manifest(
                    index_dir, source_inventory=source_inventory
                )
        return _build_and_save_corpus_manifest(index_dir)
    except Exception:
        return {"total_documents": 0, "total_chunks": 0, "documents": []}


# ---------------------------------------------------------------- index
@lru_cache(maxsize=1)
def _embedding_model_cached() -> Any:
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(EMBED_MODEL)


def _embedding_model() -> Any:
    with _EMBEDDER_LOCK:
        return _embedding_model_cached()


def _encode_texts(
    texts: list[str],
) -> list[list[float]]:
    if not texts:
        return []
    with _EMBEDDER_LOCK:
        model = _embedding_model()

        def encode(batch: list[str], batch_size: int):
            for attempt in range(3):
                try:
                    return model.encode(
                        batch,
                        batch_size=batch_size,
                        normalize_embeddings=True,
                        convert_to_numpy=True,
                        show_progress_bar=False,
                    )
                except (OSError, TimeoutError, RuntimeError):
                    if attempt == 2:
                        raise
                    time.sleep(0.25 * (2**attempt))

        try:
            embeddings = encode(texts, max(1, EMBED_BATCH_SIZE))
        except RuntimeError:
            embeddings = encode(texts, 1)
    return embeddings.tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Embed search queries with BGE's asymmetric query instruction prefix."""
    if not texts:
        return []
    prefixed = [
        text
        if text.startswith(BGE_QUERY_PREFIX)
        else f"{BGE_QUERY_PREFIX}{text}"
        for text in texts
    ]
    return _encode_texts(prefixed)


def _embed_documents(texts: list[str]) -> list[list[float]]:
    """Embed indexed passages without a query prompt."""
    return _encode_texts(texts)


def _validate_index_manifest(index_dir: Path, query_dimension: int) -> dict[str, Any]:
    manifest_path = index_dir / INDEX_MANIFEST
    if not manifest_path.is_file():
        raise RuntimeError(
            f"Embedding manifest is missing from {index_dir}; rebuild the index "
            "with `python src/rag.py build` before querying."
        )
    cache_key = str(manifest_path.resolve())
    try:
        mtime = manifest_path.stat().st_mtime
        with _CACHE_LOCK:
            cached = _MANIFEST_CACHE.get(cache_key)
            if cached is not None and cached[0] == mtime:
                manifest = cached[1]
            else:
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                if isinstance(manifest, dict):
                    _MANIFEST_CACHE[cache_key] = (mtime, manifest)
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"Could not read embedding manifest at {manifest_path}; rebuild the index."
        ) from error
    if not isinstance(manifest, dict):
        raise RuntimeError(
            f"Embedding manifest at {manifest_path} is invalid; rebuild the index."
        )
    expected = {
        "embedding_model": EMBED_MODEL,
        "embedding_dimension": query_dimension,
        "index_version": INDEX_VERSION,
    }
    mismatches = [
        f"{key}: index has {manifest.get(key)!r}, runtime expects {value!r}"
        for key, value in expected.items()
        if manifest.get(key) != value
    ]
    if mismatches:
        raise RuntimeError(
            "The index is incompatible with the configured embedding model or "
            "index format ("
            + "; ".join(mismatches)
            + "). Rebuild it with `python src/rag.py build`."
        )
    return manifest


def _chroma_hnsw_metadata() -> dict[str, Any]:
    space = os.environ.get("CHROMA_HNSW_SPACE", "cosine").strip().lower()
    if space not in {"cosine", "l2", "ip"}:
        raise ValueError("CHROMA_HNSW_SPACE must be one of: cosine, l2, ip")

    def positive_int_setting(name: str, default: int) -> int:
        try:
            value = int(os.environ.get(name, str(default)))
        except ValueError as error:
            raise ValueError(f"{name} must be a positive integer") from error
        if value < 1:
            raise ValueError(f"{name} must be a positive integer")
        return value

    m = positive_int_setting("CHROMA_HNSW_M", 16)
    construction_ef = positive_int_setting("CHROMA_HNSW_CONSTRUCTION_EF", 200)
    search_ef = positive_int_setting("CHROMA_HNSW_SEARCH_EF", 100)
    if construction_ef < m:
        raise ValueError(
            "CHROMA_HNSW_CONSTRUCTION_EF must be at least CHROMA_HNSW_M"
        )
    return {
        "hnsw:space": space,
        "hnsw:M": m,
        "hnsw:construction_ef": construction_ef,
        "hnsw:search_ef": search_ef,
    }


def _normalize_embedding_batch(embeddings: Any) -> Any:
    import numpy as np

    vectors = np.asarray(embeddings, dtype=np.float32)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    np.divide(vectors, norms, out=vectors, where=norms != 0)
    return vectors


def _build_faiss_ivf_index(
    chunks: list[Chunk],
    index_dir: Path,
    embedding_dimension: int | None = None,
) -> tuple[int, int, int]:
    import numpy as np

    try:
        import faiss
    except ImportError as error:
        raise RuntimeError(
            "The IVF backend requires faiss-cpu; install project requirements "
            "before building an IVF index."
        ) from error

    count = len(chunks)
    if count == 0:
        raise ValueError("Cannot build an IVF index without chunks.")

    nlist = min(max(1, round(count**0.5)), max(1, count // 39))
    configured_nprobe = int(os.environ.get("RAG_IVF_NPROBE", "16"))
    if configured_nprobe < 1:
        raise ValueError("RAG_IVF_NPROBE must be a positive integer.")
    nprobe = min(nlist, configured_nprobe)
    training_count = min(count, nlist * 39)
    print(
        f"  IVF training: {training_count}/{count} vectors, "
        f"{nlist} lists; embedding sample",
        flush=True,
    )
    sample_indices = np.linspace(
        0, count - 1, num=training_count, dtype=np.int64
    )

    training_vectors = None
    for start in range(0, training_count, max(1, EMBED_BATCH_SIZE)):
        sample_chunks = [
            chunks[int(index)]
            for index in sample_indices[start : start + max(1, EMBED_BATCH_SIZE)]
        ]
        vectors = _normalize_embedding_batch(
            _embed_documents([chunk.text for chunk in sample_chunks])
        )
        if training_vectors is None:
            dimension = int(vectors.shape[1])
            if embedding_dimension is not None and dimension != embedding_dimension:
                raise RuntimeError(
                    f"Embedding dimension changed during IVF build: "
                    f"expected {embedding_dimension}, got {dimension}."
                )
            training_vectors = np.empty(
                (training_count, dimension), dtype=np.float32
            )
        training_vectors[start : start + len(vectors)] = vectors
        completed = start + len(vectors)
        print(
            f"  IVF training embeddings {completed}/{training_count}",
            flush=True,
        )

    dimension = int(training_vectors.shape[1])
    quantizer = faiss.IndexFlatIP(dimension)
    index = faiss.IndexIVFFlat(
        quantizer, dimension, nlist, faiss.METRIC_INNER_PRODUCT
    )
    print("  IVF centroid training started", flush=True)
    index.train(training_vectors)
    print("  IVF centroid training complete", flush=True)

    for start in range(0, count, max(1, EMBED_BATCH_SIZE)):
        batch_end = min(start + max(1, EMBED_BATCH_SIZE), count)
        batch_indices = np.arange(start, batch_end, dtype=np.int64)
        sample_positions = np.searchsorted(sample_indices, batch_indices)
        sampled_mask = sample_positions < len(sample_indices)
        valid_positions = np.flatnonzero(sampled_mask)
        sampled_mask[valid_positions] = (
            sample_indices[sample_positions[valid_positions]]
            == batch_indices[valid_positions]
        )

        vectors = np.empty((len(batch_indices), dimension), dtype=np.float32)
        sampled_rows = np.searchsorted(sample_indices, batch_indices[sampled_mask])
        vectors[sampled_mask] = training_vectors[sampled_rows]
        unsampled_offsets = np.flatnonzero(~sampled_mask)
        if len(unsampled_offsets):
            unsampled_chunks = [
                chunks[start + int(offset)] for offset in unsampled_offsets
            ]
            vectors[unsampled_offsets] = _normalize_embedding_batch(
                _embed_documents([chunk.text for chunk in unsampled_chunks])
            )
        index.add(vectors)
        print(f"  indexed {batch_end}/{count}", flush=True)
    del training_vectors

    index.nprobe = nprobe
    destination = index_dir / "faiss_ivf.index"
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".faiss-ivf-", suffix=".index", dir=index_dir
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    try:
        faiss.write_index(index, str(temporary_path))
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)
    with _CACHE_LOCK:
        _FAISS_INDEX_CACHE.pop(str(destination.resolve()), None)
    return dimension, nlist, nprobe


def build_index(
    chunks: list[Chunk],
    index_dir: Path,
    utility_questions_path: Path | None = None,
    source_inventory: dict[str, dict[str, Any]] | None = None,
    completeness_audit: dict[str, Any] | None = None,
    vector_index: str = "hnsw",
) -> None:
    import numpy as np
    build_started = time.time()
    if vector_index not in {"hnsw", "ivf"}:
        raise ValueError("vector_index must be either 'hnsw' or 'ivf'.")
    with _BUILD_LOCK, _index_file_lock(index_dir):
        index_dir.mkdir(parents=True, exist_ok=True)
        manifest_path = index_dir / INDEX_MANIFEST
        if manifest_path.is_file():
            try:
                existing_manifest = json.loads(
                    manifest_path.read_text(encoding="utf-8")
                )
            except (OSError, json.JSONDecodeError) as error:
                raise RuntimeError(
                    f"Could not read existing index manifest at {manifest_path}; "
                    "refusing to replace an index with unknown backend."
                ) from error
            existing_backend = (
                existing_manifest.get("vector_index", "chroma_hnsw")
                if isinstance(existing_manifest, dict)
                else None
            )
            requested_backend = (
                "faiss_ivf_flat" if vector_index == "ivf" else "chroma_hnsw"
            )
            if existing_backend != requested_backend:
                raise RuntimeError(
                    f"Index at {index_dir} uses backend {existing_backend!r}; "
                    f"refusing to replace it with {requested_backend!r}. "
                    "Choose a separate --index-dir to preserve both indexes."
                )
        (index_dir / INDEX_MANIFEST).unlink(missing_ok=True)
        n = len(chunks)
        first_dim: int | None = None
        ivf_nlist: int | None = None
        ivf_nprobe: int | None = None
        if vector_index == "ivf":
            first_dim, ivf_nlist, ivf_nprobe = _build_faiss_ivf_index(
                chunks, index_dir
            )
        else:
            hnsw_metadata = _chroma_hnsw_metadata()
            client = _get_chroma_client(index_dir, reset=True)
            with _CHROMA_LOCK:
                try:
                    client.delete_collection(COLLECTION)
                except Exception:
                    pass
                coll = client.create_collection(
                    COLLECTION, metadata=hnsw_metadata
                )
            keep_graph_embeddings = n <= MAX_GRAPH_CHUNKS
            indexed_embeddings: list[np.ndarray] = []
            macro_batch_size = max(EMBED_BATCH_SIZE, CHROMA_UPSERT_BATCH_SIZE)
            for macro_start in range(0, n, macro_batch_size):
                macro_chunks = chunks[macro_start : macro_start + macro_batch_size]
                macro_vecs: list[list[float]] = []
                for sub_start in range(0, len(macro_chunks), max(1, EMBED_BATCH_SIZE)):
                    sub_batch = macro_chunks[sub_start : sub_start + max(1, EMBED_BATCH_SIZE)]
                    vecs = _embed_documents([c.text for c in sub_batch])
                    macro_vecs.extend(vecs)
                    if first_dim is None and vecs:
                        first_dim = len(vecs[0])
                if keep_graph_embeddings:
                    indexed_embeddings.extend(np.asarray(macro_vecs, dtype=np.float32))
                with _CHROMA_LOCK:
                    coll.add(
                        ids=[c.chunk_id for c in macro_chunks],
                        documents=[c.text for c in macro_chunks],
                        metadatas=[_chroma_safe_metadata(c.metadata()) for c in macro_chunks],
                        embeddings=macro_vecs,
                    )
                print(f"  indexed {min(macro_start + len(macro_chunks), n)}/{n}", flush=True)

        if vector_index == "hnsw" and keep_graph_embeddings and indexed_embeddings:
            utility_embeddings = None
            if utility_questions_path is not None:
                questions_by_id = load_utility_questions(utility_questions_path)
                non_empty_pairs = [
                    (idx, "\n".join(questions_by_id[chunk.chunk_id]))
                    for idx, chunk in enumerate(chunks)
                    if questions_by_id.get(chunk.chunk_id)
                ]
                if non_empty_pairs:
                    dim = int(indexed_embeddings[0].shape[0])
                    utility_embeddings = np.zeros((len(chunks), dim), dtype=np.float32)
                    valid_indices, valid_questions = zip(*non_empty_pairs)
                    utility_embeddings[list(valid_indices)] = np.asarray(
                        embed_texts(list(valid_questions)), dtype=np.float32
                    )
            graph = build_chunk_graph(
                chunks,
                np.asarray(indexed_embeddings, dtype=np.float32),
                utility_embeddings=utility_embeddings,
            )
            graph.save(index_dir)

        build_lexical_index(chunks, index_dir)
        if vector_index == "ivf":
            lexical_path = index_dir / "lexical.sqlite3"
            with _sqlite_session(lexical_path, readonly=False) as connection:
                connection.execute(
                    """
                    CREATE TABLE IF NOT EXISTS faiss_id_map (
                        vector_id INTEGER PRIMARY KEY,
                        chunk_id TEXT NOT NULL UNIQUE
                    )
                    """
                )
                connection.executemany(
                    "INSERT INTO faiss_id_map (vector_id, chunk_id) VALUES (?, ?)",
                    ((vector_id, chunk.chunk_id) for vector_id, chunk in enumerate(chunks)),
                )
        _build_and_save_corpus_manifest(
            index_dir,
            chunks=chunks,
            audit=completeness_audit,
            source_inventory=source_inventory,
        )

        embedding_dimension = (
            first_dim
            if first_dim is not None
            else int(_embedding_model().get_sentence_embedding_dimension())
        )
        if vector_index == "hnsw":
            index_params = {
                "space": hnsw_metadata.get("hnsw:space", "cosine"),
                "M": hnsw_metadata.get("hnsw:M", 16),
                "construction_ef": hnsw_metadata.get(
                    "hnsw:construction_ef", 200
                ),
                "search_ef": hnsw_metadata.get("hnsw:search_ef", 100),
            }
        else:
            index_params = {
                "nlist": ivf_nlist,
                "nprobe_default": ivf_nprobe,
                "metric": "inner_product",
            }
        manifest = {
            "embedding_model": EMBED_MODEL,
            "embedding_dimension": embedding_dimension,
            "index_version": INDEX_VERSION,
            "chunk_count": len(chunks),
            "vector_index": (
                "faiss_ivf_flat" if vector_index == "ivf" else "chroma_hnsw"
            ),
            "index_params": index_params,
            "built_at": datetime.now(timezone.utc).isoformat(),
            "build_duration_seconds": round(time.time() - build_started, 1),
            "ivf_nlist": ivf_nlist,
            "ivf_nprobe": ivf_nprobe,
            "sources": source_inventory or {},
            "completeness_audit": completeness_audit or {},
            "utility_questions_path": (
                str(utility_questions_path.resolve())
                if utility_questions_path is not None
                else None
            ),
        }
        _atomic_write_json(index_dir / INDEX_MANIFEST, manifest)
        with _CACHE_LOCK:
            _MANIFEST_CACHE.pop(str((index_dir / INDEX_MANIFEST).resolve()), None)
            _CHUNKS_BY_ID_CACHE.pop(str((index_dir / "chunks.json").resolve()), None)


def _collection_snapshot(collection: Any) -> tuple[list[dict[str, Any]], Any]:
    import numpy as np
    result = collection.get(include=["embeddings", "documents", "metadatas"])
    ids = result.get("ids") or []
    documents = result.get("documents") or [""] * len(ids)
    metadatas = result.get("metadatas") or [{}] * len(ids)
    raw_embeddings = result.get("embeddings")
    if not ids:
        return [], np.empty((0, 0), dtype=np.float32)
    if raw_embeddings is None:
        raise RuntimeError("The vector collection did not return stored embeddings")
    embeddings = np.asarray(raw_embeddings, dtype=np.float32)
    records: list[dict[str, Any]] = []
    for chunk_id, text, metadata in zip(ids, documents, metadatas, strict=True):
        fields = dict(metadata or {})
        section_path = fields.get("section_path")
        if isinstance(section_path, str):
            fields["section_path"] = [
                part for part in section_path.split(" > ") if part
            ]
        records.append(
            {
                "chunk_id": str(chunk_id),
                "text": str(text or ""),
                **fields,
            }
        )
    if embeddings.ndim != 2 or embeddings.shape[0] != len(records):
        raise RuntimeError("The vector collection returned an invalid embedding set")
    return records, embeddings


def _rebuild_graph_from_collection(
    index_dir: Path,
    collection: Any,
    invalidated_ids: set[str],
    utility_questions_path: Path | None,
) -> None:
    import numpy as np
    total_count = int(collection.count())
    if total_count > MAX_GRAPH_CHUNKS:
        return
    records, embeddings = _collection_snapshot(collection)
    previous_graph = None
    try:
        previous_graph = ChunkGraph.load(index_dir)
    except Exception:
        pass
    old_utility: dict[str, Any] = {}
    if previous_graph is not None and previous_graph.utility_embeddings is not None:
        old_utility = dict(
            zip(previous_graph.ids, previous_graph.utility_embeddings, strict=True)
        )
    questions_by_id: dict[str, list[str]] = {}
    if utility_questions_path is not None and utility_questions_path.is_file():
        questions_by_id = load_utility_questions(utility_questions_path)
    utility_embeddings = None
    if old_utility:
        dimension = len(next(iter(old_utility.values())))
        utility_embeddings = np.zeros((len(records), dimension), dtype=np.float32)
        query_indices: list[int] = []
        query_texts: list[str] = []
        for index, record in enumerate(records):
            chunk_id = record["chunk_id"]
            if chunk_id in old_utility and chunk_id not in invalidated_ids:
                utility_embeddings[index] = old_utility[chunk_id]
            elif questions_by_id.get(chunk_id):
                query_indices.append(index)
                query_texts.append("\n".join(questions_by_id[chunk_id]))
        if query_texts:
            for index, vector in zip(
                query_indices, embed_texts(query_texts), strict=True
            ):
                utility_embeddings[index] = vector
    elif questions_by_id:
        query_indices = [
            index
            for index, record in enumerate(records)
            if questions_by_id.get(record["chunk_id"])
        ]
        query_texts = [
            "\n".join(questions_by_id[records[index]["chunk_id"]])
            for index in query_indices
        ]
        if query_texts:
            vectors = embed_texts(query_texts)
            utility_embeddings = np.zeros(
                (len(records), len(vectors[0])), dtype=np.float32
            )
            for index, vector in zip(query_indices, vectors, strict=True):
                utility_embeddings[index] = vector
    graph = build_chunk_graph(
        records,
        embeddings,
        utility_embeddings=utility_embeddings,
    )
    graph.save(index_dir)


def _ensure_chunk_meta_schema(connection: sqlite3.Connection) -> None:
    """Create the B-tree chunk_meta table and indices for < 1 ms 1M-vector lookups."""
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS chunk_meta (
            id TEXT PRIMARY KEY,
            source TEXT,
            domain TEXT,
            pdf_page INTEGER,
            printed_page TEXT,
            section TEXT,
            subsection TEXT,
            chunk_type TEXT,
            parent_id TEXT,
            char_start INTEGER,
            char_end INTEGER,
            citation TEXT,
            text TEXT,
            metadata TEXT
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_chunk_meta_source_page ON chunk_meta(source, pdf_page, char_start)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_chunk_meta_parent ON chunk_meta(parent_id)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_chunk_meta_section ON chunk_meta(source, section)"
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS cross_references (
            id INTEGER PRIMARY KEY,
            chunk_id TEXT NOT NULL,
            source TEXT NOT NULL,
            source_section TEXT,
            source_page INTEGER,
            target_kind TEXT,
            target_id TEXT NOT NULL,
            target_doc TEXT,
            text TEXT NOT NULL,
            source_kind TEXT NOT NULL
        )
        """
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_xref_source ON cross_references(source)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_xref_target "
        "ON cross_references(target_doc, target_id)"
    )
    connection.execute(
        "CREATE INDEX IF NOT EXISTS idx_xref_chunk ON cross_references(chunk_id)"
    )
    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS cross_reference_index_state (
            source TEXT PRIMARY KEY,
            indexed_chunk_count INTEGER NOT NULL,
            reference_count INTEGER NOT NULL
        )
        """
    )


def _extract_cross_references(chunk: Chunk) -> list[tuple[Any, ...]]:
    """Extract the first identifier-shaped target following each reference anchor."""
    source_kind = (
        "table_cell"
        if chunk.chunk_type in {"table", "table_row"}
        else "footnote"
        if XREF_FOOTNOTE_RE.search(chunk.text)
        else "prose"
    )
    references: list[tuple[Any, ...]] = []
    seen: set[tuple[str, str | None, str, str, str | None]] = set()
    text = chunk.text
    for anchor in _ANCHOR_RE.finditer(text):
        window_start = anchor.end()
        window = text[window_start : window_start + _ANCHOR_WINDOW_CHARS]
        candidates = [
            (match.start(), pattern_index, kind, match)
            for pattern_index, (pattern, kind) in enumerate(_ID_PATTERNS)
            if (match := pattern.search(window)) is not None
        ]
        if not candidates:
            continue
        _, _, kind, match = min(candidates, key=lambda candidate: (candidate[0], candidate[1]))
        if kind == "name_section_doc":
            target_kind = "Section"
            target_id = match.group("name").strip().rstrip(".,;:")
            target_doc = match.group("doc").rstrip(".,;:")
        elif kind == "name_paren" or kind == "bare_paren":
            target_kind = "Section"
            target_id = match.group("num")
        elif kind == "kind_id":
            target_kind = match.group("kind") or "Section"
            target_id = match.group("id") or match.group("sid") or ""
        elif kind == "name_first":
            target_kind = "Section"
            target_id = match.group("target_name").strip()
        elif kind == "named_doc":
            target_kind = "Document"
            target_id = match.group("doc")
        else:
            continue
        target_id = target_id.rstrip(".,;:")
        if not target_id:
            continue

        if kind == "name_first":
            target_doc = match.group("target_doc").rstrip(".,;:")
        elif kind == "named_doc":
            target_doc = None
        elif kind != "name_section_doc":
            document_match = re.search(
                r"(?:package insert|label|labeling|prescribing information|"
                r"documentation)\s+(?:for|of)\s+([A-Za-z0-9_.\-]+)",
                window,
                re.IGNORECASE,
            )
            target_doc = (
                document_match.group(1).rstrip(".,;:")
                if document_match
                else None
            )
        match_start = window_start + match.start()
        match_end = window_start + match.end()
        key = (
            chunk.source.casefold(),
            chunk.section.casefold() if chunk.section else None,
            target_kind.casefold(),
            target_id.casefold(),
            target_doc.casefold() if target_doc else None,
        )
        if key in seen:
            continue
        seen.add(key)
        sentence_start = max(
            text.rfind(separator, 0, anchor.start())
            for separator in (".", "!", "?", "\n")
        ) + 1
        sentence_end_candidates = [
            position
            for separator in (".", "!", "?", "\n")
            if (position := text.find(separator, match_end)) >= 0
        ]
        sentence_end = (
            min(sentence_end_candidates) + 1
            if sentence_end_candidates
            else len(text)
        )
        reference_text = " ".join(
            text[sentence_start:sentence_end].split()
        )
        if not reference_text:
            continue
        references.append(
            (
                chunk.chunk_id,
                chunk.source,
                chunk.section,
                chunk.pdf_page,
                target_kind,
                target_id,
                target_doc,
                reference_text,
                source_kind,
            )
        )
    return references


def _deduplicated_cross_reference_rows(
    chunks: list[Chunk],
) -> list[tuple[Any, ...]]:
    """Collapse identical extracted references from overlapping chunks in a batch."""
    rows: list[tuple[Any, ...]] = []
    seen: set[tuple[str, str, str, str, str, str]] = set()
    for chunk in chunks:
        for row in _extract_cross_references(chunk):
            key = (
                str(row[1]).casefold(),
                str(row[2] or "").casefold(),
                str(row[4]).casefold(),
                str(row[5]).casefold(),
                str(row[6] or "").casefold(),
                str(row[7]).casefold(),
            )
            if key in seen:
                continue
            seen.add(key)
            rows.append(row)
    return rows
def _update_lexical_index(
    index_dir: Path,
    deleted_ids: set[str],
    chunks: list[Chunk],
) -> None:
    lexical_path = index_dir / "lexical.sqlite3"
    if not lexical_path.is_file():
        raise FileNotFoundError(
            f"Lexical index not found at {lexical_path}; run `python src/rag.py build`."
        )
    with _sqlite_session(lexical_path, readonly=False) as connection:
        connection.row_factory = sqlite3.Row
        _ensure_chunk_meta_schema(connection)
        affected_sources: set[str] = set()
        if deleted_ids:
            del_list = sorted(deleted_ids)
            for start in range(0, len(del_list), SQLITE_PARAM_BATCH):
                batch_ids = del_list[start : start + SQLITE_PARAM_BATCH]
                placeholders = ",".join("?" for _ in batch_ids)
                affected_sources.update(
                    str(row["source"])
                    for row in connection.execute(
                        f"SELECT DISTINCT source FROM chunk_meta "
                        f"WHERE id IN ({placeholders}) AND source IS NOT NULL",
                        batch_ids,
                    ).fetchall()
                )
                connection.executemany(
                    "DELETE FROM lexical_chunks WHERE id = ?",
                    ((cid,) for cid in batch_ids),
                )
                connection.executemany(
                    "DELETE FROM chunk_meta WHERE id = ?",
                    ((cid,) for cid in batch_ids),
                )
                connection.executemany(
                    "DELETE FROM cross_references WHERE chunk_id = ?",
                    ((cid,) for cid in batch_ids),
                )
        for start in range(0, len(chunks), 1000):
            batch = chunks[start : start + 1000]
            affected_sources.update(chunk.source for chunk in batch)
            fts_rows = []
            meta_rows = []
            for chunk in batch:
                meta_json = json.dumps(chunk.metadata(), ensure_ascii=False)
                fts_rows.append(
                    (
                        chunk.chunk_id,
                        chunk.text,
                        chunk.source,
                        chunk.domain,
                        chunk.pdf_page,
                        chunk.chunk_type,
                        meta_json,
                    )
                )
                meta_rows.append(
                    (
                        chunk.chunk_id,
                        chunk.source,
                        chunk.domain,
                        chunk.pdf_page,
                        chunk.printed_page,
                        chunk.section,
                        chunk.subsection,
                        chunk.chunk_type,
                        chunk.parent_id,
                        chunk.char_start,
                        chunk.char_end,
                        chunk.citation,
                        chunk.text,
                        meta_json,
                    )
                )
            connection.executemany(
                """
                INSERT INTO lexical_chunks
                    (id, text, source, domain, pdf_page, chunk_type, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                fts_rows,
            )
            connection.executemany(
                """
                INSERT OR REPLACE INTO chunk_meta
                    (id, source, domain, pdf_page, printed_page, section, subsection,
                     chunk_type, parent_id, char_start, char_end, citation, text, metadata)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                meta_rows,
            )
            for chunk in batch:
                connection.execute(
                    "DELETE FROM cross_references WHERE chunk_id = ?",
                    (chunk.chunk_id,),
                )
            reference_rows = _deduplicated_cross_reference_rows(batch)
            if reference_rows:
                connection.executemany(
                    """
                    INSERT INTO cross_references
                        (chunk_id, source, source_section, source_page,
                         target_kind, target_id, target_doc, text, source_kind)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    reference_rows,
                )
        for source in affected_sources:
            row = connection.execute(
                "SELECT COUNT(*) AS chunk_count FROM chunk_meta WHERE source = ?",
                (source,),
            ).fetchone()
            chunk_count = int(row["chunk_count"]) if row else 0
            if chunk_count == 0:
                connection.execute(
                    "DELETE FROM cross_reference_index_state WHERE source = ?",
                    (source,),
                )
                continue
            ref_row = connection.execute(
                "SELECT COUNT(*) AS reference_count FROM cross_references "
                "WHERE source = ?",
                (source,),
            ).fetchone()
            connection.execute(
                """
                INSERT INTO cross_reference_index_state
                    (source, indexed_chunk_count, reference_count)
                VALUES (?, ?, ?)
                ON CONFLICT(source) DO UPDATE SET
                    indexed_chunk_count = excluded.indexed_chunk_count,
                    reference_count = excluded.reference_count
                """,
                (source, chunk_count, int(ref_row["reference_count"]) if ref_row else 0),
            )


def _apply_index_delta(
    index_dir: Path,
    manifest: dict[str, Any],
    sources: dict[str, dict[str, Any]],
    old_chunk_ids: set[str],
    new_chunks: list[Chunk],
    utility_questions_path: Path | None,
) -> None:
    client = _get_chroma_client(index_dir)
    collection = client.get_collection(COLLECTION)
    new_ids = {chunk.chunk_id for chunk in new_chunks}
    if new_chunks:
        for start in range(0, len(new_chunks), max(1, EMBED_BATCH_SIZE)):
            batch = new_chunks[start : start + max(1, EMBED_BATCH_SIZE)]
            embeddings = _embed_documents([chunk.text for chunk in batch])
            collection.upsert(
                ids=[chunk.chunk_id for chunk in batch],
                documents=[chunk.text for chunk in batch],
                metadatas=[_chroma_safe_metadata(chunk.metadata()) for chunk in batch],
                embeddings=embeddings,
            )
    deleted_ids = old_chunk_ids - new_ids
    if deleted_ids:
        del_sorted = sorted(deleted_ids)
        for start in range(0, len(del_sorted), CHROMA_UPSERT_BATCH_SIZE):
            collection.delete(ids=del_sorted[start : start + CHROMA_UPSERT_BATCH_SIZE])
    _update_lexical_index(index_dir, old_chunk_ids, new_chunks)
    _build_and_save_corpus_manifest(index_dir, source_inventory=sources)
    _rebuild_graph_from_collection(
        index_dir,
        collection,
        old_chunk_ids | new_ids,
        utility_questions_path,
    )
    manifest["sources"] = sources
    manifest["chunk_count"] = int(collection.count())
    if utility_questions_path is not None:
        manifest["utility_questions_path"] = str(utility_questions_path.resolve())
    _atomic_write_json(index_dir / INDEX_MANIFEST, manifest)
    with _CACHE_LOCK:
        _MANIFEST_CACHE.pop(str((index_dir / INDEX_MANIFEST).resolve()), None)
        _CHUNKS_BY_ID_CACHE.pop(str((index_dir / "chunks.json").resolve()), None)


def _load_chunks_by_id_cache(index_dir: Path) -> dict[str, dict[str, Any]] | None:
    """Load and mtime-cache `chunks.json` if small (< 50 MB); skipped for 1M-vector corpora."""
    chunks_path = index_dir / "chunks.json"
    if not chunks_path.is_file():
        return None
    cache_key = str(chunks_path.resolve())
    try:
        stat = chunks_path.stat()
        if stat.st_size > MAX_CHUNKS_JSON_CACHE_BYTES:
            return None
        mtime = stat.st_mtime
        with _CACHE_LOCK:
            cached = _CHUNKS_BY_ID_CACHE.get(cache_key)
            if cached is not None and cached[0] == mtime:
                return cached[1]
        raw = json.loads(chunks_path.read_text(encoding="utf-8"))
        if not isinstance(raw, list):
            return None
        by_id: dict[str, dict[str, Any]] = {}
        for item in raw:
            if not isinstance(item, dict):
                continue
            cid = item.get("id") or item.get("chunk_id")
            if not cid:
                continue
            meta = item.get("metadata")
            if not isinstance(meta, dict):
                meta = {
                    k: v
                    for k, v in item.items()
                    if k not in {"id", "chunk_id", "text"}
                }
            by_id[str(cid)] = {
                "id": str(cid),
                "text": str(item.get("text") or ""),
                "metadata": meta,
            }
        with _CACHE_LOCK:
            _CHUNKS_BY_ID_CACHE[cache_key] = (mtime, by_id)
        return by_id
    except Exception:
        return None


def get_index_chunks(
    chunk_ids: list[str], index_dir: Path
) -> list[dict[str, Any]]:
    """Fetch stored chunk text and metadata in the requested ID order (< 1 ms via SQLite PK at 1M vectors)."""
    if not chunk_ids:
        return []
    # 1. Fast path via indexed SQLite chunk_meta table (O(log N) primary-key lookup, zero RAM bloat)
    lexical_path = index_dir / "lexical.sqlite3"
    if lexical_path.is_file():
        try:
            by_id_sql: dict[str, dict[str, Any]] = {}
            unique_ids = list(dict.fromkeys(str(cid) for cid in chunk_ids if cid))
            with _sqlite_session(lexical_path, readonly=True) as conn:
                conn.row_factory = sqlite3.Row
                for start in range(0, len(unique_ids), SQLITE_PARAM_BATCH):
                    batch = unique_ids[start : start + SQLITE_PARAM_BATCH]
                    placeholders = ",".join("?" for _ in batch)
                    rows = conn.execute(
                        f"SELECT id, text, metadata FROM chunk_meta WHERE id IN ({placeholders})",
                        batch,
                    ).fetchall()
                    for row in rows:
                        cid = str(row["id"])
                        by_id_sql[cid] = {
                            "id": cid,
                            "text": str(row["text"] or ""),
                            "metadata": json.loads(row["metadata"]) if row["metadata"] else {},
                        }
            if len(by_id_sql) == len(unique_ids):
                return [by_id_sql[cid] for cid in chunk_ids if cid in by_id_sql]
        except Exception:
            pass

    # 2. Secondary path via small chunks.json cache
    cached_by_id = _load_chunks_by_id_cache(index_dir)
    if cached_by_id is not None and all(cid in cached_by_id for cid in chunk_ids):
        return [cached_by_id[cid] for cid in chunk_ids if cid in cached_by_id]

    # 3. Fallback to ChromaDB batched get
    by_id: dict[str, dict[str, Any]] = {}
    unique_ids = list(dict.fromkeys(str(cid) for cid in chunk_ids if cid))
    with _CHROMA_LOCK:
        client = _get_chroma_client(index_dir)
        collection = client.get_collection(COLLECTION)
        for start in range(0, len(unique_ids), SQLITE_PARAM_BATCH):
            batch = unique_ids[start : start + SQLITE_PARAM_BATCH]
            result = collection.get(ids=batch, include=["documents", "metadatas"])
            for chunk_id, text, metadata in zip(
                result["ids"], result["documents"], result["metadatas"], strict=True
            ):
                by_id[chunk_id] = {
                    "id": chunk_id,
                    "text": text,
                    "metadata": metadata or {},
                }
    return [by_id[chunk_id] for chunk_id in chunk_ids if chunk_id in by_id]


def get_adjacent_chunks(
    index_dir: Path,
    source: str,
    pdf_page: int,
    *,
    page_window: int = 1,
    parent_id: str | None = None,
    section: str | None = None,
    chunk_types: tuple[str, ...] | None = None,
    limit: int = 12,
) -> list[dict[str, Any]]:
    """Fetch sibling/continuation chunks from the same or adjacent pages via SQLite B-tree index in < 1 ms."""
    lexical_path = index_dir / "lexical.sqlite3"
    if not lexical_path.is_file() or limit <= 0:
        return []
    try:
        with _sqlite_session(lexical_path, readonly=True) as conn:
            conn.row_factory = sqlite3.Row
            clauses = ["source = ?", "pdf_page BETWEEN ? AND ?"]
            params: list[Any] = [source, max(1, pdf_page - page_window), pdf_page + page_window]
            if parent_id:
                clauses.append("parent_id = ?")
                params.append(parent_id)
            if section:
                clauses.append("section = ?")
                params.append(section)
            if chunk_types:
                placeholders = ",".join("?" for _ in chunk_types)
                clauses.append(f"chunk_type IN ({placeholders})")
                params.extend(chunk_types)
            params.append(int(limit))
            rows = conn.execute(
                "SELECT id, text, metadata FROM chunk_meta WHERE "
                + " AND ".join(clauses)
                + " ORDER BY pdf_page ASC, char_start ASC LIMIT ?",
                params,
            ).fetchall()
            return [
                {
                    "id": str(row["id"]),
                    "text": str(row["text"] or ""),
                    "metadata": json.loads(row["metadata"]) if row["metadata"] else {},
                }
                for row in rows
            ]
    except Exception:
        return []


def build_lexical_index(chunks: list[Chunk], index_dir: Path) -> None:
    """Build an on-disk FTS5 + B-tree metadata index for fast lexical and structural retrieval at 1M vectors."""
    index_dir.mkdir(parents=True, exist_ok=True)
    descriptor, temporary_name = tempfile.mkstemp(
        prefix=".lexical-index-",
        suffix=".sqlite3",
        dir=index_dir,
    )
    os.close(descriptor)
    temporary_path = Path(temporary_name)
    destination = index_dir / "lexical.sqlite3"
    try:
        with _sqlite_session(temporary_path, readonly=False) as connection:
            connection.row_factory = sqlite3.Row
            connection.execute(
                """
                CREATE VIRTUAL TABLE lexical_chunks USING fts5(
                    id UNINDEXED,
                    text,
                    source UNINDEXED,
                    domain UNINDEXED,
                    pdf_page UNINDEXED,
                    chunk_type UNINDEXED,
                    metadata UNINDEXED,
                    tokenize = 'unicode61'
                )
                """
            )
            _ensure_chunk_meta_schema(connection)
            source_chunk_counts: dict[str, int] = {}
            for start in range(0, len(chunks), 1000):
                batch = chunks[start : start + 1000]
                fts_rows = []
                meta_rows = []
                for chunk in batch:
                    source_chunk_counts[chunk.source] = (
                        source_chunk_counts.get(chunk.source, 0) + 1
                    )
                    meta_json = json.dumps(chunk.metadata(), ensure_ascii=False)
                    fts_rows.append(
                        (
                            chunk.chunk_id,
                            chunk.text,
                            chunk.source,
                            chunk.domain,
                            chunk.pdf_page,
                            chunk.chunk_type,
                            meta_json,
                        )
                    )
                    meta_rows.append(
                        (
                            chunk.chunk_id,
                            chunk.source,
                            chunk.domain,
                            chunk.pdf_page,
                            chunk.printed_page,
                            chunk.section,
                            chunk.subsection,
                            chunk.chunk_type,
                            chunk.parent_id,
                            chunk.char_start,
                            chunk.char_end,
                            chunk.citation,
                            chunk.text,
                            meta_json,
                        )
                    )
                connection.executemany(
                    """
                    INSERT INTO lexical_chunks
                        (id, text, source, domain, pdf_page, chunk_type, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    fts_rows,
                )
                connection.executemany(
                    """
                    INSERT INTO chunk_meta
                        (id, source, domain, pdf_page, printed_page, section, subsection,
                         chunk_type, parent_id, char_start, char_end, citation, text, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    meta_rows,
                )
                reference_rows = _deduplicated_cross_reference_rows(batch)
                if reference_rows:
                    connection.executemany(
                        """
                        INSERT INTO cross_references
                            (chunk_id, source, source_section, source_page,
                             target_kind, target_id, target_doc, text, source_kind)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """,
                        reference_rows,
                    )
            for source, chunk_count in source_chunk_counts.items():
                reference_count = connection.execute(
                    "SELECT COUNT(*) FROM cross_references WHERE source = ?",
                    (source,),
                ).fetchone()[0]
                connection.execute(
                    """
                    INSERT INTO cross_reference_index_state
                        (source, indexed_chunk_count, reference_count)
                    VALUES (?, ?, ?)
                    """,
                    (source, chunk_count, reference_count),
                )
            connection.execute("PRAGMA journal_mode=DELETE;")
        os.replace(temporary_path, destination)
    finally:
        temporary_path.unlink(missing_ok=True)


def _index_where(
    page: int | None,
    table_only: bool,
    domain: str | None,
    sources: list[str] | None = None,
) -> dict[str, Any] | None:
    filters: list[dict[str, Any]] = []
    if page is not None:
        filters.append({"pdf_page": page})
    if table_only:
        filters.append({"chunk_type": {"$in": ["table", "table_row"]}})
    if domain is not None:
        filters.append({"domain": domain})
    if sources:
        filters.append({"source": {"$in": sources}})
    if len(filters) > 1:
        return {"$and": filters}
    return filters[0] if filters else None


def _sanitize_fts_terms(terms: list[str]) -> list[str]:
    all_tokens: list[str] = []
    filtered_tokens: list[str] = []
    seen: set[str] = set()

    def _add_token(tok: str) -> None:
        if not tok or (len(tok) == 1 and not tok.isdigit()):
            return
        low = tok.lower()
        if low in seen:
            return
        seen.add(low)
        escaped = tok.replace('"', '""')
        all_tokens.append(escaped)
        if low not in FTS_STOPWORDS:
            filtered_tokens.append(escaped)

    for raw in terms:
        if not raw:
            continue
        for match in FTS_TERM_RE.finditer(str(raw)):
            token = match.group(0).strip(".-/")
            _add_token(token)
            # Also index sub-parts of compound identifiers (e.g. "240.14a-8" -> "240", "14a")
            # Do NOT emit single-digit sub-parts (like "4" and "1" from "4.1") because single digits
            # match nearly every chunk in a 1,000,000-vector index.
            if any(sep in token for sep in (".", "-", "/")):
                for sub in re.split(r"[.\-/]+", token):
                    if len(sub) >= 2:
                        _add_token(sub)
    return filtered_tokens if filtered_tokens else all_tokens


def _term_specificity_key(term: str) -> tuple[int, int, int]:
    """Rank FTS terms by discriminative power (compound/numeric identifiers > rare/long words)."""
    has_sep_or_digit = int(any(ch.isdigit() or ch in ".-/" for ch in term))
    has_upper = int(any(ch.isupper() for ch in term))
    return (has_sep_or_digit, has_upper, len(term))


def query_lexical_index(
    index_dir: Path,
    terms: list[str],
    top_k: int,
    page: int | None = None,
    table_only: bool = False,
    domain: str | None = None,
    sources: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Return top BM25 matches from the persisted SQLite FTS5 index using a fast AND -> OR cascade."""
    if top_k <= 0:
        return []
    clean_terms = _sanitize_fts_terms(terms)
    if not clean_terms:
        return []
    lexical_path = index_dir / "lexical.sqlite3"
    if not lexical_path.is_file():
        raise FileNotFoundError(
            f"Lexical index not found at {lexical_path}; rebuild the index "
            "with `python src/rag.py build`."
        )

    ranked_terms = sorted(clean_terms, key=_term_specificity_key, reverse=True)
    extra_filters: list[str] = []
    extra_params: list[Any] = []
    if page is not None:
        extra_filters.append("pdf_page = ?")
        extra_params.append(page)
    if table_only:
        extra_filters.append("chunk_type IN (?, ?)")
        extra_params.extend(["table", "table_row"])
    if domain is not None:
        extra_filters.append("domain = ?")
        extra_params.append(domain)
    if sources:
        placeholders = ",".join("?" for _ in sources)
        extra_filters.append(f"source IN ({placeholders})")
        extra_params.extend(sources)

    results: list[dict[str, Any]] = []
    seen_ids: set[str] = set()

    def _run_fts_query( conn: sqlite3.Connection, match_expr: str, limit: int ) -> None:
        where_clauses = ["lexical_chunks MATCH ?", *extra_filters]
        params: list[Any] = [match_expr, *extra_params, int(limit)]
        rows = conn.execute(
            """
            SELECT id, text, metadata, bm25(lexical_chunks) AS score
            FROM lexical_chunks
            WHERE """
            + " AND ".join(where_clauses)
            + " ORDER BY score, id LIMIT ?",
            params,
        ).fetchall()
        for row in rows:
            cid = str(row["id"])
            if cid in seen_ids:
                continue
            seen_ids.add(cid)
            results.append(
                {
                    "id": cid,
                    "text": row["text"],
                    "metadata": json.loads(row["metadata"]),
                    "bm25_score": row["score"],
                }
            )
            if len(results) >= top_k:
                break

    with _sqlite_session(lexical_path, readonly=True) as connection:
        connection.row_factory = sqlite3.Row
        # Phase 1: High-precision intersection (AND) of top discriminative terms (instant at 1M vectors)
        if len(ranked_terms) >= 2:
            and_terms = ranked_terms[: min(4, len(ranked_terms))]
            and_expr = " AND ".join(f'"{t}"' for t in and_terms)
            _run_fts_query(connection, and_expr, top_k)
        if len(results) < top_k and len(ranked_terms) >= 3:
            pair_expr = " AND ".join(f'"{t}"' for t in ranked_terms[:2])
            _run_fts_query(connection, pair_expr, top_k)
        # Phase 2: Broad recall (OR) bounded to top 10 discriminative terms
        if len(results) < top_k:
            or_terms = ranked_terms[:10]
            or_expr = " OR ".join(f'"{t}"' for t in or_terms)
            _run_fts_query(connection, or_expr, top_k)

    return results[:top_k]


def query_cross_references(
    index_dir: Path,
    *,
    target_kind: str | None = None,
    target_id: str | None = None,
    source: str | None = None,
    sources: list[str] | None = None,
    target_doc: str | None = None,
    domain: str | None = None,
    page: int | None = None,
    limit: int = 400,
) -> tuple[bool, list[dict[str, Any]], bool]:
    """Return whether the requested source scope is indexed, matching reference chunks, and truncation state."""
    if limit <= 0:
        raise ValueError("limit must be positive")
    lexical_path = index_dir / "lexical.sqlite3"
    if not lexical_path.is_file():
        raise FileNotFoundError(
            f"Lexical index not found at {lexical_path}; rebuild the index."
        )

    requested_sources = list(
        dict.fromkeys([*(sources or []), *([source] if source else [])])
    )
    with _sqlite_session(lexical_path, readonly=True) as connection:
        connection.row_factory = sqlite3.Row
        tables = {
            str(row["name"])
            for row in connection.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table'"
            ).fetchall()
        }
        required_tables = {
            "chunk_meta",
            "cross_references",
            "cross_reference_index_state",
        }
        if not required_tables.issubset(tables):
            return False, [], False

        source_clauses: list[str] = []
        source_params: list[Any] = []
        if requested_sources:
            placeholders = ",".join("?" for _ in requested_sources)
            source_clauses.append(f"source IN ({placeholders})")
            source_params.extend(requested_sources)
        if domain is not None:
            source_clauses.append("domain = ?")
            source_params.append(domain)
        scope_where = (
            f" WHERE {' AND '.join(source_clauses)}" if source_clauses else ""
        )
        actual_sources = connection.execute(
            "SELECT source, COUNT(*) AS chunk_count FROM chunk_meta"
            + scope_where
            + " GROUP BY source",
            source_params,
        ).fetchall()
        if requested_sources:
            actual_counts = {
                str(row["source"]): int(row["chunk_count"])
                for row in actual_sources
            }
            if any(name not in actual_counts for name in requested_sources):
                return False, [], False
        else:
            actual_counts = {
                str(row["source"]): int(row["chunk_count"])
                for row in actual_sources
            }
        if not actual_counts:
            return False, [], False

        indexed_counts = {
            str(row["source"]): int(row["indexed_chunk_count"])
            for row in connection.execute(
                "SELECT source, indexed_chunk_count "
                "FROM cross_reference_index_state"
            ).fetchall()
        }
        if any(
            indexed_counts.get(name) != chunk_count
            for name, chunk_count in actual_counts.items()
        ):
            return False, [], False

        filters: list[str] = []
        params: list[Any] = []
        if target_kind is not None:
            filters.append("x.target_kind = ? COLLATE NOCASE")
            params.append(target_kind)
        if target_id is not None:
            filters.append("x.target_id = ? COLLATE NOCASE")
            params.append(target_id)
        if target_doc is not None:
            filters.append("x.target_doc LIKE ? COLLATE NOCASE")
            params.append(f"%{target_doc}%")
        if requested_sources:
            placeholders = ",".join("?" for _ in requested_sources)
            filters.append(f"x.source IN ({placeholders})")
            params.extend(requested_sources)
        if domain is not None:
            filters.append("m.domain = ?")
            params.append(domain)
        if page is not None:
            filters.append("x.source_page = ?")
            params.append(page)
        where_sql = f" WHERE {' AND '.join(filters)}" if filters else ""
        rows = connection.execute(
            """
            SELECT x.chunk_id, x.source, x.source_section, x.source_page,
                   x.target_kind, x.target_id, x.target_doc, x.text,
                   x.source_kind, m.text AS chunk_text, m.metadata
            FROM cross_references AS x
            JOIN chunk_meta AS m ON m.id = x.chunk_id
            """
            + where_sql
            + " ORDER BY x.source, x.source_section, x.source_page, "
            "x.target_kind, x.target_id, x.id LIMIT ?",
            [*params, limit + 1],
        ).fetchall()

    truncated = len(rows) > limit
    grouped: dict[str, dict[str, Any]] = {}
    seen_refs: set[tuple[str, str, str, str]] = set()
    for row in rows[:limit]:
        chunk_id = str(row["chunk_id"])
        ref_key = (
            chunk_id,
            str(row["target_kind"] or ""),
            str(row["target_id"]),
            str(row["text"]),
        )
        if ref_key in seen_refs:
            continue
        seen_refs.add(ref_key)
        hit = grouped.get(chunk_id)
        if hit is None:
            hit = {
                "id": chunk_id,
                "text": str(row["chunk_text"] or ""),
                "metadata": json.loads(row["metadata"] or "{}"),
                "references": [],
            }
            grouped[chunk_id] = hit
        hit["references"].append(
            {
                "source": str(row["source"]),
                "source_section": str(row["source_section"] or ""),
                "source_page": row["source_page"],
                "target_kind": str(row["target_kind"] or ""),
                "target_id": str(row["target_id"]),
                "target_doc": row["target_doc"],
                "text": str(row["text"]),
                "source_kind": str(row["source_kind"]),
            }
        )
    return True, list(grouped.values()), truncated


def check_target_in_corpus(
    index_dir: Path,
    sources: list[str],
    target_id: str,
    *,
    page: int | None = None,
) -> bool:
    """Return whether the target is a known section in the requested sources."""
    if not target_id or not sources:
        return False
    target_lower = target_id.strip().lower()
    if not target_lower:
        return False

    manifest_path = index_dir / CORPUS_MANIFEST
    if not manifest_path.is_file():
        return False
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return False
    if not isinstance(manifest, dict):
        return False

    documents = manifest.get("documents")
    if not isinstance(documents, list):
        return False
    for doc in documents:
        if not isinstance(doc, dict) or doc.get("source") not in sources:
            continue
        sections = doc.get("sections")
        if not isinstance(sections, list):
            continue
        for section in sections:
            sec = str(section).strip().lower()
            if (
                sec == target_lower
                or sec.startswith(target_lower + " ")
                or sec.startswith(target_lower + ".")
            ):
                return True
    return False


def _load_faiss_index(index_dir: Path) -> Any:
    try:
        import faiss
    except ImportError as error:
        raise RuntimeError(
            "The IVF index requires faiss-cpu; install project requirements "
            "before querying it."
        ) from error

    index_path = index_dir / "faiss_ivf.index"
    if not index_path.is_file():
        raise RuntimeError(
            f"IVF index not found at {index_path}; rebuild the IVF index."
        )
    stat = index_path.stat()
    cache_key = str(index_path.resolve())
    with _CACHE_LOCK:
        cached = _FAISS_INDEX_CACHE.get(cache_key)
        if cached is not None and cached[:2] == (stat.st_mtime_ns, stat.st_size):
            return cached[2]
        index = faiss.read_index(str(index_path))
        _FAISS_INDEX_CACHE[cache_key] = (
            stat.st_mtime_ns,
            stat.st_size,
            index,
        )
        return index


def _query_faiss_ivf(
    query_embedding: list[float],
    index_dir: Path,
    top_k: int,
    page: int | None,
    table_only: bool,
    domain: str | None,
    sources: list[str] | None,
    manifest: dict[str, Any],
    query_started: float,
) -> list[dict[str, Any]]:
    import numpy as np

    index = _load_faiss_index(index_dir)
    if index.ntotal == 0:
        elapsed_ms = round((time.time() - query_started) * 1000, 1)
        print(
            f"[query_index] backend=ivf nlist={index.nlist} nprobe=0 "
            f"coverage=0.0 top_k={top_k} returned=0 latency_ms={elapsed_ms}",
            flush=True,
        )
        return []
    try:
        configured_nprobe = int(
            os.environ.get("RAG_IVF_NPROBE", str(manifest.get("ivf_nprobe", 16)))
        )
    except (TypeError, ValueError) as error:
        raise ValueError("RAG_IVF_NPROBE must be a positive integer.") from error
    if configured_nprobe < 1:
        raise ValueError("RAG_IVF_NPROBE must be a positive integer.")
    nprobe = min(index.nlist, configured_nprobe)
    if page is not None or table_only or domain is not None or sources:
        nprobe = index.nlist

    query_vector = _normalize_embedding_batch([query_embedding])
    mapping_path = index_dir / "lexical.sqlite3"
    if not mapping_path.is_file():
        raise RuntimeError(
            f"IVF metadata database not found at {mapping_path}; rebuild the IVF index."
        )

    def load_hits(vector_ids: list[int]) -> dict[int, dict[str, Any]]:
        if not vector_ids:
            return {}
        found: dict[int, dict[str, Any]] = {}
        with _sqlite_session(mapping_path, readonly=True) as connection:
            connection.row_factory = sqlite3.Row
            for start in range(0, len(vector_ids), SQLITE_PARAM_BATCH):
                batch = vector_ids[start : start + SQLITE_PARAM_BATCH]
                placeholders = ",".join("?" for _ in batch)
                filters = [f"f.vector_id IN ({placeholders})"]
                params: list[Any] = list(batch)
                if page is not None:
                    filters.append("m.pdf_page = ?")
                    params.append(page)
                if table_only:
                    filters.append("m.chunk_type IN ('table', 'table_row')")
                if domain is not None:
                    filters.append("m.domain = ?")
                    params.append(domain)
                if sources:
                    placeholders = ",".join("?" for _ in sources)
                    filters.append(f"m.source IN ({placeholders})")
                    params.extend(sources)
                rows = connection.execute(
                    """
                    SELECT f.vector_id, m.id, m.text, m.metadata
                    FROM faiss_id_map AS f
                    JOIN chunk_meta AS m ON m.id = f.chunk_id
                    WHERE """
                    + " AND ".join(filters),
                    params,
                ).fetchall()
                for row in rows:
                    found[int(row["vector_id"])] = {
                        "id": str(row["id"]),
                        "text": str(row["text"] or ""),
                        "metadata": json.loads(row["metadata"] or "{}"),
                    }
        return found

    candidate_count = min(index.ntotal, max(top_k * 4, top_k))
    while True:
        # Some faiss-cpu Python builds expose SearchParametersIVF but their
        # wrapped Index.search method does not accept a params argument.
        with _CACHE_LOCK:
            previous_nprobe = index.nprobe
            index.nprobe = nprobe
            try:
                distances, labels = index.search(query_vector, candidate_count)
            finally:
                index.nprobe = previous_nprobe

        ranked_ids = [
            int(vector_id)
            for vector_id in labels[0]
            if int(vector_id) >= 0
        ]
        hit_by_vector_id = load_hits(ranked_ids)
        hits = []
        for rank, vector_id in enumerate(ranked_ids):
            record = hit_by_vector_id.get(vector_id)
            if record is None:
                continue
            record["distance"] = 1.0 - float(distances[0][rank])
            hits.append(record)
            if len(hits) >= top_k:
                break
        if len(hits) >= top_k or candidate_count >= index.ntotal:
            elapsed_ms = round((time.time() - query_started) * 1000, 1)
            coverage = round(nprobe / index.nlist, 2) if index.nlist else 0.0
            print(
                f"[query_index] backend=ivf nlist={index.nlist} "
                f"nprobe={nprobe} coverage={coverage} top_k={top_k} "
                f"returned={len(hits)} latency_ms={elapsed_ms}",
                flush=True,
            )
            return hits
        candidate_count = min(index.ntotal, candidate_count * 2)


def query_index(
    query: str,
    index_dir: Path,
    top_k: int = 5,
    page: int | None = None,
    table_only: bool = False,
    domain: str | None = None,
    sources: list[str] | None = None,
) -> list[dict[str, Any]]:
    if top_k <= 0:
        return []
    query_started = time.time()
    query_embeddings = embed_texts([query])
    if not query_embeddings or not query_embeddings[0]:
        return []
    manifest = _validate_index_manifest(index_dir, len(query_embeddings[0]))
    vector_index = manifest.get("vector_index", "chroma_hnsw")
    if vector_index == "faiss_ivf_flat":
        return _query_faiss_ivf(
            query_embeddings[0],
            index_dir,
            top_k,
            page,
            table_only,
            domain,
            sources,
            manifest,
            query_started,
        )
    if vector_index != "chroma_hnsw":
        raise RuntimeError(
            f"Unsupported vector index backend {vector_index!r} in {index_dir}."
        )
    where = _index_where(page, table_only, domain, sources)
    kwargs: dict[str, Any] = {
        "query_embeddings": query_embeddings,
        "n_results": int(top_k),
    }
    if where:
        kwargs["where"] = where
    with _CHROMA_LOCK:
        client = _get_chroma_client(index_dir)
        coll = client.get_collection(COLLECTION)
        res = coll.query(**kwargs)
    hits = []
    ids_list = (res.get("ids") or [[]])[0]
    docs_list = (res.get("documents") or [[]])[0]
    metas_list = (res.get("metadatas") or [[]])[0]
    dists_list = (res.get("distances") or [[]])[0] if res.get("distances") else []
    for i, cid in enumerate(ids_list):
        hits.append(
            {
                "id": cid,
                "distance": dists_list[i] if i < len(dists_list) else None,
                "text": docs_list[i] if i < len(docs_list) else "",
                "metadata": metas_list[i] if i < len(metas_list) and metas_list[i] else {},
            }
        )
    index_params = manifest.get("index_params", {})
    if not isinstance(index_params, dict):
        index_params = {}
    elapsed_ms = round((time.time() - query_started) * 1000, 1)
    print(
        f"[query_index] backend=hnsw "
        f"search_ef={index_params.get('search_ef', '?')} "
        f"M={index_params.get('M', '?')} top_k={top_k} "
        f"returned={len(hits)} latency_ms={elapsed_ms}",
        flush=True,
    )
    return hits


# ---------------------------------------------------------------- cli
def cmd_chunks(output_dir: Path) -> None:
    markdown_files = select_markdown_files(output_dir)
    candidate_count = sum(
        1
        for path in output_dir.rglob("*.md")
        if ".progress" not in path.parts
    )
    if len(markdown_files) < candidate_count:
        print(
            f"[chunks] using {len(markdown_files)} active documents; "
            f"skipping {candidate_count - len(markdown_files)} stale "
            "conversion(s)"
        )
    chunks = build_chunks(output_dir, markdown_files)
    verify_corpus_completeness(output_dir, markdown_files, chunks)
    _atomic_write_text(
        Path("chunks.jsonl"),
        "\n".join(json.dumps(c.__dict__, ensure_ascii=False) for c in chunks),
    )
    breakdown: dict[str, int] = {}
    for c in chunks:
        breakdown[c.chunk_type] = breakdown.get(c.chunk_type, 0) + 1
    print(f"chunks: {len(chunks)}  breakdown: {breakdown}")
    print("wrote chunks.jsonl")
    for c in chunks[:3]:
        print(f"\n[{c.chunk_id}] type={c.chunk_type} page={c.pdf_page}")
        print(c.text[:280] + ("…" if len(c.text) > 280 else ""))


def cmd_utility_questions(
    output_dir: Path, destination: Path, batch_size: int
) -> None:
    markdown_files = select_markdown_files(output_dir)
    chunks = build_chunks(output_dir, markdown_files)
    generated = generate_utility_questions(
        chunks, destination, batch_size=batch_size
    )
    print(
        f"utility questions: {generated} generated, "
        f"{len(chunks) - generated} already present in {destination}"
    )


def cmd_build(
    output_dir: Path,
    index_dir: Path,
    utility_questions_path: Path | None = None,
    vector_index: str | None = None,
) -> None:
    if vector_index is None:
        vector_index = _existing_vector_index(index_dir) or "hnsw"
    print(f"[build] scanning {output_dir}")
    markdown_files = select_markdown_files(output_dir)
    candidate_count = sum(
        1
        for path in output_dir.rglob("*.md")
        if ".progress" not in path.parts
    )
    if len(markdown_files) < candidate_count:
        print(
            f"[build] using {len(markdown_files)} active documents; "
            f"skipping {candidate_count - len(markdown_files)} stale "
            "conversion(s)"
        )
    chunks = build_chunks(output_dir, markdown_files)
    if not chunks:
        print("ERROR: no chunks; is output/ populated?", flush=True)
        return
    audit = verify_corpus_completeness(output_dir, markdown_files, chunks)
    breakdown: dict[str, int] = {}
    for c in chunks:
        breakdown[c.chunk_type] = breakdown.get(c.chunk_type, 0) + 1
    print(f"[build] {len(chunks)} chunks  {breakdown}")
    _atomic_write_text(
        Path("chunks.jsonl"),
        "\n".join(json.dumps(c.__dict__, ensure_ascii=False) for c in chunks),
    )
    print(f"[build] embedding into {index_dir}")
    source_inventory = _build_source_inventory(
        output_dir, markdown_files, chunks
    )
    build_index(
        chunks,
        index_dir,
        utility_questions_path,
        source_inventory=source_inventory,
        completeness_audit=audit,
        vector_index=vector_index,
    )
    print("[build] done")


def _existing_vector_index(index_dir: Path) -> str | None:
    manifest_path = index_dir / INDEX_MANIFEST
    if not manifest_path.is_file():
        return None
    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(manifest, dict):
        return None
    return {
        "chroma_hnsw": "hnsw",
        "faiss_ivf_flat": "ivf",
    }.get(manifest.get("vector_index", "chroma_hnsw"))


def _read_index_manifest(index_dir: Path) -> dict[str, Any]:
    manifest_path = index_dir / INDEX_MANIFEST
    try:
        value = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise RuntimeError(
            f"Could not read index manifest at {manifest_path}; run `build` first."
        ) from error
    if not isinstance(value, dict):
        raise RuntimeError(f"Index manifest at {manifest_path} is invalid.")
    return value


def _utility_questions_path(
    manifest: dict[str, Any], requested_path: Path | None
) -> Path | None:
    if requested_path is not None:
        return requested_path
    saved_path = manifest.get("utility_questions_path")
    return Path(saved_path) if isinstance(saved_path, str) and saved_path else None


def cmd_add(
    output_dir: Path,
    index_dir: Path,
    utility_questions_path: Path | None = None,
) -> None:
    bootstrap_build = False
    with _BUILD_LOCK, _index_file_lock(index_dir):
        try:
            manifest = _read_index_manifest(index_dir)
        except RuntimeError:
            manifest = {}
        existing_sources = manifest.get("sources")
        required_profile_fields = {
            "title",
            "chunk_count",
            "max_page",
            "table_count",
            "section_paths",
            "tables",
        }
        profiles_complete = isinstance(existing_sources, dict) and all(
            isinstance(record, dict)
            and required_profile_fields.issubset(record)
            for record in existing_sources.values()
        )
        if not profiles_complete:
            bootstrap_build = True
        else:
            _validate_index_manifest(
                index_dir, int(manifest.get("embedding_dimension", 0))
            )
            markdown_files = select_markdown_files(output_dir)
            current_paths = {
                path.relative_to(output_dir).as_posix(): path
                for path in markdown_files
            }
            changed_paths = [
                path
                for relative_path, path in current_paths.items()
                if not isinstance(existing_sources.get(relative_path), dict)
                or existing_sources[relative_path].get("fingerprint")
                != _source_fingerprint(path)
            ]
            removed_paths = set(existing_sources) - set(current_paths)
            if not changed_paths and not removed_paths:
                print("[add] index is up to date")
                return
            if manifest.get("vector_index", "chroma_hnsw") == "faiss_ivf_flat":
                raise RuntimeError(
                    "Incremental updates are not supported for IVF-Flat indexes; "
                    "run a full build to retrain and rebuild the index."
                )
            sources = dict(existing_sources)
            old_chunk_ids: set[str] = set()
            new_chunks: list[Chunk] = []
            for path in changed_paths:
                relative_path = path.relative_to(output_dir).as_posix()
                old_record = sources.pop(relative_path, {})
                old_ids = old_record.get("chunk_ids", [])
                if "chunk_ids" not in old_record or not isinstance(old_ids, list):
                    raise RuntimeError(
                        f"Invalid chunk inventory for {relative_path}; run `build`."
                    )
                old_chunk_ids.update(str(chunk_id) for chunk_id in old_ids)
                document_chunks = build_chunks(output_dir, [path])
                new_chunks.extend(document_chunks)
                record = _build_source_inventory(
                    output_dir, [path], document_chunks
                )[relative_path]
                sources[relative_path] = record
            for relative_path in removed_paths:
                record = sources.pop(relative_path)
                old_ids = record.get("chunk_ids", [])
                if "chunk_ids" not in record or not isinstance(old_ids, list):
                    raise RuntimeError(
                        f"Invalid chunk inventory for {relative_path}; run `build`."
                    )
                old_chunk_ids.update(str(chunk_id) for chunk_id in old_ids)
            questions_path = _utility_questions_path(
                manifest, utility_questions_path
            )
            _apply_index_delta(
                index_dir,
                manifest,
                sources,
                old_chunk_ids,
                new_chunks,
                questions_path,
            )
            print(
                f"[add] updated {len(changed_paths)} source(s), "
                f"removed {len(removed_paths)}, added {len(new_chunks)} chunk(s)"
            )
    if bootstrap_build:
        print(
            "[add] source inventory or document profiles are missing; "
            "running one full build to initialize them"
        )
        cmd_build(output_dir, index_dir, utility_questions_path)


def cmd_delete(source: str, index_dir: Path) -> None:
    with _BUILD_LOCK, _index_file_lock(index_dir):
        manifest = _read_index_manifest(index_dir)
        if manifest.get("vector_index", "chroma_hnsw") == "faiss_ivf_flat":
            raise RuntimeError(
                "Incremental deletes are not supported for IVF-Flat indexes; "
                "run a full build to retrain and rebuild the index."
            )
        sources = manifest.get("sources")
        if not isinstance(sources, dict):
            raise RuntimeError(
                "Index has no source inventory; run `python src/rag.py build` first."
            )
        matches = [
            key
            for key, record in sources.items()
            if key == source
            or (isinstance(record, dict) and record.get("source") == source)
        ]
        if not matches:
            raise ValueError(f"Source not found in index: {source}")
        if len(matches) > 1:
            raise ValueError(
                f"Source name {source!r} is ambiguous; use one of: "
                + ", ".join(matches)
            )
        source_key = matches[0]
        record = sources.pop(source_key)
        chunk_ids = record.get("chunk_ids", [])
        if "chunk_ids" not in record or not isinstance(chunk_ids, list):
            raise RuntimeError(f"Invalid chunk inventory for {source_key}; run `build`.")
        _validate_index_manifest(
            index_dir, int(manifest.get("embedding_dimension", 0))
        )
        _apply_index_delta(
            index_dir,
            manifest,
            sources,
            {str(chunk_id) for chunk_id in chunk_ids},
            [],
            _utility_questions_path(manifest, None),
        )
        print(f"[delete] removed {source_key}")


def cmd_query(
    q: str,
    index_dir: Path,
    top_k: int,
    page: int | None,
    table_only: bool,
    domain: str | None = None,
) -> None:
    hits = query_index(q, index_dir, top_k, page, table_only, domain)
    if not hits:
        print("no results")
        return
    for i, h in enumerate(hits, 1):
        m = h["metadata"]
        d = f"{h['distance']:.4f}" if h["distance"] is not None else "?"
        print(f"\n--- [{i}] d={d}  {m['citation']}  type={m['chunk_type']}")
        if m["section"]:
            print(
                f"    § {m['section']}"
                + (f" > {m['subsection']}" if m["subsection"] else "")
            )
        if m["caption"]:
            print(f"    caption: {m['caption']}")
        context_text = m.get("parent_text") or h["text"]
        print("    " + context_text[:350].replace("\n", " ")[:350])


def cmd_stats(index_dir: Path) -> None:
    manifest = _read_index_manifest(index_dir)
    if manifest.get("vector_index", "chroma_hnsw") == "faiss_ivf_flat":
        index = _load_faiss_index(index_dir)
        print(f"chunks: {index.ntotal}")
        return
    with _CHROMA_LOCK:
        client = _get_chroma_client(index_dir)
        coll = client.get_collection(COLLECTION)
        count = coll.count()
    print(f"chunks: {count}")


def cmd_xrefs(index_dir: Path, source: str | None, limit: int) -> None:
    populated, hits, truncated = query_cross_references(
        index_dir,
        source=source,
        limit=limit,
    )
    if not populated:
        raise RuntimeError(
            "The structural reference index is not populated for this scope; "
            "run `python src/rag.py build` to index the corpus."
        )
    records = [
        {
            **reference,
            "chunk_id": hit["id"],
            "citation": (hit.get("metadata") or {}).get("citation", ""),
        }
        for hit in hits
        for reference in hit["references"]
    ]
    print(json.dumps(records, indent=2, ensure_ascii=False))
    if truncated:
        print(
            f"[xrefs] output limited to {limit} extracted references",
            file=sys.stderr,
        )


def cmd_inspect(chunk_id: str) -> None:
    path = Path("chunks.jsonl")
    if not path.is_file():
        print("no chunks.jsonl; run `python rag.py chunks` first")
        return
    for line in path.open(encoding="utf-8"):
        d = json.loads(line)
        if d["chunk_id"] == chunk_id:
            print(json.dumps(d, indent=2, ensure_ascii=False))
            return
    print(f"chunk {chunk_id} not found")


def main() -> None:
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("chunks")
    c.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    u = sub.add_parser(
        "utility-questions",
        help="Generate resumable SpectRAG utility questions using OpenRouter.",
    )
    u.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    u.add_argument(
        "--questions-output",
        type=Path,
        default=Path("output/utility-questions.jsonl"),
    )
    u.add_argument("--batch-size", type=int, default=8)
    b = sub.add_parser("build")
    b.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    b.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX)
    b.add_argument(
        "--utility-questions",
        type=Path,
        help="Optional JSONL records with chunk_id and generated question list.",
    )
    b.add_argument(
        "--vector-index",
        choices=("hnsw", "ivf"),
        help="Dense vector backend (defaults to the existing index backend, or HNSW for a new index).",
    )
    a = sub.add_parser("add", help="Incrementally sync changed and removed sources.")
    a.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    a.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX)
    a.add_argument("--utility-questions", type=Path)
    d = sub.add_parser("delete", help="Remove one indexed source.")
    d.add_argument("source", help="Manifest source path or unique source filename.")
    d.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX)
    x = sub.add_parser(
        "xrefs",
        help="Inspect indexed structural references.",
    )
    x.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX)
    x.add_argument("--source", help="Limit output to this indexed source.")
    x.add_argument("--limit", type=int, default=200)
    q = sub.add_parser("query")
    q.add_argument("query")
    q.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX)
    q.add_argument("--top-k", type=int, default=5)
    q.add_argument("--page", type=int)
    q.add_argument("--table", action="store_true")
    q.add_argument("--domain", help="Limit results to a document folder/domain.")
    s = sub.add_parser("stats")
    s.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX)
    i = sub.add_parser("inspect")
    i.add_argument("chunk_id")
    a = p.parse_args()
    if a.cmd == "chunks":
        cmd_chunks(a.output)
    elif a.cmd == "utility-questions":
        if a.batch_size < 1:
            p.error("--batch-size must be positive")
        cmd_utility_questions(a.output, a.questions_output, a.batch_size)
    elif a.cmd == "build":
        cmd_build(
            a.output,
            a.index_dir,
            a.utility_questions,
            vector_index=a.vector_index,
        )
    elif a.cmd == "add":
        cmd_add(a.output, a.index_dir, a.utility_questions)
    elif a.cmd == "delete":
        cmd_delete(a.source, a.index_dir)
    elif a.cmd == "xrefs":
        if a.limit < 1:
            p.error("--limit must be positive")
        cmd_xrefs(a.index_dir, a.source, a.limit)
    elif a.cmd == "query":
        cmd_query(a.query, a.index_dir, a.top_k, a.page, a.table, a.domain)
    elif a.cmd == "stats":
        cmd_stats(a.index_dir)
    elif a.cmd == "inspect":
        cmd_inspect(a.chunk_id)


if __name__ == "__main__":
    main()