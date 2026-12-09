import json
import hashlib
import sqlite3
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from src.rag import (
    EMBED_MODEL,
    INDEX_MANIFEST,
    INDEX_VERSION,
    Chunk,
    _build_and_save_corpus_manifest,
    _build_source_inventory,
    _chroma_hnsw_metadata,
    _extract_cross_references,
    _extract_document_aliases,
    _existing_vector_index,
    _source_fingerprint,
    _update_lexical_index,
    _validate_index_manifest,
    build_chunks,
    build_index,
    build_lexical_index,
    check_target_in_corpus,
    cmd_add,
    load_pages,
    query_index,
    query_lexical_index,
    query_cross_references,
    select_markdown_files,
)


class RagChunkTests(unittest.TestCase):
    def test_build_backend_defaults_to_existing_index_backend(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            index_dir = Path(directory)
            manifest_path = index_dir / INDEX_MANIFEST

            self.assertIsNone(_existing_vector_index(index_dir))

            manifest_path.write_text("{}", encoding="utf-8")
            self.assertEqual(_existing_vector_index(index_dir), "hnsw")

            manifest_path.write_text(
                json.dumps({"vector_index": "faiss_ivf_flat"}),
                encoding="utf-8",
            )
            self.assertEqual(_existing_vector_index(index_dir), "ivf")

    def test_lexical_index_filters_results_by_source(self) -> None:
        chunks = [
            Chunk(
                chunk_id="guide-reference",
                text="See Section 2.1 for required documentation.",
                source="guide.pdf",
                domain="standards",
                pdf_page=3,
                printed_page="3",
                section="Section 4",
                subsection="",
                section_path=["Section 4"],
                chunk_type="prose",
                row_label="",
                caption="",
                citation="[guide.pdf p.3]",
                char_start=0,
                char_end=47,
            ),
            Chunk(
                chunk_id="other-reference",
                text="Refer to Section 2.1 for further details.",
                source="other.pdf",
                domain="standards",
                pdf_page=5,
                printed_page="5",
                section="Section 8",
                subsection="",
                section_path=["Section 8"],
                chunk_type="prose",
                row_label="",
                caption="",
                citation="[other.pdf p.5]",
                char_start=0,
                char_end=42,
            ),
        ]
        with tempfile.TemporaryDirectory() as directory:
            index_dir = Path(directory)
            build_lexical_index(chunks, index_dir)

            scoped_lexical = query_lexical_index(
                index_dir,
                ["required"],
                5,
                sources=["guide.pdf"],
            )

        self.assertEqual(
            {hit["id"] for hit in scoped_lexical},
            {"guide-reference"},
        )

    def test_cross_reference_index_distinguishes_empty_matches_from_legacy(self) -> None:
        chunks = [
            Chunk(
                "guide-reference",
                "See Section 2.1 for required documentation.",
                "guide.pdf",
                "standards",
                3,
                "3",
                "Section 4",
                "",
                [],
                "prose",
                "",
                "",
                "[guide.pdf p.3]",
                0,
                47,
            ),
            Chunk(
                "guide-unrelated",
                "This passage contains no structural reference.",
                "guide.pdf",
                "standards",
                4,
                "4",
                "Section 5",
                "",
                [],
                "prose",
                "",
                "",
                "[guide.pdf p.4]",
                48,
                96,
            ),
        ]
        with tempfile.TemporaryDirectory() as directory:
            index_dir = Path(directory)
            build_lexical_index(chunks, index_dir)

            populated, references, truncated = query_cross_references(
                index_dir,
                target_kind="Section",
                target_id="2.1",
                sources=["guide.pdf"],
            )
            populated_without_match, no_matches, _ = query_cross_references(
                index_dir,
                target_kind="Section",
                target_id="9.9",
                sources=["guide.pdf"],
            )
            with sqlite3.connect(index_dir / "lexical.sqlite3") as connection:
                connection.execute("DROP TABLE cross_reference_index_state")
            legacy_index_populated, legacy_references, _ = (
                query_cross_references(index_dir, sources=["guide.pdf"])
            )

        self.assertTrue(populated)
        self.assertFalse(truncated)
        self.assertEqual(len(references), 1)
        self.assertEqual(references[0]["references"][0]["source_section"], "Section 4")
        self.assertEqual(references[0]["metadata"]["source"], "guide.pdf")
        self.assertTrue(populated_without_match)
        self.assertEqual(no_matches, [])
        self.assertFalse(legacy_index_populated)
        self.assertEqual(legacy_references, [])

    def test_extracts_named_parenthetical_reference_identifiers(self) -> None:
        chunk = Chunk(
            "bracket-reference",
            "[see Warnings and Precautions (5.4)]",
            "lovenox.pdf",
            "medical",
            4,
            "4",
            "Adverse Reactions",
            "",
            [],
            "prose",
            "",
            "",
            "[lovenox.pdf p.4]",
            0,
            38,
        )

        references = _extract_cross_references(chunk)

        self.assertEqual(len(references), 1)
        self.assertEqual(references[0][4:7], ("Section", "5.4", None))
        self.assertIn("Warnings and Precautions (5.4)", references[0][7])

    def test_build_deduplicates_references_from_overlapping_chunks(self) -> None:
        text = "[see Warnings and Precautions (5.4)]"
        chunks = [
            Chunk(
                chunk_id,
                text,
                "lovenox.pdf",
                "medical",
                4,
                "4",
                "Adverse Reactions",
                "",
                [],
                "prose",
                "",
                "",
                "[lovenox.pdf p.4]",
                start,
                start + len(text),
            )
            for chunk_id, start in (("overlap-a", 0), ("overlap-b", 12))
        ]
        chunks.append(
            Chunk(
                "other-source",
                "This passage mentions section 15.4 but has no cross-reference.",
                "other.pdf",
                "medical",
                1,
                "1",
                "Overview",
                "",
                [],
                "prose",
                "",
                "",
                "[other.pdf p.1]",
                0,
                67,
            )
        )
        with tempfile.TemporaryDirectory() as directory:
            index_dir = Path(directory)
            build_lexical_index(chunks, index_dir)
            with sqlite3.connect(index_dir / "lexical.sqlite3") as connection:
                row_count = connection.execute(
                    "SELECT COUNT(*) FROM cross_references "
                    "WHERE source = 'lovenox.pdf'"
                ).fetchone()[0]

            target_is_present = check_target_in_corpus(
                index_dir, ["lovenox.pdf"], "5.4"
            )
            target_is_absent = check_target_in_corpus(
                index_dir, ["other.pdf"], "5.4"
            )

        self.assertEqual(row_count, 1)
        self.assertTrue(target_is_present)
        self.assertFalse(target_is_absent)

    def test_incremental_index_update_replaces_cross_references(self) -> None:
        original = Chunk(
            "replace-reference",
            "See Section 2.1 for required documentation.",
            "guide.pdf",
            "standards",
            3,
            "3",
            "Section 4",
            "",
            [],
            "prose",
            "",
            "",
            "[guide.pdf p.3]",
            0,
            47,
        )
        updated = Chunk(
            "replace-reference",
            "See Section 3.2 for required documentation.",
            "guide.pdf",
            "standards",
            3,
            "3",
            "Section 4",
            "",
            [],
            "prose",
            "",
            "",
            "[guide.pdf p.3]",
            0,
            47,
        )
        overlapping_update = Chunk(
            "replace-reference-overlap",
            updated.text,
            updated.source,
            updated.domain,
            updated.pdf_page,
            updated.printed_page,
            updated.section,
            updated.subsection,
            updated.section_path,
            updated.chunk_type,
            updated.row_label,
            updated.caption,
            updated.citation,
            12,
            59,
        )
        with tempfile.TemporaryDirectory() as directory:
            index_dir = Path(directory)
            build_lexical_index([original], index_dir)

            _update_lexical_index(
                index_dir,
                {original.chunk_id},
                [updated, overlapping_update],
            )

            old_is_populated, old_matches, _ = query_cross_references(
                index_dir,
                target_kind="Section",
                target_id="2.1",
                source="guide.pdf",
            )
            new_is_populated, new_matches, _ = query_cross_references(
                index_dir,
                target_kind="Section",
                target_id="3.2",
                source="guide.pdf",
            )

        self.assertTrue(old_is_populated)
        self.assertEqual(old_matches, [])
        self.assertTrue(new_is_populated)
        self.assertEqual(len(new_matches), 1)

    def test_page_spans_are_loaded_from_markdown_without_sidecar(self) -> None:
        markdown = (
            "> **PDF page 1 (printed page iv)**\n\nFirst page text.\n\n"
            "> **PDF page 2**\n\nSecond page text."
        )
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "report.md"
            path.write_text(markdown, encoding="utf-8")

            pages = load_pages(path)

        self.assertEqual(
            [
                (page.pdf_page, page.printed_page, markdown[page.char_start:page.char_end])
                for page in pages
            ],
            [(1, "iv", "First page text."), (2, "", "Second page text.")],
        )

    def test_corpus_manifest_contains_domain_neutral_document_profile(self) -> None:
        chunks = [
            Chunk(
                chunk_id="report--123456789abc--p1--prose--0",
                text="Document body",
                source="report.pdf",
                domain="uncategorized",
                pdf_page=1,
                printed_page="1",
                section="1 Introduction",
                subsection="Background",
                section_path=["1 Introduction", "Background"],
                chunk_type="prose",
                row_label="",
                caption="",
                citation="[report.pdf p.1]",
                char_start=0,
                char_end=20,
                document_id="123456789abc",
                document_title="Project Atlas",
            ),
            Chunk(
                chunk_id="report--123456789abc--p2--table--0",
                text=(
                    "[report.pdf p.2]\nTable 1: Inputs\n"
                    "| Input | Value |\n|---|---|\n| A | 10 |"
                ),
                source="report.pdf",
                domain="uncategorized",
                pdf_page=2,
                printed_page="2",
                section="1 Introduction",
                subsection="Background",
                section_path=["1 Introduction", "Background"],
                chunk_type="table",
                row_label="",
                caption="Table 1: Inputs",
                citation="[report.pdf p.2]",
                char_start=21,
                char_end=80,
                parent_id="123456789abc--tableparent00000021",
                document_id="123456789abc",
                document_title="Project Atlas",
            ),
        ]
        with tempfile.TemporaryDirectory() as directory:
            manifest = _build_and_save_corpus_manifest(
                Path(directory), chunks=chunks
            )

        self.assertEqual(manifest["corpus_manifest_version"], 2)
        document = manifest["documents"][0]
        self.assertEqual(document["document_id"], "123456789abc")
        self.assertEqual(document["title"], "Project Atlas")
        self.assertEqual(
            document["section_paths"],
            [["1 Introduction", "Background"]],
        )
        self.assertEqual(document["tables"][0]["headers"], ["Input", "Value"])
        self.assertEqual(document["tables"][0]["pages"], [2])

    def test_source_inventory_extracts_product_aliases_from_label_header(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "markdown"
            output_dir.mkdir()
            markdown_path = output_dir / "s112.md"
            markdown_path.write_text(
                "## HIGHLIGHTS OF PRESCRIBING INFORMATION\n\n"
                "PROZAC (fluoxetine capsules) for oral use "
                "Initial U.S. Approval: 1987\n\n"
                "## CONTRAINDICATIONS\n\n"
                "Do not use with monoamine oxidase inhibitors.",
                encoding="utf-8",
            )
            aliases = _extract_document_aliases(markdown_path.read_text())
            chunks = build_chunks(output_dir, [markdown_path])
            inventory = _build_source_inventory(
                output_dir, [markdown_path], chunks
            )
            index_dir = Path(directory) / "index"
            index_dir.mkdir()
            manifest = _build_and_save_corpus_manifest(
                index_dir, source_inventory=inventory
            )

        document = manifest["documents"][0]
        self.assertEqual(aliases, ["PROZAC"])
        self.assertEqual(document["source"], "s112.pdf")
        self.assertEqual(document["title"], "PROZAC")
        self.assertEqual(document["aliases"], ["PROZAC"])

    def test_source_inventory_tracks_chunk_ids_and_sidecar_changes(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "markdown"
            source_dir = output_dir / "financial"
            source_dir.mkdir(parents=True)
            markdown_path = source_dir / "report.md"
            markdown_path.write_text(
                "# Revenue\n\nQuarterly revenue increased year over year.",
                encoding="utf-8",
            )
            chunks = build_chunks(output_dir, [markdown_path])
            inventory = _build_source_inventory(
                output_dir, [markdown_path], chunks
            )
            record = inventory["financial/report.md"]
            fingerprint = record["fingerprint"]

            markdown_path.with_suffix(".tables.json").write_text(
                '{"source_file":"report.pdf"}', encoding="utf-8"
            )

            self.assertTrue(record["chunk_ids"])
            self.assertEqual(record["title"], "Revenue")
            self.assertEqual(record["document_id"], chunks[0].document_id)
            self.assertNotEqual(fingerprint, _source_fingerprint(markdown_path))

    def test_incremental_lexical_update_replaces_old_document_text(self) -> None:
        original = Chunk(
            "replace-me", "obsolete terminology", "report.pdf", "financial",
            1, "1", "", "", [], "prose", "", "", "[report.pdf p.1]", 0, 20,
        )
        updated = Chunk(
            "replace-me", "current terminology", "report.pdf", "financial",
            1, "1", "", "", [], "prose", "", "", "[report.pdf p.1]", 0, 20,
        )
        with tempfile.TemporaryDirectory() as directory:
            index_dir = Path(directory)
            build_lexical_index([original], index_dir)

            _update_lexical_index(index_dir, {original.chunk_id}, [updated])

            old_results = query_lexical_index(
                index_dir, ["obsolete"], top_k=5
            )
            new_results = query_lexical_index(
                index_dir, ["current"], top_k=5
            )

        self.assertEqual(old_results, [])
        self.assertEqual([hit["id"] for hit in new_results], [updated.chunk_id])

    def test_add_reindexes_only_changed_sources_and_removes_deleted_ids(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            output_dir = root / "output"
            source_dir = output_dir / "finance"
            source_dir.mkdir(parents=True)
            changed_path = source_dir / "changed.md"
            stable_path = source_dir / "stable.md"
            changed_path.write_text("changed source", encoding="utf-8")
            stable_path.write_text("stable source", encoding="utf-8")
            index_dir = root / "index"
            index_dir.mkdir()
            stable_fingerprint = _source_fingerprint(stable_path)
            manifest = {
                "embedding_model": EMBED_MODEL,
                "embedding_dimension": 768,
                "index_version": INDEX_VERSION,
                "chunk_count": 3,
                "sources": {
                    "finance/changed.md": {
                        "title": None,
                        "chunk_count": 1,
                        "max_page": 1,
                        "table_count": 0,
                        "section_paths": [],
                        "tables": [],
                        "fingerprint": "old-fingerprint",
                        "chunk_ids": ["old-changed"],
                    },
                    "finance/stable.md": {
                        "title": None,
                        "chunk_count": 1,
                        "max_page": 1,
                        "table_count": 0,
                        "section_paths": [],
                        "tables": [],
                        "fingerprint": stable_fingerprint,
                        "chunk_ids": ["stable-id"],
                    },
                    "finance/deleted.md": {
                        "title": None,
                        "chunk_count": 1,
                        "max_page": 1,
                        "table_count": 0,
                        "section_paths": [],
                        "tables": [],
                        "fingerprint": "deleted-fingerprint",
                        "chunk_ids": ["old-deleted"],
                    },
                },
            }
            (index_dir / INDEX_MANIFEST).write_text(
                json.dumps(manifest), encoding="utf-8"
            )
            changed_fingerprint = _source_fingerprint(changed_path)
            replacement = Chunk(
                "new-changed",
                "changed body",
                "changed.pdf",
                "finance",
                1,
                "1",
                "",
                "",
                [],
                "prose",
                "",
                "",
                "[changed.pdf p.1]",
                0,
                20,
            )
            with (
                patch(
                    "src.rag._build_source_inventory",
                    return_value={
                        "finance/changed.md": {
                            "document_id": "123456789abc",
                            "fingerprint": changed_fingerprint,
                            "source": "changed.pdf",
                            "chunk_ids": [replacement.chunk_id],
                            "title": None,
                            "chunk_count": 1,
                            "max_page": 1,
                            "table_count": 0,
                            "section_paths": [],
                            "tables": [],
                        }
                    },
                ),
                patch("src.rag.build_chunks", return_value=[replacement]) as build,
                patch("src.rag._apply_index_delta") as apply_delta,
            ):
                cmd_add(output_dir, index_dir)

        build.assert_called_once_with(output_dir, [changed_path])
        self.assertEqual(
            apply_delta.call_args.args[3], {"old-changed", "old-deleted"}
        )
        self.assertEqual(apply_delta.call_args.args[4], [replacement])


    def test_ambiguous_conversion_variants_require_a_ledger_selection(self) -> None:
        markdown = (
            "# Dosage\n\n"
            "| Dose | Frequency |\n"
            "|---|---|\n"
            "| 5 mg | Daily |\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            medical_dir = output_dir / "medical"
            medical_dir.mkdir()
            (medical_dir / "d4--variant-a-v34.md").write_text(
                markdown, encoding="utf-8"
            )
            (medical_dir / "d4--variant-b-v34.md").write_text(
                markdown, encoding="utf-8"
            )

            with self.assertRaisesRegex(
                ValueError, "does not identify one active output"
            ):
                build_chunks(output_dir)

    def test_ledger_selects_active_conversion_and_skips_stale_variant(self) -> None:
        markdown = (
            "# Dosage\n\n"
            "| Dose | Frequency |\n"
            "|---|---|\n"
            "| 5 mg | Daily |\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            workspace = Path(directory)
            output_dir = workspace / "output" / "markdown"
            medical_dir = output_dir / "medical"
            medical_dir.mkdir(parents=True)
            stale = medical_dir / "d4--variant-a-v34.md"
            active = medical_dir / "d4--variant-b-v34.md"
            stale.write_text(markdown, encoding="utf-8")
            active.write_text(markdown, encoding="utf-8")
            ledger_record = {
                "source": "medical/d4.pdf",
                "status": "converted",
                "markdown": {
                    "status": "converted",
                    "output": "output/markdown/medical/d4--variant-b-v34.md",
                },
            }
            (workspace / "output" / "converted.jsonl").write_text(
                json.dumps(ledger_record) + "\n", encoding="utf-8"
            )

            selected = select_markdown_files(output_dir)
            chunks = build_chunks(output_dir, selected)

        self.assertEqual(selected, [active])
        self.assertEqual({chunk.domain for chunk in chunks}, {"medical"})
        expected_document_id = hashlib.sha256(
            b"medical/d4--variant-b-v34.md"
        ).hexdigest()[:12]
        self.assertTrue(
            all(expected_document_id in chunk.chunk_id for chunk in chunks)
        )

    def test_table_row_chunks_include_headers_full_heading_path_and_domain(self) -> None:
        markdown = (
            "# Finance\n"
            "## Results\n"
            "### Revenue\n"
            "Table 2. Quarterly results\n"
            "| Metric | Q4 |\n"
            "|---|---|\n"
            "| Revenue | 47,310 |\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            medical_dir = output_dir / "finance"
            medical_dir.mkdir()
            path = medical_dir / "report.md"
            path.write_text(markdown, encoding="utf-8")

            chunks = build_chunks(output_dir)

        row_chunk = next(c for c in chunks if c.chunk_type == "table_row")
        self.assertIn("Table 2. Quarterly results", row_chunk.text)
        self.assertIn("Section: Finance > Results > Revenue", row_chunk.text)
        self.assertIn("Columns: Metric | Q4", row_chunk.text)
        self.assertIn("Row: Metric: Revenue | Q4: 47,310", row_chunk.text)
        self.assertEqual(
            row_chunk.metadata()["section_path"],
            ["Finance", "Results", "Revenue"],
        )
        self.assertEqual(row_chunk.metadata()["domain"], "finance")

    def test_heading_path_carries_across_page_boundaries(self) -> None:
        first_page = "# Operations\n## Risk Factors\n### Supply Chain\n\n"
        second_page = (
            "| Risk | Impact |\n"
            "|---|---|\n"
            "| Delay | High |\n"
        )
        markdown = first_page + second_page
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            domain_dir = output_dir / "engineering"
            domain_dir.mkdir()
            path = domain_dir / "report.md"
            path.write_text(markdown, encoding="utf-8")
            path.with_suffix(".pages.json").write_text(
                json.dumps(
                    [
                        {
                            "pdf_page": 1,
                            "char_start": 0,
                            "char_end": len(first_page),
                            "printed_page": "1",
                        },
                        {
                            "pdf_page": 2,
                            "char_start": len(first_page),
                            "char_end": len(markdown),
                            "printed_page": "2",
                        },
                    ]
                ),
                encoding="utf-8",
            )

            chunks = build_chunks(output_dir)

        row_chunk = next(c for c in chunks if c.chunk_type == "table_row")
        self.assertEqual(
            row_chunk.section_path,
            ["Operations", "Risk Factors", "Supply Chain"],
        )

    def test_cfr_running_header_does_not_replace_continued_section(self) -> None:
        first_page = "## § 73.30 Annatto extract\n\n(a) Annatto identity.\n"
        second_page = (
            "§ 73.32 21 CFR Ch. I (4-1-23 Edition)\n"
            "(c) Uses and restrictions continue here.\n\n"
            "## § 73.32 Antarctic krill meal\n\n"
            "(a) Krill identity.\n"
        )
        markdown = first_page + second_page
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            domain_dir = output_dir / "regulations"
            domain_dir.mkdir()
            path = domain_dir / "part73.md"
            path.write_text(markdown, encoding="utf-8")
            path.with_suffix(".pages.json").write_text(
                json.dumps(
                    [
                        {
                            "pdf_page": 4,
                            "char_start": 0,
                            "char_end": len(first_page),
                            "printed_page": "4",
                        },
                        {
                            "pdf_page": 5,
                            "char_start": len(first_page),
                            "char_end": len(markdown),
                            "printed_page": "5",
                        },
                    ]
                ),
                encoding="utf-8",
            )

            chunks = build_chunks(output_dir)

        continuation = next(
            chunk for chunk in chunks if "Uses and restrictions continue" in chunk.text
        )
        next_section = next(
            chunk for chunk in chunks if "(a) Krill identity." in chunk.text
        )
        self.assertEqual(continuation.section_path, ["§ 73.30 Annatto extract"])
        self.assertEqual(
            next_section.section_path,
            ["§ 73.32 Antarctic krill meal"],
        )

    def test_exact_duplicate_table_chunks_are_emitted_once(self) -> None:
        table = (
            "| Metric | Value |\n"
            "|---|---|\n"
            "| Revenue | 12 |\n"
        )
        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory)
            output_dir.mkdir(exist_ok=True)
            (output_dir / "report.md").write_text(
                f"# Results\n{table}\n{table}", encoding="utf-8"
            )

            chunks = build_chunks(output_dir)

        self.assertEqual(
            [chunk.chunk_type for chunk in chunks], ["prose", "table", "table_row"]
        )

    def test_query_combines_domain_page_and_table_filters(self) -> None:
        collection = MagicMock()
        collection.query.return_value = {
            "ids": [[]],
            "distances": [[]],
            "documents": [[]],
            "metadatas": [[]],
        }
        client = MagicMock()
        client.get_collection.return_value = collection
        chromadb = SimpleNamespace(
            PersistentClient=MagicMock(return_value=client)
        )

        with tempfile.TemporaryDirectory() as directory:
            index_dir = Path(directory)
            (index_dir / INDEX_MANIFEST).write_text(
                json.dumps(
                    {
                        "embedding_model": EMBED_MODEL,
                        "embedding_dimension": 2,
                        "index_version": INDEX_VERSION,
                    }
                ),
                encoding="utf-8",
            )
            with (
                patch.dict(sys.modules, {"chromadb": chromadb}),
                patch("src.rag.embed_texts", return_value=[[0.1, 0.2]]),
            ):
                query_index(
                    "revenue",
                    index_dir,
                    page=3,
                    table_only=True,
                    domain="financial",
                    sources=["guide.pdf"],
                )

        collection.query.assert_called_once_with(
            query_embeddings=[[0.1, 0.2]],
            n_results=5,
            where={
                "$and": [
                    {"pdf_page": 3},
                    {"chunk_type": {"$in": ["table", "table_row"]}},
                    {"domain": "financial"},
                    {"source": {"$in": ["guide.pdf"]}},
                ]
            },
        )

    def test_index_manifest_rejects_an_embedding_model_mismatch(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            index_dir = Path(directory)
            (index_dir / INDEX_MANIFEST).write_text(
                json.dumps(
                    {
                        "embedding_model": "BAAI/bge-small-en-v1.5",
                        "embedding_dimension": 384,
                        "index_version": INDEX_VERSION,
                    }
                ),
                encoding="utf-8",
            )

            with self.assertRaisesRegex(RuntimeError, "embedding_model"):
                _validate_index_manifest(index_dir, 768)

    def test_index_manifest_rejects_a_missing_manifest(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaisesRegex(RuntimeError, "manifest is missing"):
                _validate_index_manifest(Path(directory), 768)

    def test_chroma_accepts_chunks_without_heading_paths(self) -> None:
        import chromadb

        with tempfile.TemporaryDirectory() as directory:
            output_dir = Path(directory) / "markdown"
            output_dir.mkdir()
            (output_dir / "report.md").write_text(
                "Introductory content without a heading.",
                encoding="utf-8",
            )
            chunks = build_chunks(output_dir)
            self.assertTrue(chunks)
            self.assertTrue(
                all("section_path" not in chunk.metadata() for chunk in chunks)
            )

            client = chromadb.PersistentClient(path=str(Path(directory) / "index"))
            collection = client.create_collection("metadata_regression")
            collection.add(
                ids=[chunk.chunk_id for chunk in chunks],
                embeddings=[[0.0, 1.0] for _ in chunks],
                documents=[chunk.text for chunk in chunks],
                metadatas=[chunk.metadata() for chunk in chunks],
            )

            self.assertEqual(collection.count(), len(chunks))

    def test_persistent_bm25_index_returns_ranked_filtered_hits(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            index_dir = Path(directory)
            chunks = [
                Chunk(
                    "financial",
                    "quarterly revenue growth",
                    "amzn.pdf",
                    "financial",
                    2,
                    "2",
                    "Results",
                    "",
                    ["Results"],
                    "prose",
                    "",
                    "",
                    "[amzn.pdf p.2]",
                    0,
                    10,
                ),
                Chunk(
                    "medical",
                    "recommended dosage once per day",
                    "d2.pdf",
                    "medical",
                    3,
                    "3",
                    "Dosage",
                    "",
                    ["Dosage"],
                    "table_row",
                    "Dose",
                    "Table 1",
                    "[d2.pdf p.3]",
                    0,
                    10,
                ),
            ]
            build_lexical_index(chunks, index_dir)

            results = query_lexical_index(
                index_dir,
                ["recommended", "dosage"],
                top_k=5,
                page=3,
                table_only=True,
                domain="medical",
            )

        self.assertTrue(results)
        self.assertIn("recommended dosage", results[0]["text"])
        self.assertEqual(results[0]["metadata"]["source"], "d2.pdf")
        self.assertLessEqual(len(results), 5)

    def test_build_index_also_creates_the_lexical_index(self) -> None:
        chunk = Chunk(
            "chunk-1",
            "cash flow statement",
            "report.pdf",
            "financial",
            1,
            "1",
            "Cash Flows",
            "",
            ["Cash Flows"],
            "prose",
            "",
            "",
            "[report.pdf p.1]",
            0,
            20,
        )
        client = MagicMock()
        collection = MagicMock()
        client.create_collection.return_value = collection
        chromadb = SimpleNamespace(
            PersistentClient=MagicMock(return_value=client)
        )
        with tempfile.TemporaryDirectory() as directory:
            index_dir = Path(directory)
            with (
                patch.dict(sys.modules, {"chromadb": chromadb}),
                patch.dict(
                    "os.environ",
                    {
                        "CHROMA_HNSW_SPACE": "cosine",
                        "CHROMA_HNSW_M": "24",
                        "CHROMA_HNSW_CONSTRUCTION_EF": "300",
                        "CHROMA_HNSW_SEARCH_EF": "150",
                    },
                ),
                patch("src.rag._embed_documents", return_value=[[1.0, 0.0]]),
            ):
                build_index([chunk], index_dir, vector_index="hnsw")

            lexical = query_lexical_index(
                index_dir, ["cash", "flow"], top_k=5
            )
            self.assertTrue((index_dir / "spectrag_graph.npz").is_file())
            manifest = json.loads(
                (index_dir / INDEX_MANIFEST).read_text(encoding="utf-8")
            )

        client.create_collection.assert_called_once()
        self.assertEqual(
            client.create_collection.call_args.kwargs["metadata"],
            {
                "hnsw:space": "cosine",
                "hnsw:M": 24,
                "hnsw:construction_ef": 300,
                "hnsw:search_ef": 150,
            },
        )
        collection.add.assert_called_once()
        self.assertEqual([hit["id"] for hit in lexical], ["chunk-1"])
        self.assertEqual(manifest["embedding_model"], EMBED_MODEL)
        self.assertEqual(manifest["embedding_dimension"], 2)
        self.assertEqual(manifest["index_version"], INDEX_VERSION)
        self.assertEqual(manifest["chunk_count"], 1)

    def test_ivf_index_persists_and_respects_metadata_filters(self) -> None:
        import faiss

        chunks = [
            Chunk(
                f"chunk-{index}",
                f"document text {index}",
                f"source-{index}.pdf",
                "medical" if index == 39 else "financial",
                2 if index == 39 else 1,
                str(2 if index == 39 else 1),
                "Results",
                "",
                ["Results"],
                "table_row" if index == 39 else "prose",
                "Dose" if index == 39 else "",
                "Table 1" if index == 39 else "",
                f"[source-{index}.pdf p.{2 if index == 39 else 1}]",
                0,
                20,
            )
            for index in range(40)
        ]
        vectors = {
            chunk.text: ([0.0, 1.0] if chunk.chunk_id == "chunk-39" else [1.0, 0.0])
            for chunk in chunks
        }

        with tempfile.TemporaryDirectory() as directory:
            index_dir = Path(directory) / "ivf"
            with (
                patch(
                    "src.rag._embed_documents",
                    side_effect=lambda texts: [vectors[text] for text in texts],
                ),
                patch("src.rag.embed_texts", return_value=[[1.0, 0.0]]),
            ):
                build_index(chunks, index_dir, vector_index="ivf")
                hits = query_index(
                    "dose",
                    index_dir,
                    top_k=1,
                    page=2,
                    table_only=True,
                    domain="medical",
                )

            manifest = json.loads(
                (index_dir / INDEX_MANIFEST).read_text(encoding="utf-8")
            )
            persisted_index = faiss.read_index(str(index_dir / "faiss_ivf.index"))

        self.assertEqual(manifest["vector_index"], "faiss_ivf_flat")
        self.assertEqual(manifest["chunk_count"], 40)
        self.assertEqual(persisted_index.ntotal, 40)
        self.assertEqual([hit["id"] for hit in hits], ["chunk-39"])
        self.assertEqual(hits[0]["metadata"]["domain"], "medical")

    def test_chroma_hnsw_settings_reject_invalid_values(self) -> None:
        with patch.dict(
            "os.environ",
            {"CHROMA_HNSW_CONSTRUCTION_EF": "8", "CHROMA_HNSW_M": "16"},
        ):
            with self.assertRaisesRegex(
                ValueError, "must be at least CHROMA_HNSW_M"
            ):
                _chroma_hnsw_metadata()


if __name__ == "__main__":
    unittest.main()
