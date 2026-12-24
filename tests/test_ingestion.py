import sqlite3
import subprocess
from datetime import timedelta

import pytest
from pydantic import ValidationError

from regintel.ingestion.chunking import chunk_document
from regintel.ingestion.errors import (
    IngestionError,
    MalformedDocumentError,
    MetadataConflictError,
    ProcessingLimitError,
    UnsupportedFormatError,
)
from regintel.ingestion.models import ProcessingConfig, ProcessingLimits, SourceMetadata
from regintel.ingestion.pipeline import ingest, parse_isolated
from regintel.ingestion.text import tokenize
from regintel.storage import IngestionStore


@pytest.mark.parametrize("strategy", ["fixed", "structure"])
@pytest.mark.parametrize("extension", [".txt", ".html", ".pdf"])
def test_ingestion_roundtrip_provenance_offsets_and_duplicate(
    tmp_path,
    source,
    pdf_bytes,
    strategy,
    extension,
):
    raw = {
        ".txt": b"SYNTHETIC alpha beta.\n\nSecond synthetic paragraph.",
        ".html": b"<h1>Alpha</h1><p>SYNTHETIC evidence.</p><h2>Beta</h2><p>More text.</p>",
        ".pdf": pdf_bytes,
    }[extension]
    path = tmp_path / ("fixture" + extension)
    path.write_bytes(raw)
    config = ProcessingConfig(strategy=strategy, chunk_size=5, overlap=1)
    database = tmp_path / "ingestion.db"
    with IngestionStore(database) as store:
        first = ingest(path, source, store, config)
        doc = store.get_document(first.version_id, first.processing_id)
        chunks = store.get_chunks(first.version_id, first.processing_id)
        assert chunks
        assert store.get_raw(first.version_id) == raw
        assert doc.source.publication_version == "unknown"
        assert doc.source.publication_date is None
        counts = store.counts()
        for chunk in chunks:
            assert chunk.document_id == doc.document_id
            assert chunk.version_id == doc.version_id
            assert chunk.source == source
            assert 0 < chunk.token_count <= config.chunk_size
            assert chunk.text == "\n\n".join(
                doc.segments[s.segment_index].normalized_text[s.start : s.end] for s in chunk.spans
            )
            assert all(s.page or s.section for s in chunk.spans)
            if strategy == "structure":
                assert len(chunk.spans) == 1
        # Every source token must be represented by at least one span.
        for segment in doc.segments:
            for token in tokenize(segment.normalized_text):
                assert any(
                    s.segment_index == segment.index
                    and s.start <= token.start
                    and s.end >= token.end
                    for c in chunks
                    for s in c.spans
                )
    # Persistence and duplicates must work after reopening, not only in memory.
    with IngestionStore(database) as store:
        second = ingest(path, source, store, config)
        assert second.duplicate
        assert second.chunk_ids == first.chunk_ids
        assert store.get_chunks(first.version_id, first.processing_id) == chunks
        assert store.counts() == counts


def test_content_changes_and_configuration_changes(tmp_path, source):
    path = tmp_path / "fixture.txt"
    path.write_text("SYNTHETIC one two three four five six", encoding="utf-8")
    with IngestionStore(tmp_path / "store.db") as store:
        first = ingest(path, source, store)
        changed_config = ingest(path, source, store, ProcessingConfig(chunk_size=3, overlap=0))
        assert changed_config.version_id == first.version_id
        assert changed_config.processing_id != first.processing_id
        assert set(first.chunk_ids).isdisjoint(changed_config.chunk_ids)
        path.write_text("SYNTHETIC changed text", encoding="utf-8")
        changed_content = ingest(path, source, store)
        assert changed_content.document_id == first.document_id
        assert changed_content.version_id != first.version_id
        assert store.counts()["documents"] == 1
        assert store.counts()["versions"] == 2
        assert store.counts()["ingestions"] == 3


def test_distinct_sources_keep_distinct_provenance(tmp_path, source):
    path = tmp_path / "fixture.txt"
    path.write_text("SYNTHETIC shared content", encoding="utf-8")
    other = SourceMetadata.model_validate(
        source.model_dump()
        | {
            "source_url": "https://example.invalid/another-source",
        }
    )
    with IngestionStore(tmp_path / "store.db") as store:
        first, second = ingest(path, source, store), ingest(path, other, store)
        assert first.document_id != second.document_id
        assert first.version_id != second.version_id


def test_duplicate_retrieval_time_and_metadata_conflict(tmp_path, source):
    path = tmp_path / "fixture.txt"
    path.write_text("SYNTHETIC content", encoding="utf-8")
    with IngestionStore(tmp_path / "store.db") as store:
        first = ingest(path, source, store)
        later = source.model_copy(update={"retrieved_at": source.retrieved_at + timedelta(days=1)})
        assert ingest(path, later, store).duplicate
        assert store.get_document(first.version_id, first.processing_id).source == source
        with pytest.raises(MetadataConflictError):
            ingest(path, source.model_copy(update={"publication_version": "claimed-v2"}), store)
        assert store.counts()["versions"] == 1


@pytest.mark.parametrize(
    ("filename", "raw", "error"),
    [
        ("fixture.docx", b"unsupported", UnsupportedFormatError),
        ("fixture.txt", b"", MalformedDocumentError),
        ("fixture.pdf", b"not a pdf", MalformedDocumentError),
        ("fixture.html", b"<h1>never closed", MalformedDocumentError),
        ("fixture.txt", b"\x00bad", MalformedDocumentError),
    ],
)
def test_failures_leave_no_records(tmp_path, source, filename, raw, error):
    path = tmp_path / filename
    path.write_bytes(raw)
    with IngestionStore(tmp_path / "store.db") as store:
        with pytest.raises(error):
            ingest(path, source, store)
        assert all(count == 0 for count in store.counts().values())


@pytest.mark.parametrize(
    "limits",
    [
        ProcessingLimits(max_file_bytes=3),
        ProcessingLimits(max_characters=3),
        ProcessingLimits(max_chunks=1),
        ProcessingLimits(timeout_seconds=0.000001),
    ],
)
def test_pipeline_limits_are_atomic(tmp_path, source, limits):
    path = tmp_path / "fixture.txt"
    path.write_text("SYNTHETIC many words for chunk testing", encoding="utf-8")
    with IngestionStore(tmp_path / "store.db") as store:
        with pytest.raises(ProcessingLimitError):
            ingest(path, source, store, ProcessingConfig(chunk_size=2, overlap=0), limits)
        assert all(count == 0 for count in store.counts().values())


def test_missing_files_and_unknown_records(tmp_path, source):
    with IngestionStore(tmp_path / "store.db") as store:
        with pytest.raises(IngestionError, match="regular file"):
            ingest(tmp_path / "missing.txt", source, store)
        with pytest.raises(KeyError):
            store.get_raw("missing")
        with pytest.raises(KeyError):
            store.get_chunks("missing", "missing")


def test_store_transaction_rolls_back_all_rows(tmp_path, source):
    path = tmp_path / "fixture.txt"
    path.write_text("SYNTHETIC text", encoding="utf-8")
    with IngestionStore(tmp_path / "first.db") as first:
        result = ingest(path, source, first)
        document = first.get_document(result.version_id, result.processing_id)
        identifier, chunks = chunk_document(document, ProcessingConfig(), ProcessingLimits())
    with IngestionStore(tmp_path / "second.db") as second:
        with pytest.raises(sqlite3.IntegrityError):
            second.save(path.read_bytes(), document, identifier, chunks + chunks)
        assert all(count == 0 for count in second.counts().values())


def test_parser_crash_is_explicit(monkeypatch):
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: subprocess.CompletedProcess([], 99))
    with pytest.raises(MalformedDocumentError, match="exit code 99"):
        parse_isolated(b"text", "text/plain", ProcessingLimits())


@pytest.mark.parametrize("payload", [b"unexpected output", b"\xff"])
def test_invalid_worker_response_is_explicit(monkeypatch, payload):
    monkeypatch.setattr(
        subprocess, "run", lambda *a, **k: subprocess.CompletedProcess([], 0, stdout=payload)
    )
    with pytest.raises(IngestionError, match="invalid response"):
        parse_isolated(b"text", "text/plain", ProcessingLimits())


@pytest.mark.parametrize(
    "kwargs",
    [
        {"chunk_size": 0},
        {"overlap": -1},
        {"chunk_size": 10, "overlap": 10},
        {"strategy": "unknown"},
    ],
)
def test_invalid_chunk_configuration(kwargs):
    with pytest.raises(ValidationError):
        ProcessingConfig(**kwargs)


def test_unverified_metadata_is_not_invented(source):
    with pytest.raises(ValidationError):
        SourceMetadata.model_validate(
            source.model_dump() | {"verified_fields": ["publication_date"]}
        )
    with pytest.raises(ValidationError):
        SourceMetadata.model_validate(source.model_dump() | {"retrieved_at": "2026-12-09T12:00:00"})
