"""Opt-in integration tests using genuine, locally downloaded documents only."""

import os
from pathlib import Path

import pytest

from regintel.ingestion.models import ProcessingConfig, SourceMetadata
from regintel.ingestion.pipeline import ingest
from regintel.storage import IngestionStore

pytestmark = [
    pytest.mark.real_sources,
    pytest.mark.skipif(
        os.environ.get("REGINTEL_REAL_SOURCES") != "1",
        reason="Set REGINTEL_REAL_SOURCES=1 after regintel collect; no network in pytest",
    ),
]


@pytest.mark.parametrize("strategy", ["fixed", "structure"])
@pytest.mark.parametrize("key", ["nist-csf-2.0", "cmu-information-security"])
def test_genuine_source_ingestion(tmp_path, strategy, key):
    import json

    entries = json.loads(Path("data/raw/collection.json").read_text(encoding="utf-8"))
    entry = next(item for item in entries if item["key"] == key)
    assert entry["status"] == "downloaded", entry
    source = SourceMetadata.model_validate_json(
        Path(entry["metadata_path"]).read_text(encoding="utf-8")
    )
    with IngestionStore(tmp_path / "real.db") as store:
        first = ingest(entry["path"], source, store, ProcessingConfig(strategy=strategy))
        doc = store.get_document(first.version_id, first.processing_id)
        chunks = store.get_chunks(first.version_id, first.processing_id)
        assert doc.content_sha256 == entry["sha256"]
        assert chunks and all(c.source.source_url == source.source_url for c in chunks)
        assert all(span.page or span.section for c in chunks for span in c.spans)
        assert ("PR.AA" if key == "nist-csf-2.0" else "Institutional Data") in doc.original_text
        if key == "nist-csf-2.0":
            assert {span.page for c in chunks for span in c.spans} == set(range(1, 33))
        repeated = ingest(entry["path"], source, store, ProcessingConfig(strategy=strategy))
        assert repeated.duplicate and repeated.chunk_ids == first.chunk_ids
