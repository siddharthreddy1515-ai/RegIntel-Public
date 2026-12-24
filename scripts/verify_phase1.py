"""Reproducible real-source acceptance smoke check; not a retrieval quality benchmark."""

import argparse
import hashlib
import json
import platform
import sys
from datetime import UTC, datetime
from pathlib import Path
from tempfile import TemporaryDirectory

from regintel.ingestion.models import ProcessingConfig, SourceMetadata
from regintel.ingestion.pipeline import ingest
from regintel.storage import IngestionStore


def verify(collection_path: Path) -> dict:
    entries = json.loads(collection_path.read_text(encoding="utf-8"))
    if len(entries) != 2 or any(e["status"] != "downloaded" for e in entries):
        raise RuntimeError(
            "Both real sources are required; inspect collection.json for exact blockers"
        )
    report = {
        "checked_at": datetime.now(UTC).isoformat(),
        "python": sys.version.split()[0],
        "platform": platform.system(),
        "purpose": "Phase 1 acceptance smoke checks",
        "sources": [],
    }
    with TemporaryDirectory(prefix="regintel-verify-") as folder:
        with IngestionStore(Path(folder) / "verification.db") as store:
            for entry in entries:
                path = Path(entry["path"])
                metadata = SourceMetadata.model_validate_json(
                    Path(entry["metadata_path"]).read_text(encoding="utf-8")
                )
                raw = path.read_bytes()
                assert hashlib.sha256(raw).hexdigest() == entry["sha256"]
                source_report = {
                    "key": entry["key"],
                    "sha256": entry["sha256"],
                    "bytes": len(raw),
                    "provenance": metadata.model_dump(mode="json"),
                    "strategies": [],
                }
                for strategy in ("fixed", "structure"):
                    config = ProcessingConfig(strategy=strategy)
                    first = ingest(path, metadata, store, config)
                    doc = store.get_document(first.version_id, first.processing_id)
                    chunks = store.get_chunks(first.version_id, first.processing_id)
                    assert chunks and not first.duplicate
                    assert store.get_raw(first.version_id) == raw
                    if entry["key"] == "nist-csf-2.0":
                        assert "PR.AA" in doc.original_text
                        assert len(doc.segments) == 32
                    else:
                        assert "Institutional Data" in doc.original_text
                        assert metadata.publication_version == "unknown"
                    for chunk in chunks:
                        assert chunk.document_id == doc.document_id
                        assert chunk.version_id == doc.version_id
                        assert chunk.source == metadata
                        assert all(span.page or span.section for span in chunk.spans)
                        assert chunk.text == "\n\n".join(
                            doc.segments[s.segment_index].normalized_text[s.start : s.end]
                            for s in chunk.spans
                        )
                        assert chunk.token_count <= config.chunk_size
                    before = store.counts()
                    duplicate = ingest(path, metadata, store, config)
                    assert duplicate.duplicate and first.chunk_ids == duplicate.chunk_ids
                    assert store.counts() == before
                    assert store.get_chunks(first.version_id, first.processing_id) == chunks
                    source_report["strategies"].append(
                        {
                            "configuration": config.model_dump(),
                            "chunks": len(chunks),
                            "segments": len(doc.segments),
                            "document_id": doc.document_id,
                            "version_id": doc.version_id,
                            "processing_id": first.processing_id,
                            "parser_signature": doc.parser_signature,
                            "duplicate_stable": True,
                            "spans_reconstruct_exactly": True,
                            "raw_bytes_preserved": True,
                            "provenance_complete": True,
                        }
                    )
                report["sources"].append(source_report)
            report["store_counts"] = store.counts()
    report["status"] = "passed"
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--collection", type=Path, default=Path("data/raw/collection.json"))
    parser.add_argument("--output", type=Path, default=Path("evaluation/phase1_results.json"))
    args = parser.parse_args()
    if not __debug__:
        raise RuntimeError("Run verification without Python -O; assertions must be enabled")
    report = verify(args.collection)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
