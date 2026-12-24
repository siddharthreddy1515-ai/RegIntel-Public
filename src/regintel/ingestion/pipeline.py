"""Read bounded input, isolate parsing, chunk deterministically, then commit atomically."""

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

from regintel.ingestion.chunking import chunk_document, stable_id
from regintel.ingestion.errors import (
    IngestionError,
    MalformedDocumentError,
    ProcessingLimitError,
    UnsupportedFormatError,
)
from regintel.ingestion.models import (
    DocumentVersion,
    IngestionResult,
    MediaType,
    ProcessingConfig,
    ProcessingLimits,
    Segment,
    SourceMetadata,
)
from regintel.ingestion.parsers import PARSER_SIGNATURE
from regintel.storage import IngestionStore

FORMATS: dict[str, MediaType] = {
    ".pdf": "application/pdf",
    ".html": "text/html",
    ".htm": "text/html",
    ".txt": "text/plain",
}


def parse_isolated(
    raw: bytes,
    media_type: MediaType,
    limits: ProcessingLimits,
) -> tuple[Segment, ...]:
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-m",
                "regintel.ingestion.worker",
                media_type,
                limits.model_dump_json(),
            ],
            input=raw,
            capture_output=True,
            timeout=limits.timeout_seconds,
            creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise ProcessingLimitError("Parser time limit exceeded") from exc
    if result.returncode not in (0, 2):
        raise MalformedDocumentError(f"Parser process failed with exit code {result.returncode}")
    try:
        response = json.loads(result.stdout)
    except (ValueError, UnicodeError) as exc:
        raise IngestionError("Parser returned an invalid response") from exc
    if "error" in response:
        error_type = {
            "ProcessingLimitError": ProcessingLimitError,
            "MalformedDocumentError": MalformedDocumentError,
        }.get(response["error"], IngestionError)
        raise error_type(response["message"])
    return tuple(Segment.model_validate(item) for item in response["segments"])


def ingest(
    path: str | Path,
    source: SourceMetadata,
    store: IngestionStore,
    config: ProcessingConfig | None = None,
    limits: ProcessingLimits | None = None,
) -> IngestionResult:
    path = Path(path)
    config = config or ProcessingConfig()
    limits = limits or ProcessingLimits()
    media_type = FORMATS.get(path.suffix.lower())
    if media_type is None:
        raise UnsupportedFormatError(f"Unsupported extension: {path.suffix or '(none)'}")
    if not path.is_file():
        raise IngestionError(f"Input is not a regular file: {path}")
    with path.open("rb") as handle:
        raw = handle.read(limits.max_file_bytes + 1)
    return ingest_bytes(raw, path.suffix, source, store, config, limits)


def ingest_bytes(
    raw: bytes,
    suffix: str,
    source: SourceMetadata,
    store: IngestionStore,
    config: ProcessingConfig | None = None,
    limits: ProcessingLimits | None = None,
) -> IngestionResult:
    """Validate and ingest a file already held in memory by a local caller."""
    config = config or ProcessingConfig()
    limits = limits or ProcessingLimits()
    media_type = FORMATS.get(suffix.lower())
    if media_type is None:
        raise UnsupportedFormatError(f"Unsupported extension: {suffix or '(none)'}")
    if len(raw) > limits.max_file_bytes:
        raise ProcessingLimitError("File byte limit exceeded")
    if not raw:
        raise MalformedDocumentError("Input is empty")
    segments = parse_isolated(raw, media_type, limits)
    content_hash = hashlib.sha256(raw).hexdigest()
    document_id = stable_id("doc", str(source.source_url))
    version_id = stable_id("ver", document_id, content_hash)
    document = DocumentVersion(
        document_id=document_id,
        version_id=version_id,
        content_sha256=content_hash,
        media_type=media_type,
        source=source,
        original_text="\n\n".join(s.original_text for s in segments),
        segments=segments,
        parser_signature=PARSER_SIGNATURE,
    )
    identifier, chunks = chunk_document(document, config, limits)
    return store.save(raw, document, identifier, chunks)
