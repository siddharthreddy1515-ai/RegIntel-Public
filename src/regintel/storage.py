"""Small transactional ingestion store; no assessment or application persistence yet."""

import sqlite3
from collections.abc import Iterable
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path

from regintel.ingestion.errors import MetadataConflictError
from regintel.ingestion.models import Chunk, DocumentVersion, IngestionResult, SourceMetadata

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    source_url TEXT NOT NULL UNIQUE
);
CREATE TABLE IF NOT EXISTS versions (
    version_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(document_id),
    content_sha256 TEXT NOT NULL,
    source_json TEXT NOT NULL,
    raw_bytes BLOB NOT NULL,
    UNIQUE(document_id, content_sha256)
);
CREATE TABLE IF NOT EXISTS ingestions (
    version_id TEXT NOT NULL REFERENCES versions(version_id),
    processing_id TEXT NOT NULL,
    document_json TEXT NOT NULL,
    PRIMARY KEY(version_id, processing_id)
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    version_id TEXT NOT NULL,
    processing_id TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    chunk_json TEXT NOT NULL,
    FOREIGN KEY(version_id, processing_id) REFERENCES ingestions(version_id, processing_id),
    UNIQUE(version_id, processing_id, ordinal)
);
"""


@dataclass(frozen=True)
class StoredRun:
    document_id: str
    version_id: str
    processing_id: str
    source: SourceMetadata
    chunk_count: int

    @property
    def ids(self) -> tuple[str, str]:
        return self.version_id, self.processing_id


def list_document_runs(path: Path) -> tuple[StoredRun, ...]:
    """Read the most recently added ingestion run for each stored version."""
    if not path.exists():
        return ()
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as db:
        rows = db.execute(
            """
            SELECT v.document_id, v.version_id, i.processing_id, v.source_json,
                   (SELECT COUNT(*) FROM chunks c WHERE c.version_id = i.version_id
                    AND c.processing_id = i.processing_id)
            FROM versions v JOIN ingestions i ON i.rowid = (
                SELECT MAX(rowid) FROM ingestions WHERE version_id = v.version_id
            )
            ORDER BY v.rowid DESC
            """
        ).fetchall()
    return tuple(
        StoredRun(
            document_id,
            version_id,
            processing_id,
            SourceMetadata.model_validate_json(source),
            count,
        )
        for document_id, version_id, processing_id, source, count in rows
    )


def _load_retrieval_runs(
    path: Path,
    runs: Iterable[tuple[str, str]],
    *,
    load_documents: bool = False,
) -> tuple[list[DocumentVersion], list[Chunk]]:
    """Read explicitly selected ingestion runs from one consistent database snapshot."""
    chunks = []
    documents = []
    seen_documents = set()
    columns = "v.document_id, i.document_json" if load_documents else "v.document_id"
    with closing(sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)) as connection:
        connection.execute("BEGIN")
        for version_id, processing_id in runs:
            row = connection.execute(
                f"SELECT {columns} FROM ingestions i "
                "JOIN versions v USING (version_id) "
                "WHERE i.version_id = ? AND i.processing_id = ?",
                (version_id, processing_id),
            ).fetchone()
            if row is None:
                raise ValueError(f"Unknown ingestion run: {version_id} / {processing_id}")
            if row[0] in seen_documents:
                raise ValueError(f"Select one ingestion run per document: {row[0]}")
            seen_documents.add(row[0])
            if load_documents:
                documents.append(DocumentVersion.model_validate_json(row[1]))
                continue
            rows = connection.execute(
                "SELECT chunk_json FROM chunks WHERE version_id = ? AND processing_id = ? "
                "ORDER BY ordinal",
                (version_id, processing_id),
            )
            chunks.extend(Chunk.model_validate_json(value) for (value,) in rows)
    return documents, chunks


def load_retrieval_chunks(path: Path, runs: Iterable[tuple[str, str]]) -> tuple[Chunk, ...]:
    return tuple(_load_retrieval_runs(path, runs)[1])


def load_retrieval_documents(
    path: Path,
    runs: Iterable[tuple[str, str]],
) -> tuple[DocumentVersion, ...]:
    return tuple(_load_retrieval_runs(path, runs, load_documents=True)[0])


class IngestionStore:
    def __init__(self, path: str | Path):
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        self.connection = sqlite3.connect(path)
        self.connection.execute("PRAGMA foreign_keys = ON")
        self.connection.executescript(SCHEMA)

    def __enter__(self) -> "IngestionStore":
        return self

    def __exit__(self, *args: object) -> None:
        self.connection.close()

    def save(
        self,
        raw: bytes,
        document: DocumentVersion,
        processing_id: str,
        chunks: tuple[Chunk, ...],
    ) -> IngestionResult:
        with self.connection:
            # Acquire the write lock before duplicate checks, including across CLI processes.
            self.connection.execute("BEGIN IMMEDIATE")
            existing = self.connection.execute(
                "SELECT source_json FROM versions WHERE version_id = ?",
                (document.version_id,),
            ).fetchone()
            if existing:
                stored_source = SourceMetadata.model_validate_json(existing[0])
                if stored_source.model_dump(exclude={"retrieved_at"}) != document.source.model_dump(
                    exclude={"retrieved_at"},
                ):
                    raise MetadataConflictError(
                        "Stored version metadata differs; review the source record explicitly"
                    )
                # Preserve the first recorded retrieval time for this exact version.
                document = document.model_copy(update={"source": stored_source})
                chunks = tuple(c.model_copy(update={"source": stored_source}) for c in chunks)
            found = self.connection.execute(
                "SELECT 1 FROM ingestions WHERE version_id = ? AND processing_id = ?",
                (document.version_id, processing_id),
            ).fetchone()
            if not found:
                self.connection.execute(
                    "INSERT OR IGNORE INTO documents VALUES (?, ?)",
                    (document.document_id, str(document.source.source_url)),
                )
                self.connection.execute(
                    "INSERT OR IGNORE INTO versions VALUES (?, ?, ?, ?, ?)",
                    (
                        document.version_id,
                        document.document_id,
                        document.content_sha256,
                        document.source.model_dump_json(),
                        raw,
                    ),
                )
                self.connection.execute(
                    "INSERT INTO ingestions VALUES (?, ?, ?)",
                    (
                        document.version_id,
                        processing_id,
                        document.model_dump_json(),
                    ),
                )
                self.connection.executemany(
                    "INSERT INTO chunks VALUES (?, ?, ?, ?, ?)",
                    [
                        (c.chunk_id, c.version_id, c.processing_id, c.ordinal, c.model_dump_json())
                        for c in chunks
                    ],
                )
        return IngestionResult(
            document_id=document.document_id,
            version_id=document.version_id,
            processing_id=processing_id,
            chunk_ids=tuple(c.chunk_id for c in chunks),
            duplicate=bool(found),
        )

    def get_document(self, version_id: str, processing_id: str) -> DocumentVersion:
        row = self.connection.execute(
            "SELECT document_json FROM ingestions WHERE version_id = ? AND processing_id = ?",
            (version_id, processing_id),
        ).fetchone()
        if row is None:
            raise KeyError((version_id, processing_id))
        return DocumentVersion.model_validate_json(row[0])

    def get_chunks(self, version_id: str, processing_id: str) -> tuple[Chunk, ...]:
        self.get_document(version_id, processing_id)  # Unknown versions are not empty successes.
        rows = self.connection.execute(
            "SELECT chunk_json FROM chunks WHERE version_id = ? AND processing_id = ? "
            "ORDER BY ordinal",
            (version_id, processing_id),
        )
        return tuple(Chunk.model_validate_json(row[0]) for row in rows)

    def get_raw(self, version_id: str) -> bytes:
        row = self.connection.execute(
            "SELECT raw_bytes FROM versions WHERE version_id = ?",
            (version_id,),
        ).fetchone()
        if row is None:
            raise KeyError(version_id)
        return row[0]

    def counts(self) -> dict[str, int]:
        tables = ("documents", "versions", "ingestions", "chunks")
        return {
            table: self.connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in tables
        }
