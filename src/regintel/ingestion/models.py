"""Validated contracts persisted as JSON; unknown metadata stays explicit."""

from datetime import date
from typing import Literal

from pydantic import AnyHttpUrl, AwareDatetime, BaseModel, ConfigDict, Field, model_validator

MediaType = Literal["application/pdf", "text/html", "text/plain"]
MetadataField = Literal["title", "publisher", "publication_version", "publication_date"]


class Contract(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class SourceMetadata(Contract):
    source_url: AnyHttpUrl
    title: str = Field(min_length=1)
    publisher: str = Field(min_length=1)
    kind: Literal["framework", "organizational_policy", "reference", "synthetic_fixture"]
    retrieved_at: AwareDatetime
    publication_version: str = Field(default="unknown", min_length=1)
    publication_date: date | None = None
    verified_fields: tuple[MetadataField, ...] = ()
    metadata_notes: str = "Metadata is unverified unless listed in verified_fields."
    license_status: Literal["needs_human_confirmation", "verified"] = "needs_human_confirmation"
    license_notes: str = "No reuse permission has been verified."
    license_url: AnyHttpUrl | None = None

    @model_validator(mode="after")
    def check_unknown_metadata(self) -> "SourceMetadata":
        if "publication_version" in self.verified_fields and self.publication_version == "unknown":
            raise ValueError("An unknown publication version cannot be verified")
        if "publication_date" in self.verified_fields and self.publication_date is None:
            raise ValueError("An unknown publication date cannot be verified")
        return self


class ProcessingConfig(Contract):
    strategy: Literal["fixed", "structure"] = "structure"
    chunk_size: int = Field(default=256, ge=1, le=10000)
    overlap: int = Field(default=32, ge=0)

    @model_validator(mode="after")
    def check_overlap(self) -> "ProcessingConfig":
        if self.overlap >= self.chunk_size:
            raise ValueError("overlap must be smaller than chunk_size")
        return self


class ProcessingLimits(Contract):
    max_file_bytes: int = Field(default=20 * 1024 * 1024, ge=1)
    max_pages: int = Field(default=500, ge=1)
    max_characters: int = Field(default=2_000_000, ge=1)
    max_segments: int = Field(default=20_000, ge=1)
    max_chunks: int = Field(default=50_000, ge=1)
    timeout_seconds: float = Field(default=30.0, gt=0, le=300)


class Segment(Contract):
    index: int = Field(ge=0)
    original_text: str
    normalized_text: str
    page: int | None = Field(default=None, ge=1)
    section: str = Field(min_length=1)


class DocumentVersion(Contract):
    document_id: str
    version_id: str
    content_sha256: str
    media_type: MediaType
    source: SourceMetadata
    # Immutable raw bytes are stored separately; this is the extracted, pre-normalization text.
    original_text: str
    segments: tuple[Segment, ...]
    parser_signature: str


class SourceSpan(Contract):
    segment_index: int = Field(ge=0)
    start: int = Field(ge=0)
    end: int = Field(gt=0)
    page: int | None = Field(default=None, ge=1)
    section: str


class Chunk(Contract):
    chunk_id: str
    document_id: str
    version_id: str
    processing_id: str
    ordinal: int = Field(ge=0)
    text: str = Field(min_length=1)
    token_count: int = Field(ge=1)
    source: SourceMetadata
    spans: tuple[SourceSpan, ...] = Field(min_length=1)


class IngestionResult(Contract):
    document_id: str
    version_id: str
    processing_id: str
    chunk_ids: tuple[str, ...]
    duplicate: bool
