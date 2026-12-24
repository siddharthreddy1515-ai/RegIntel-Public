"""Explicit ingestion failures; callers must not treat these as empty successes."""


class IngestionError(Exception):
    """Base class for expected ingestion failures."""


class UnsupportedFormatError(IngestionError):
    """The file type is not supported."""


class MalformedDocumentError(IngestionError):
    """Content is invalid, encrypted or has no extractable text."""


class ProcessingLimitError(IngestionError):
    """A configured resource limit was exceeded."""


class SourceDownloadError(IngestionError):
    """A real source needs an explicit download or manual resolution."""


class MetadataConflictError(IngestionError):
    """The same stored version was supplied with conflicting metadata."""
