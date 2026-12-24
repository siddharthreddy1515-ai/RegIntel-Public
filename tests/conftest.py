"""All generated fixtures are synthetic test data, not organizational evidence."""

from datetime import UTC, datetime

import pymupdf
import pytest

from regintel.ingestion.models import SourceMetadata


@pytest.fixture
def source():
    return SourceMetadata(
        source_url="https://example.invalid/synthetic-policy",
        title="SYNTHETIC test fixture",
        publisher="Synthetic test suite",
        kind="synthetic_fixture",
        retrieved_at=datetime(2026, 12, 9, tzinfo=UTC),
        license_notes="Generated exclusively for isolated tests; not real organizational data.",
    )


@pytest.fixture
def pdf_bytes():
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "SYNTHETIC FIXTURE\nAlpha access policy.")
        pdf.new_page().insert_text((72, 72), "SYNTHETIC FIXTURE\nBeta authentication policy.")
        return pdf.tobytes()
