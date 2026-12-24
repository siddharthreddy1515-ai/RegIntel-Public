import io
import json
from email.message import Message
from urllib.error import URLError
from urllib.request import Request

import pytest

import regintel.collection as collection
from regintel.cli import main
from regintel.ingestion.errors import SourceDownloadError
from regintel.ingestion.models import ProcessingLimits


class FakeResponse(io.BytesIO):
    """Synthetic network fixture, never a replacement for a real-source check."""

    def __init__(self, raw, media_type="application/pdf"):
        super().__init__(raw)
        self.status = 200
        self.headers = Message()
        self.headers["Content-Type"] = media_type

    def geturl(self):
        return collection.source_catalog()[0]["source_url"]


def stub_response(monkeypatch, raw, media_type="application/pdf"):
    class Opener:
        def open(self, *args, **kwargs):
            return FakeResponse(raw, media_type)

    monkeypatch.setattr(collection, "build_opener", lambda *args: Opener())


def test_download_snapshot_metadata_and_duplicate(tmp_path, monkeypatch, pdf_bytes):
    stub_response(monkeypatch, pdf_bytes)
    entry = collection.source_catalog()[0]
    first = collection.download_source(entry, tmp_path, ProcessingLimits())
    first_metadata = open(first["metadata_path"], encoding="utf-8").read()
    second = collection.download_source(entry, tmp_path, ProcessingLimits())
    assert first == second
    assert open(second["metadata_path"], encoding="utf-8").read() == first_metadata
    assert json.loads(first_metadata)["license_status"] == "needs_human_confirmation"
    # A synthetic network response must not inherit verified real-source claims.
    assert json.loads(first_metadata)["verified_fields"] == []
    assert "renewed verification" in json.loads(first_metadata)["metadata_notes"]


@pytest.mark.parametrize(
    ("raw", "media_type", "limits"),
    [
        (b"", "application/pdf", ProcessingLimits()),
        (b"not-pdf", "application/pdf", ProcessingLimits()),
        (b"<html>denied</html>", "text/html", ProcessingLimits()),
        (b"%PDF-too-long", "application/pdf", ProcessingLimits(max_file_bytes=4)),
    ],
)
def test_download_failures_require_exact_manual_action(
    tmp_path, monkeypatch, raw, media_type, limits
):
    stub_response(monkeypatch, raw, media_type)
    entry = collection.source_catalog()[0]
    with pytest.raises(SourceDownloadError) as error:
        collection.download_source(entry, tmp_path, limits)
    assert entry["source_url"] in str(error.value)
    assert "Required manual action" in str(error.value)
    assert not list(tmp_path.rglob("*.pdf"))


def test_external_failure_is_recorded_and_cli_is_nonzero(tmp_path, monkeypatch, capsys):
    class Opener:
        def open(self, *args, **kwargs):
            raise URLError("synthetic network failure")

    monkeypatch.setattr(collection, "build_opener", lambda *args: Opener())
    assert main(["collect", "--output", str(tmp_path)]) == 1
    results = json.loads(capsys.readouterr().out)
    assert len(results) == 2
    assert all(result["status"] == "blocked" for result in results)


def test_unreviewed_redirect_and_catalog_entry_rejected(tmp_path):
    redirect = collection.SameHostHTTPSRedirect()
    with pytest.raises(SourceDownloadError):
        redirect.redirect_request(
            Request("https://www.nist.gov/test"), None, 302, "", {}, "http://127.0.0.1/private"
        )
    with pytest.raises(SourceDownloadError):
        collection.download_source({"source_url": "http://127.0.0.1"}, tmp_path, ProcessingLimits())


def test_cli_ingest_and_invalid_metadata(tmp_path, source, capsys):
    path = tmp_path / "fixture.txt"
    path.write_text("SYNTHETIC CLI fixture", encoding="utf-8")
    metadata = tmp_path / "source.json"
    metadata.write_text(source.model_dump_json(), encoding="utf-8")
    args = [
        "ingest",
        str(path),
        "--metadata",
        str(metadata),
        "--database",
        str(tmp_path / "test.db"),
    ]
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["duplicate"] is False
    assert main(args) == 0
    assert json.loads(capsys.readouterr().out)["duplicate"] is True
    metadata.write_text("{}", encoding="utf-8")
    assert main(args) == 1
    assert json.loads(capsys.readouterr().err)["error"] == "ValidationError"
