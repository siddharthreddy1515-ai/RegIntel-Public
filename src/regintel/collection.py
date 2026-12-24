"""Explicit collection of the two reviewed public sources; never fabricate replacements."""

import hashlib
import json
import time
from datetime import UTC, datetime
from importlib.resources import files
from pathlib import Path
from urllib.error import HTTPError, URLError
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from regintel.ingestion.errors import SourceDownloadError
from regintel.ingestion.models import ProcessingLimits, SourceMetadata


def source_catalog() -> list[dict]:
    return json.loads(files("regintel").joinpath("sources.json").read_text(encoding="utf-8"))


class SameHostHTTPSRedirect(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        before, after = urlsplit(req.full_url), urlsplit(newurl)
        if after.scheme != "https" or after.netloc != before.netloc:
            raise SourceDownloadError(f"Unreviewed redirect from {req.full_url} to {newurl}")
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def download_source(entry: dict, destination: Path, limits: ProcessingLimits) -> dict:
    """Download only catalog entries. Preserve every snapshot by its byte hash."""
    url = entry["source_url"]
    if entry not in source_catalog():
        raise SourceDownloadError("Only reviewed source catalog entries can be downloaded")
    started = time.monotonic()
    try:
        opener = build_opener(SameHostHTTPSRedirect())
        request = Request(url, headers={"User-Agent": "RegIntel/0.1 public-policy-research"})
        with opener.open(request, timeout=limits.timeout_seconds) as response:
            if response.status != 200:
                raise SourceDownloadError(f"Unexpected HTTP status {response.status}")
            media_type = response.headers.get_content_type()
            if media_type != entry["media_type"]:
                raise SourceDownloadError(f"Expected {entry['media_type']}, received {media_type}")
            content_length = response.headers.get("Content-Length")
            if content_length and int(content_length) > limits.max_file_bytes:
                raise SourceDownloadError("Download exceeds configured file byte limit")
            blocks, total = [], 0
            while block := response.read(min(65536, limits.max_file_bytes - total + 1)):
                total += len(block)
                if total > limits.max_file_bytes:
                    raise SourceDownloadError("Download exceeds configured file byte limit")
                if time.monotonic() - started > limits.timeout_seconds:
                    raise SourceDownloadError("Download time limit exceeded")
                blocks.append(block)
            raw = b"".join(blocks)
            final_url = response.geturl()
        if not raw:
            raise SourceDownloadError("Source returned an empty response")
        if entry["media_type"] == "application/pdf" and not raw.startswith(b"%PDF-"):
            raise SourceDownloadError("Source did not return a PDF signature")
        if entry["media_type"] == "text/html" and b"Information Security" not in raw:
            raise SourceDownloadError(
                "Expected policy title missing; inspect returned page manually"
            )
    except (HTTPError, URLError, TimeoutError, OSError, ValueError, SourceDownloadError) as exc:
        raise SourceDownloadError(
            f"{url}: {exc}. Required manual action: download the exact source in a browser, "
            "verify it is the official document, and supply its local file plus provenance JSON "
            "to 'regintel ingest'. No substitute document was used."
        ) from exc
    digest = hashlib.sha256(raw).hexdigest()
    folder = destination / entry["key"] / digest
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / entry["filename"]
    metadata_path = folder / "source.json"
    metadata = SourceMetadata(
        **{
            key: value
            for key, value in entry.items()
            if key not in {"key", "filename", "media_type", "reviewed_sha256"}
        },
        retrieved_at=datetime.now(UTC),
    )
    if digest != entry["reviewed_sha256"]:
        metadata = metadata.model_copy(
            update={
                "verified_fields": (),
                "metadata_notes": metadata.metadata_notes
                + " This downloaded snapshot differs from "
                "the reviewed byte hash; all catalog metadata claims require renewed verification.",
            }
        )
    # Existing snapshots retain their original retrieval date and metadata.
    if path.exists() and path.read_bytes() != raw:
        raise SourceDownloadError(f"Stored snapshot corruption at {path}; inspect manually")
    path.write_bytes(raw)
    if not metadata_path.exists():
        metadata_path.write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
    return {
        "key": entry["key"],
        "source_url": url,
        "final_url": final_url,
        "path": str(path),
        "metadata_path": str(metadata_path),
        "sha256": digest,
        "bytes": len(raw),
        "status": "downloaded",
    }


def collect(destination: Path, limits: ProcessingLimits | None = None) -> list[dict]:
    limits = limits or ProcessingLimits()
    results = []
    for entry in source_catalog():
        try:
            results.append(download_source(entry, destination, limits))
        except SourceDownloadError as exc:
            # Stop this source, preserve the exact blocker, and continue only independent sources.
            results.append(
                {
                    "key": entry["key"],
                    "source_url": entry["source_url"],
                    "status": "blocked",
                    "error": str(exc),
                }
            )
    destination.mkdir(parents=True, exist_ok=True)
    (destination / "collection.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results
