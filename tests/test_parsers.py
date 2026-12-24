import pymupdf
import pytest

from regintel.ingestion.errors import MalformedDocumentError, ProcessingLimitError
from regintel.ingestion.models import ProcessingLimits
from regintel.ingestion.parsers import parse
from regintel.ingestion.text import normalize_text, tokenize


def test_normalization_and_token_offsets():
    original = "  Cafe\u0301\tACCESS\r\n\r\n\r\n  multi\u00adfactor\u00a0policy.  "
    normalized = normalize_text(original)
    assert normalized == "Café ACCESS\n\nmultifactor policy."
    assert normalize_text(normalized) == normalized
    tokens = tokenize(normalized)
    assert [token.value for token in tokens] == ["café", "access", "multifactor", "policy", "."]
    assert all(normalized[t.start : t.end].casefold() == t.value for t in tokens)
    assert tokenize("") == []


def test_pdf_pages_and_original_text(pdf_bytes):
    segments = parse(pdf_bytes, "application/pdf", ProcessingLimits())
    assert [s.page for s in segments] == [1, 2]
    assert [s.section for s in segments] == ["Page 1", "Page 2"]
    assert "Alpha access policy." in segments[0].original_text
    assert "Beta authentication policy." in segments[1].normalized_text


def test_html_headings_entities_tables_and_inert_content():
    raw = b"""<!doctype html><html><head><script>evil()</script><style>bad</style></head>
    <body><h1>Access</h1><p>Require <b>MFA</b> &amp; approval.</p>
    <h2>Exceptions</h2><table><tr><td>A</td><td>B</td></tr></table>
    <p>Keep evidence.</p><iframe>hidden</iframe></body></html>"""
    segments = parse(raw, "text/html", ProcessingLimits())
    assert len(segments) == 2
    assert segments[0].section.endswith("Access")
    assert segments[1].section.endswith("Access / Exceptions")
    assert "Require MFA & approval." in segments[0].normalized_text
    assert "A B" in segments[1].normalized_text
    assert not any(
        word in " ".join(s.original_text for s in segments) for word in ("evil", "bad", "hidden")
    )


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "utf-16"])
def test_plain_text_unicode_and_paragraphs(encoding):
    segments = parse(
        "Synthetic café.\n\nSecond paragraph!".encode(encoding), "text/plain", ProcessingLimits()
    )
    assert len(segments) == 2
    assert segments[0].section == "Paragraph 1"
    assert segments[1].section == "Paragraph 2"
    assert segments[0].normalized_text == "Synthetic café."


@pytest.mark.parametrize(
    ("raw", "media_type"),
    [
        (b"not a pdf", "application/pdf"),
        (b"%PDF-1.7\nbroken", "application/pdf"),
        (b"\xff\x00\x01", "text/plain"),
        (b"a\x00b", "text/plain"),
        (b"   \n", "text/plain"),
        (b"plain text posing as html", "text/html"),
        (b"<html><h1>Unclosed", "text/html"),
        (b"<p incomplete", "text/html"),
        (b"<h1>wrong</h2>", "text/html"),
        (b"<html><script>only script</script></html>", "text/html"),
    ],
)
def test_malformed_documents_fail(raw, media_type):
    with pytest.raises(MalformedDocumentError):
        parse(raw, media_type, ProcessingLimits())


def test_encrypted_and_image_only_pdf_fail():
    with pymupdf.open() as pdf:
        pdf.new_page()
        image_only = pdf.tobytes()
        encrypted = pdf.tobytes(encryption=pymupdf.PDF_ENCRYPT_AES_256, user_pw="test-only")
    for raw in (image_only, encrypted):
        with pytest.raises(MalformedDocumentError):
            parse(raw, "application/pdf", ProcessingLimits())


def test_pdf_page_and_extracted_character_limits(pdf_bytes):
    with pytest.raises(ProcessingLimitError, match="page"):
        parse(pdf_bytes, "application/pdf", ProcessingLimits(max_pages=1))
    with pytest.raises(ProcessingLimitError, match="character"):
        parse(pdf_bytes, "application/pdf", ProcessingLimits(max_characters=10))


def test_mixed_text_and_scanned_pdf_does_not_silently_drop_page():
    with pymupdf.open() as pdf:
        pdf.new_page().insert_text((72, 72), "SYNTHETIC readable page")
        scanned = pdf.new_page()
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, (0, 0, 10, 10))
        pixmap.clear_with(255)
        scanned.insert_image(pymupdf.Rect(0, 0, 100, 100), stream=pixmap.tobytes("png"))
        raw = pdf.tobytes()
    with pytest.raises(MalformedDocumentError, match="Page 2.*OCR"):
        parse(raw, "application/pdf", ProcessingLimits())


@pytest.mark.parametrize(
    ("raw", "media_type", "limits"),
    [
        (b"long text", "text/plain", ProcessingLimits(max_characters=3)),
        (b"<p>long text</p>", "text/html", ProcessingLimits(max_characters=3)),
        (b"one\n\ntwo", "text/plain", ProcessingLimits(max_segments=1)),
        (b"<h1>one</h1><h1>two</h1>", "text/html", ProcessingLimits(max_segments=1)),
    ],
)
def test_text_processing_limits(raw, media_type, limits):
    with pytest.raises(ProcessingLimitError):
        parse(raw, media_type, limits)
