"""Bounded parsing. HTML is inert; PDF pages and HTML headings remain addressable."""

import hashlib
import re
from html.parser import HTMLParser

import pymupdf

from regintel.ingestion.errors import MalformedDocumentError, ProcessingLimitError
from regintel.ingestion.models import MediaType, ProcessingLimits, Segment
from regintel.ingestion.text import normalize_text

PIPELINE_VERSION = "policy-structure-v2"
PARSER_SIGNATURE = f"{PIPELINE_VERSION}:pymupdf-{pymupdf.VersionBind}"


# Reviewed policy-body containers in immutable HTML captures. Unknown captures use landmarks.
BODY_CLASSES = {
    "8570e88c3450e1a2257d48c28008f243f9f4cabbc0e25ac8fd95deabdafaca4d": "content",
    "75717545b1c896d5a3bdc3153e39c9abee2b07ecc567f4319010919b57f1f018": "policyContent",
    "bd715654d62383e91d881475c64c9035a8b32714a018ce10f5f35e1186b14e0c": "node-stanford-policy-body",
}


def decode_text(raw: bytes) -> str:
    try:
        # Explicitly support Unicode BOMs, otherwise require UTF-8 rather than guessing.
        if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
            text = raw.decode("utf-16")
        else:
            text = raw.decode("utf-8-sig")
    except UnicodeError as exc:
        raise MalformedDocumentError("Text must be UTF-8 or BOM-marked UTF-16") from exc
    if any(ord(c) < 32 and c not in "\n\r\t\f" for c in text):
        raise MalformedDocumentError("Binary/control characters found in text input")
    return text


class SegmentCollector:
    def __init__(self, limits: ProcessingLimits):
        self.limits = limits
        self.segments: list[Segment] = []
        self.characters = 0

    def add(self, text: str, section: str, page: int | None = None) -> None:
        self.characters += len(text)
        if self.characters > self.limits.max_characters:
            raise ProcessingLimitError("Extracted character limit exceeded")
        normalized = normalize_text(text)
        if not normalized:
            return
        if len(self.segments) >= self.limits.max_segments:
            raise ProcessingLimitError("Segment limit exceeded")
        self.segments.append(
            Segment(
                index=len(self.segments),
                original_text=text,
                normalized_text=normalized,
                page=page,
                section=section,
            )
        )


class PolicyHTMLParser(HTMLParser):
    """Tolerate ordinary HTML omissions, but reject non-markup and incomplete tokens."""

    SKIP = {
        "script",
        "style",
        "noscript",
        "template",
        "iframe",
        "svg",
        "head",
        "nav",
        "footer",
        "search",
    }
    BREAK = {
        "p",
        "div",
        "li",
        "tr",
        "table",
        "section",
        "article",
        "br",
        "hr",
        "header",
        "footer",
        "nav",
        "main",
        "ul",
        "ol",
        "dl",
        "dt",
        "dd",
        "blockquote",
    }
    HEADINGS = {f"h{i}" for i in range(1, 7)}

    def __init__(self, collector: SegmentCollector, scope: str | None = None):
        super().__init__(convert_charrefs=True)
        self.scope = scope
        self.scope_tag = ""
        self.scope_depth = 0
        self.list_numbers: list[int | None] = []
        self.item_paths: list[str] = []
        self.list_parents: list[str] = []
        self.collector = collector
        self.parts: list[str] = []
        self.heading_parts: list[str] = []
        self.heading_tag: str | None = None
        self.heading_path: list[tuple[int, str]] = []
        self.skipping: list[str] = []
        self.seen_tag = False
        self.section_number = 1

    def flush(self) -> None:
        label = " / ".join(title for _, title in self.heading_path) or "Preamble"
        label = " / ".join([label, *filter(None, self.list_parents)])
        items = ""
        if self.item_paths:
            items = " [items " + ", ".join(dict.fromkeys(self.item_paths)) + "]"
        self.collector.add("".join(self.parts), f"Section {self.section_number}{items}: {label}")
        self.item_paths.clear()
        self.parts = []
        self.section_number += 1

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.seen_tag = True
        attributes = dict(attrs)
        if self.scope:
            if not self.scope_depth:
                matches = (
                    tag == "main"
                    if self.scope == "<main>"
                    else self.scope in (attributes.get("class") or "").split()
                )
                if not matches:
                    return
                self.scope_tag = tag
            if tag == self.scope_tag:
                self.scope_depth += 1
        if self.skipping:
            if tag == self.skipping[-1]:
                self.skipping.append(tag)
            return
        if (
            tag in self.SKIP
            or attributes.get("role") in {"navigation", "search", "contentinfo"}
            or "breadcrumbs" in (attributes.get("class") or "").split()
        ):
            self.skipping.append(tag)
            return
        if tag in {"ol", "ul"}:
            lines = normalize_text("".join(self.parts)).splitlines()
            parent = lines[-1] if lines else ""
            body = "".join(self.parts).rstrip()
            before, _, intro = body.rpartition("\n")
            if parent and (self.list_parents or parent.endswith(":") or parent.isupper()):
                self.parts = [before]
                self.flush()
                self.parts = [intro, "\n"]
            else:
                self.flush()
                parent = ""
            self.list_parents.append(parent)
            start = attributes.get("start") or "1"
            self.list_numbers.append(int(start) - 1 if tag == "ol" and start.isdecimal() else None)
        if tag == "li" and self.list_numbers and self.list_numbers[-1] is not None:
            value = attributes.get("value") or ""
            self.list_numbers[-1] = int(value) if value.isdecimal() else self.list_numbers[-1] + 1
            self.item_paths.append(".".join(str(n) for n in self.list_numbers if n is not None))
        if tag in self.HEADINGS:
            if self.heading_tag:
                raise MalformedDocumentError("Nested HTML headings")
            self.flush()
            self.heading_tag = tag
            self.heading_parts = []
        elif tag in self.BREAK:
            self.parts.append("\n")
        elif tag in {"td", "th"}:
            self.parts.append("\t")

    def handle_startendtag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.handle_starttag(tag, attrs)
        if tag in self.SKIP or tag in self.HEADINGS:
            self.handle_endtag(tag)

    def handle_endtag(self, tag: str) -> None:
        if self.scope:
            if not self.scope_depth:
                return
            if tag == self.scope_tag:
                self.scope_depth -= 1
        if self.skipping:
            if tag == self.skipping[-1]:
                self.skipping.pop()
            return
        if tag in {"ol", "ul"} and self.list_parents:
            self.flush()
            self.list_parents.pop()
            self.list_numbers.pop()
        if tag in self.HEADINGS:
            if tag != self.heading_tag:
                raise MalformedDocumentError("Mismatched HTML heading")
            title = normalize_text("".join(self.heading_parts))
            level = int(tag[1])
            self.heading_path = [(n, t) for n, t in self.heading_path if n < level]
            self.heading_path.append((level, title or "Untitled heading"))
            self.parts.append("".join(self.heading_parts) + "\n")
            self.heading_tag = None
        elif tag in self.BREAK:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        if not self.skipping and (not self.scope or self.scope_depth):
            (self.heading_parts if self.heading_tag else self.parts).append(data)


def attach_html_titles(segments: list[Segment]) -> list[Segment]:
    """Keep short introductory labels attached to the following provision in source order."""
    result = []
    pending = []
    for index, segment in enumerate(segments):
        lines = segment.normalized_text.splitlines()
        if (
            index + 1 < len(segments)
            and len(segment.normalized_text.split()) <= 12
            and all(not line.endswith((".", "!", "?", ";")) for line in lines)
            and (
                segment.normalized_text in segments[index + 1].section
                or segment.section.split(": ", 1)[-1].split(" / ")[0]
                == segments[index + 1].section.split(": ", 1)[-1].split(" / ")[0]
            )
        ):
            pending.append(segment.original_text)
            continue
        original = "\n\n".join([*pending, segment.original_text])
        result.append(
            segment.model_copy(
                update=dict(
                    index=len(result),
                    original_text=original,
                    normalized_text=normalize_text(original),
                )
            )
        )
        pending.clear()
    return result


def parse(raw: bytes, media_type: MediaType, limits: ProcessingLimits) -> tuple[Segment, ...]:
    collector = SegmentCollector(limits)
    if media_type == "application/pdf":
        if not raw.startswith(b"%PDF-"):
            raise MalformedDocumentError("Missing PDF signature")
        try:
            with pymupdf.open(stream=raw, filetype="pdf") as pdf:
                if pdf.needs_pass:
                    raise MalformedDocumentError("Encrypted PDFs are not supported")
                if pdf.is_repaired:
                    raise MalformedDocumentError("Malformed PDF required structural repair")
                if len(pdf) > limits.max_pages:
                    raise ProcessingLimitError("PDF page limit exceeded")
                for number, page in enumerate(pdf, 1):
                    text = page.get_text("text", sort=True)
                    if not normalize_text(text) and page.get_images():
                        raise MalformedDocumentError(
                            f"Page {number} contains images without extractable text; "
                            "OCR is required"
                        )
                    collector.add(text, f"Page {number}", number)
        except (RuntimeError, ValueError) as exc:
            raise MalformedDocumentError(f"Cannot parse PDF: {exc}") from exc
    else:
        text = decode_text(raw)
        if len(text) > limits.max_characters:
            raise ProcessingLimitError("Input character limit exceeded")
        if media_type == "text/html":
            scope = BODY_CLASSES.get(hashlib.sha256(raw).hexdigest())
            if not scope and re.search(r"<main(?:\s|>)", text, re.I):
                scope = "<main>"
            parser = PolicyHTMLParser(collector, scope)
            try:
                parser.feed(text)
                if parser.rawdata or parser.heading_tag or parser.skipping:
                    raise MalformedDocumentError("Incomplete HTML markup")
                parser.close()
                if not parser.seen_tag:
                    raise MalformedDocumentError("HTML input contains no elements")
                parser.flush()
                collector.segments = attach_html_titles(collector.segments)
            except (ValueError, AssertionError) as exc:
                raise MalformedDocumentError(f"Cannot parse HTML: {exc}") from exc
        else:
            # Plain text has no reliable heading syntax: use stable paragraph references.
            for number, match in enumerate(re.finditer(r"\S[\s\S]*?(?=\r?\n\s*\r?\n|\Z)", text), 1):
                collector.add(match.group(), f"Paragraph {number}")
    if not collector.segments:
        raise MalformedDocumentError("No extractable text (OCR is not implemented)")
    return tuple(collector.segments)
