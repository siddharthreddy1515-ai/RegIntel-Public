"""Outcome extraction for the pinned NIST CSF 2.0 Core layout."""

import re

import pymupdf

CSF_HEADER = (
    "NIST CSWP 29",
    "The NIST Cybersecurity Framework (CSF) 2.0",
    "February 26, 2024",
)
CSF_BOUNDARY = re.compile(r"^(?:o [A-Z]{2}\.[A-Z]{2}-\d+:|• |[A-Z ]+ \([A-Z]{2}\):|Appendix )")


def official_text(pdf: pymupdf.Document, outcome_id: str, start_page: int) -> tuple[str, int]:
    """Extract the outcome and its last content page from the pinned CSF Core layout."""
    marker = f"o {outcome_id}:"
    parts = []
    last_page = start_page
    if not 1 <= start_page <= len(pdf):
        raise ValueError(f"Invalid PDF page for {outcome_id}: {start_page}")
    for page in range(start_page, len(pdf) + 1):
        lines = [line.strip() for line in pdf[page - 1].get_text().splitlines() if line.strip()]
        # The pinned PDF extracts the running header and printed page number before the body.
        if tuple(lines[:3]) != CSF_HEADER or len(lines) < 5 or not lines[3].isdecimal():
            raise ValueError(f"Unexpected CSF PDF layout on page {page}")
        body = lines[4:]
        if page == start_page:
            matches = [i for i, line in enumerate(body) if line.startswith(marker)]
            if len(matches) != 1:
                raise ValueError(f"Cannot locate unique {outcome_id} on PDF page {start_page}")
            i = matches[0]
            parts.append(body[i].removeprefix(marker))
            body = body[i + 1 :]
        for line in body:
            if CSF_BOUNDARY.match(line):
                wording = " ".join(" ".join(parts).split())
                if not wording:
                    raise ValueError(f"Empty PDF outcome {outcome_id}")
                return wording, last_page
            parts.append(line)
            last_page = page
    raise ValueError(f"Missing end boundary for {outcome_id}")
