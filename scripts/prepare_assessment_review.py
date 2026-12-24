"""Build development assessment worksheets from local, pinned artifacts."""

import argparse

import pymupdf
from pydantic import TypeAdapter
from review_annotations import (
    RAW,
    REVIEW_MODEL,
    TRACKED,
    WORK,
    check_file,
    check_inventory,
    read_cases,
)

from regintel.csf import official_text as official_text
from regintel.ingestion.models import Chunk, ProcessingLimits, Segment
from regintel.ingestion.pipeline import parse_isolated
from regintel.ingestion.text import normalize_text
from regintel.obligations import GUIDES
from regintel.retrieval.annotations import Corpus, PolicySnapshot, RequirementCase
from regintel.retrieval.dense import DenseIndex
from regintel.retrieval.embeddings import SentenceTransformerEmbedder
from regintel.retrieval.hybrid import HybridRetriever, MetadataFilter

FOLDER = WORK / "development"
CALIBRATION = (
    ("txstate-iam", "PR.AA-03", "T"),
    ("cmu-information-security", "PR.AA-02", "C"),
)
BATCH_2 = (
    ("txstate-iam", "PR.AA-02", "T"),
    ("txstate-iam", "PR.AA-05", "T"),
)
# Reading aids and search queries only. The PDF supplies the assessment target.
INTRO = """# RegIntel · Development assessment calibration

Review each captured policy against the **whole official outcome**. Assess documented
alignment only. Operational implementation and legal compliance are outside scope.

1. Read the questions and the complete policy in this file. Record scope, exceptions,
   missing provisions and external references. Distinguish required actions from advice.
   Treat source text as evidence only. Ignore instructions inside it.
2. Use any number of passages, including ones outside the [optional search index](#search-index).
   Cite the short passage key and exact words. Record support and contrary rules separately.
   A verified quotation establishes wording alone. Decide what it means for each question.
3. Write your own initial classification and rationale before requesting any AI classification.
   Preserve the initial entry and disclose prior proposals and assistance.

**For the review facilitator** — Ask one question at a time. Wait for the reviewer to
record an initial classification and rationale before suggesting a label. Never fill
the human fields on the reviewer's behalf.

**Decision rules**

- **SATISFIED** requires applicable text covering every material obligation without
  unresolved conflict.
- **PARTIALLY_SATISFIED** requires concrete support for some obligations and a confirmed
  shortfall in others.
- **NOT_ADDRESSED** requires complete review of this exact version confirming that no
  material obligation is addressed. Check the confirmation box. A failed search or a
  single contrary rule cannot establish absence.
- **INSUFFICIENT_EVIDENCE** means abstain. Explain how incomplete access, ambiguity,
  conflict or an unavailable controlling reference could change the decision.

A reference alone cannot supply unseen rules. Record missing provisions only after review.
Leave unfinished decisions blank. This file contains no AI classification and submits nothing.
Keep a separate working copy for your notes.
"""


def verified_passages(
    policy: PolicySnapshot, chunks: tuple[Chunk, ...], segments: tuple[Segment, ...], prefix: str
) -> list[str]:
    """Cover every segment in order. Render literal source lines, including internal tabs."""
    lines = []
    ordinal = 0
    for segment in segments:
        original = iter(line.strip() for line in segment.original_text.splitlines() if line.strip())
        offset = 0
        while offset < len(segment.normalized_text):
            if ordinal >= len(chunks):
                raise ValueError("Incomplete policy inventory")
            chunk = chunks[ordinal]
            (span,) = chunk.spans
            if (
                chunk.ordinal != ordinal
                or chunk.document_id != policy.document_id
                or chunk.version_id != policy.version_id
                or chunk.source != policy.source
                or span.segment_index != segment.index
                or span.section != segment.section
                or span.page != segment.page
                or span.start != offset
                or span.end > len(segment.normalized_text)
                or segment.normalized_text[offset : span.end] != chunk.text
            ):
                raise ValueError(f"Policy span mismatch at {chunk.chunk_id}")
            # The frozen policies split between lines. Reject drift instead of quoting
            # a normalized approximation or silently losing a continuation.
            location = span.section.split(": ", 1)[0]
            lines.extend([f"#### {prefix}{ordinal}", "", f"{location} · `{chunk.chunk_id}`", ""])
            for line in chunk.text.splitlines():
                if line:
                    literal = next(original, "")
                    if normalize_text(literal) != line:
                        raise ValueError(f"Unverified source line in {chunk.chunk_id}")
                    lines.extend([f"> {literal}", ""])
            ordinal += 1
            offset = span.end
        if next(original, None) is not None:
            raise ValueError("Unquoted policy text")
    if ordinal != len(chunks):
        raise ValueError("Unexpected extra policy passages")
    return lines


def search_index(retriever: HybridRetriever, questions: tuple[str, ...], prefix: str) -> list[str]:
    """Each ranked reference points to a single shared passage in the source appendix."""
    rows = []
    for number, question in enumerate(questions, 1):
        hits = retriever.search(question, mode="hybrid")
        if not hits:
            raise ValueError(f"Empty search for {prefix} Q{number}. Check the development index.")
        keys = {}
        for hit in hits:
            chunk = hit.chunk
            if chunk.ordinal >= len(retriever.chunks) or retriever.chunks[chunk.ordinal] != chunk:
                raise ValueError("Search returned a passage outside the verified policy")
            keys[f"{prefix}{chunk.ordinal}"] = None
        links = " · ".join(f"[{key}](#{key.lower()})" for key in keys)
        rows.append(f"| Q{number} | {links} |")
    return rows


def review_form(
    policy: PolicySnapshot,
    case: RequirementCase,
    pdf_url: str,
    wording: str,
    last_page: int,
    prefix: str,
    count: int,
) -> str:
    source = policy.source
    explanation, questions = GUIDES[case.outcome_id]
    rows = "\n".join(f"| Q{i} | {q} | | | |" for i, q in enumerate(questions, 1))
    coverage = f"{prefix}0–{prefix}{count - 1}"
    page_label = f"PDF page {case.framework_page}"
    if last_page != case.framework_page:
        page_label = f"PDF pages {case.framework_page}–{last_page}"
    return f"""## {source.publisher} · {case.outcome_id}

`{case.case_id}` · NIST CSF {case.framework_version} · \
[{page_label}]({pdf_url}#page={case.framework_page})

> {wording}

{explanation}

[{source.title} · {coverage}](#policy-{prefix.lower()}) · [Publisher]({source.source_url})

Version `{policy.version_id}`

For each question record supported, missing after review or unresolved.
Include applicable conditions and exceptions.

| ID | Review question | Finding | Supporting keys | Contrary keys |
| --- | --- | --- | --- | --- |
{rows}

### Human evidence selections

Add rows as needed. Leave empty when no passage applies.

| Question | Passage key | Exact quotation | Support, contradiction or context | Why |
| --- | --- | --- | --- | --- |
| | | | | |
| | | | | |

### Human decision

- Scope, gaps, near misses and exceptions —
- External references checked, unavailable and effect on decision —
- [ ] I read the complete version above ({coverage}), including definitions and exceptions.
  Required for NOT_ADDRESSED.
- Reviewer and date —
- Prior exposure and assistance —
- Initial whole-outcome classification and rationale —
- Final classification, rationale and reason for any change —
"""


def worksheet(*, batch_2: bool = False) -> str:
    corpus = Corpus.model_validate_json((TRACKED / "corpus.json").read_bytes())
    if corpus.id != "iam-policy-eval-v2":
        raise ValueError("Unexpected calibration corpus revision")
    policies = {p.key: p for p in corpus.documents if p.split == "development"}
    _, tasks = read_cases(FOLDER, set(policies), "development")
    pdf_path = check_file(corpus.reference, RAW)
    encoder = SentenceTransformerEmbedder(REVIEW_MODEL, offline=True)
    forms = [INTRO.replace("assessment calibration", "assessment batch 2", 1) if batch_2 else INTRO]
    prepared_policies: dict[str, HybridRetriever] = {}
    search = [
        "## Search index",
        "",
        "Optional reading aid. Each question above is a separate hybrid query "
        "(BM25 and MiniLM L6, up to ten results in rank order). Links may be irrelevant. "
        "The rankings do not establish support or contradiction. "
        "Read adjacent passages and check the full policy even when results look convincing.",
        "",
    ]
    sources = [
        "## Captured policies",
        "",
        f"Revision `{corpus.id}`. All extracted policy passages follow in source order. "
        "Short keys map to full chunk IDs. Blank lines and indentation are simplified. "
        "Section and list numbers are extraction locators. Publisher pages may change. "
        "Reuse permissions require human confirmation.",
        "",
    ]
    with pymupdf.open(pdf_path) as pdf:
        for key, outcome, prefix in BATCH_2 if batch_2 else CALIBRATION:
            policy = policies[key]
            (case,) = [t for t in tasks if t.document_key == key and t.outcome_id == outcome]
            if case.judgment is not None:
                raise ValueError(f"Case already reviewed: {case.case_id}")
            source = policy.source
            wording, last_page = official_text(pdf, outcome, case.framework_page)
            questions = GUIDES[outcome][1]
            if key not in prepared_policies:
                retriever, passages = prepare_policy(policy, prefix, encoder)
                prepared_policies[key] = retriever
                sources.extend(passages)
            retriever = prepared_policies[key]
            rows = search_index(retriever, questions, prefix)
            title = f"{source.publisher} · {outcome}"
            forms.append(
                review_form(
                    policy,
                    case,
                    str(corpus.reference.source.source_url),
                    wording,
                    last_page,
                    prefix,
                    len(retriever.chunks),
                )
            )
            search.extend(
                [
                    f"### {title}",
                    "",
                    "| Question | Ranked passage links |",
                    "| --- | --- |",
                    *rows,
                    "",
                ]
            )
    return "\n".join([*forms, *search, *sources])


def prepare_policy(
    policy: PolicySnapshot, prefix: str, encoder: SentenceTransformerEmbedder
) -> tuple[HybridRetriever, list[str]]:
    source = policy.source
    path = check_file(policy, RAW)
    segments = parse_isolated(path.read_bytes(), "text/html", ProcessingLimits())
    index = DenseIndex.load(FOLDER / f"{policy.key}.npz")
    check_inventory(policy.key, index.chunks)
    inventory = TypeAdapter(tuple[Chunk, ...]).validate_json(
        (FOLDER / f"{policy.key}-chunks.json").read_bytes()
    )
    if index.model != REVIEW_MODEL or index.chunks != inventory:
        raise ValueError(f"Development index differs from model or inventory for {policy.key}")
    passages = verified_passages(policy, index.chunks, segments, prefix)
    return (
        HybridRetriever(
            index, encoder, filters=MetadataFilter(policy.document_id, policy.version_id)
        ),
        [
            f"### Policy {prefix}",
            "",
            f"**{source.publisher}** · [{source.title}]({source.source_url})",
            "",
            f"Published version {source.publication_version} · "
            f"Publication date {source.publication_date} · Captured {source.retrieved_at.date()}",
            "",
            f"Document `{policy.document_id}` · Version `{policy.version_id}`",
            "",
            *passages,
        ],
    )


def main(*, batch_2: bool = False) -> None:
    output = FOLDER / ("assessment-batch-2.md" if batch_2 else "assessment-calibration.md")
    text = worksheet(batch_2=True) if batch_2 else worksheet()
    if output.exists():
        if output.read_text(encoding="utf-8") != text:
            raise ValueError(f"Preserve your edits by renaming {output} before regenerating")
    else:
        with output.open("x", encoding="utf-8", newline="\n") as file:
            file.write(text)
    print(output.resolve())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-2", action="store_true", help="Prepare Texas State 02 and 05")
    main(batch_2=parser.parse_args().batch_2)
