"""Local Streamlit workspace for documented security policy alignment."""

import hashlib
import json
import os
import sqlite3
from datetime import UTC, date, datetime
from difflib import SequenceMatcher
from html import escape
from pathlib import Path
from time import perf_counter
from urllib.parse import urlsplit

import streamlit as st
from pydantic import ValidationError

from regintel.assessment import (
    ABSTAIN,
    AbsenceReview,
    Finding,
    assess_policy,
    confirm_absence,
    review_full_policy,
    structured_assessor,
    verified_answer,
)
from regintel.change_impact import (
    NIST_SOURCES,
    Outcome,
    extract_outcomes,
    framework_report,
    markdown_report,
    pinned_source,
    policy_impact,
)
from regintel.ingestion.chunking import processing_id, stable_id
from regintel.ingestion.errors import IngestionError
from regintel.ingestion.models import DocumentVersion, ProcessingConfig, SourceMetadata, SourceSpan
from regintel.ingestion.parsers import PARSER_SIGNATURE
from regintel.ingestion.pipeline import FORMATS, ingest_bytes
from regintel.llm import OllamaProvider, provider, selection
from regintel.retrieval import SearchHit, SparseIndex
from regintel.retrieval.dense import DenseIndex
from regintel.retrieval.embeddings import DEFAULT_MODEL, MODELS, SentenceTransformerEmbedder
from regintel.retrieval.grounded import ProviderError, generate_grounded
from regintel.retrieval.hybrid import (
    HYBRID_MODES,
    CrossEncoderReranker,
    HybridMode,
    HybridRetriever,
)
from regintel.retrieval.model_chunks import model_chunks
from regintel.storage import (
    IngestionStore,
    StoredRun,
    list_document_runs,
    load_retrieval_chunks,
    load_retrieval_documents,
)

Run = tuple[str, str]
MODES = {
    "hybrid": "Hybrid",
    "bm25": "BM25",
    "tfidf": "TF-IDF",
    "dense": "Dense",
    "reranked": "Reranked",
}
SECTIONS = ("Change impact", "Documents", "Evidence search", "Policy assessment")


@st.cache_resource(scope="session", show_spinner=False)
def encoder(offline: bool) -> SentenceTransformerEmbedder:
    return SentenceTransformerEmbedder(MODELS[DEFAULT_MODEL], offline=offline)


@st.cache_resource(scope="session", show_spinner=False)
def reranker(offline: bool) -> CrossEncoderReranker:
    return CrossEncoderReranker(offline=offline)


def file_stamp(path: Path) -> tuple[int, int]:
    try:
        info = path.stat()
    except FileNotFoundError:
        return 0, 0
    return info.st_size, info.st_mtime_ns


def database_stamp(path: Path) -> tuple:
    return file_stamp(path), file_stamp(path.with_name(f"{path.name}-wal"))


@st.cache_resource(scope="session", max_entries=12, show_spinner=False)
def retrieval_index(
    database: Path, runs: tuple[Run, ...], revision: tuple, sparse: bool, offline: bool
) -> SparseIndex | DenseIndex:
    # The revision is a cache key for external updates. Run IDs distinguish ingestions.
    if sparse:
        return SparseIndex(tuple(c for run in runs for c in load_retrieval_chunks(database, [run])))
    embedder = encoder(offline)
    docs = tuple(load_retrieval_documents(database, [run])[0] for run in runs)
    return DenseIndex.build(model_chunks(docs, embedder), embedder)


@st.cache_resource(scope="session", max_entries=12, show_spinner=False)
def retrieval_engine(
    database: Path, runs: tuple[Run, ...], revision: tuple, mode: HybridMode, offline: bool
) -> SparseIndex | HybridRetriever:
    index = retrieval_index(database, runs, revision, mode in {"bm25", "tfidf"}, offline)
    if isinstance(index, SparseIndex):
        return index
    return HybridRetriever(
        index, encoder(offline), reranker(offline) if mode == "reranked" else None
    )


def search(
    database: Path, runs: tuple[Run, ...], query: str, mode: HybridMode, limit: int, offline: bool
) -> tuple[list[SearchHit], float]:
    if not query.strip():
        raise ValueError("Enter a search query.")
    engine = retrieval_engine(database, runs, database_stamp(database), mode, offline)
    start = perf_counter()
    hits = engine.search(query, mode, limit=limit)
    return hits, (perf_counter() - start) * 1_000


@st.cache_data(max_entries=4, show_spinner=False)
def comparison(sources: Path, revision: tuple) -> dict:
    return framework_report(sources)


@st.cache_data(max_entries=4, show_spinner=False)
def current_outcomes(sources: Path, revision: tuple) -> dict[str, Outcome]:
    outcomes = extract_outcomes(pinned_source(sources, "2.0"), "2.0")
    return {key: value for key, value in outcomes.items() if key.startswith("PR.AA-")}


def source_stamps(sources: Path) -> tuple:
    return tuple(file_stamp(sources / s["filename"]) for s in NIST_SOURCES.values())


def label(row: StoredRun) -> str:
    return f"{row.source.title} · {row.source.publication_version} · {row.version_id[4:12]}"


def uploaded_document(database, filename, data, title, publisher, version, url, kind):
    if not all(value.strip() for value in (title, publisher, url)):
        raise ValueError("Title, publisher and source URL are required.")
    parsed = urlsplit(url)
    if parsed.username or parsed.password:
        raise ValueError("Enter a source URL without credentials.")
    metadata = SourceMetadata(
        source_url=url.strip(),
        title=title.strip(),
        publisher=publisher.strip(),
        publication_version=version.strip() or "unknown",
        kind=kind,
        retrieved_at=datetime.now(UTC),
    )
    with IngestionStore(database) as store:
        return ingest_bytes(data, Path(filename).suffix, metadata, store)


def load_doc(database: Path, row: StoredRun) -> DocumentVersion:
    return load_retrieval_documents(database, [row.ids])[0]


def location(span: SourceSpan) -> str:
    return f"PDF page {span.page}" if span.page else span.section.split(" / ", 2)[0]


def source_context(doc: DocumentVersion, span: SourceSpan) -> None:
    st.text(f"{location(span)} · segment {span.segment_index} · offsets {span.start}–{span.end}")
    if location(span) != span.section:
        st.text(span.section)
    if 0 <= span.segment_index < len(doc.segments):
        with st.container(height=220):
            st.text(doc.segments[span.segment_index].normalized_text)


def reingest(database: Path, doc: DocumentVersion):
    suffix = next(ext for ext, media in FORMATS.items() if media == doc.media_type)
    with IngestionStore(database) as store:
        data = store.get_raw(doc.version_id)
        digest = hashlib.sha256(data).hexdigest()
        identity = stable_id("doc", str(doc.source.source_url))
        if digest != doc.content_sha256 or stable_id("ver", identity, digest) != doc.version_id:
            raise ValueError("Stored bytes or source identity do not match this version.")
        return ingest_bytes(data, suffix, doc.source, store)


def upload_form(database: Path) -> None:
    st.caption(
        "PDF with a text layer, HTML, UTF-8 or BOM-marked UTF-16 text. "
        "20 MiB, 500 pages, two million characters and 30 seconds per parse. "
        "Check tables and HTML navigation manually. No OCR."
    )
    with st.form("upload"):
        uploaded = st.file_uploader("Policy or reference file", type=[k[1:] for k in FORMATS])
        left, right = st.columns(2)
        title = left.text_input("Document title")
        publisher = right.text_input("Publisher")
        url = left.text_input("Source URL")
        version = right.text_input("Publication version", placeholder="Unknown if unavailable")
        kind = st.selectbox(
            "Document type",
            ("organizational_policy", "reference", "framework"),
            format_func=lambda key: key.replace("_", " ").capitalize(),
        )
        submitted = st.form_submit_button("Ingest document", type="primary")
    if submitted:
        if uploaded is None:
            st.warning("Choose a PDF, HTML or text file.")
        else:
            try:
                with st.spinner("Validating and extracting the document…"):
                    result = uploaded_document(
                        database,
                        uploaded.name,
                        uploaded.getvalue(),
                        title,
                        publisher,
                        version,
                        url,
                        kind,
                    )
                st.session_state["ingest_notice"] = (
                    "This document version and processing run are already stored."
                    if result.duplicate
                    else f"Stored {len(result.chunk_ids)} passages."
                )
                st.rerun()
            except ValidationError:
                st.error("Enter valid source metadata, including an HTTP or HTTPS URL.")
            except (IngestionError, ValueError) as exc:
                st.error(str(exc))


def documents(database: Path, rows: tuple[StoredRun, ...]) -> None:
    st.title("Documents")
    st.caption("Manage source versions and inspect the text used for policy review.")
    if notice := st.session_state.pop("ingest_notice", None):
        st.success(notice)
    with st.expander("Import document", icon=":material/upload_file:", expanded=not rows):
        upload_form(database)
    st.subheader("Document library")
    if not rows:
        st.info("The document library is empty. Start with a supported local file.")
        return
    with st.container(border=True, gap="xsmall", height=260 if len(rows) > 3 else "content"):
        for index, entry in enumerate(rows):
            if index:
                st.divider(gap="xxsmall")
            with st.container(horizontal=True, vertical_alignment="center"):
                st.text(entry.source.title, width="content")
                st.badge(f"{entry.chunk_count} chunks", color="blue")
            kind = entry.source.kind.replace("_", " ").capitalize()
            st.text(
                f"{entry.source.publisher} · {kind} · Version {entry.source.publication_version}"
            )
    row = st.selectbox("Inspect document", rows, format_func=label)
    doc = load_doc(database, row)
    current = doc.model_copy(update={"parser_signature": PARSER_SIGNATURE})
    if processing_id(current, ProcessingConfig()) != row.processing_id:
        with st.container(border=True):
            st.badge("Different processing settings", color="orange")
            st.caption(
                "Older extraction may include site navigation. "
                "Re-ingestion uses stored bytes and current defaults, preserving prior runs."
            )
            if st.button("Re-ingest stored version", icon=":material/refresh:"):
                with st.spinner("Checking original bytes and parsing…"):
                    result = reingest(database, doc)
                st.session_state["ingest_notice"] = (
                    "Current defaults already stored. Latest run remains selected."
                    if result.duplicate
                    else f"Stored {len(result.chunk_ids)} chunks. Earlier processing retained."
                )
                st.rerun()
    if doc.segments:
        i = st.selectbox(
            "Extracted section",
            range(len(doc.segments)),
            format_func=lambda n: f"{n} · {doc.segments[n].section}",
            key=f"preview-{row.ids}",
        )
        st.caption(f"{len(doc.segments)} segments · Citation offsets refer to normalized text")
        with st.container(height=300, border=True):
            st.text(doc.segments[i].normalized_text)
    with st.expander("Document provenance"):
        st.json(
            {
                "version_id": row.version_id,
                "processing_id": row.processing_id,
                "content_sha256": doc.content_sha256,
                "parser": doc.parser_signature,
                "media_type": doc.media_type,
                **row.source.model_dump(mode="json"),
            }
        )


def provider_panel() -> tuple[str, str | None]:
    names = {"ollama": "Ollama · Local", "openai": "OpenAI · External", "groq": "Groq · External"}
    try:
        initial, _ = selection()
    except ValueError:
        st.warning("Invalid REGINTEL_LLM_PROVIDER. Generation disabled.")
        return "disabled", None
    name = st.selectbox(
        "Inference provider",
        tuple(names),
        index=list(names).index(initial),
        format_func=names.__getitem__,
        key="backend",
    )
    _, model = selection(name)
    if model:
        st.text(model)
    if name == "groq":
        st.caption(
            "External · Credentials configured"
            if os.getenv("GROQ_API_KEY", "").strip()
            else "External · GROQ_API_KEY unavailable"
        )
        st.info(
            "Public development benchmark only. Run the benchmark with explicit consent. "
            "Uploaded policies and arbitrary queries are excluded."
        )
        return name, None
    if name == "openai":
        if not model or not os.getenv("OPENAI_API_KEY", "").strip():
            st.caption("Configure OPENAI_API_KEY and OPENAI_MODEL to enable external requests.")
            return name, None
        st.caption("External · Credentials configured")
    else:
        try:
            local = OllamaProvider(model)
            local.check()
        except ProviderError as exc:
            st.warning(str(exc))
            return name, None
        except ValueError:
            st.warning("Check local Ollama URL, model, timeout and context settings.")
            return name, None
        st.caption(f"Local · Model available · {local.context} token window")
    return name, model


@st.cache_data(max_entries=24, show_spinner=False, scope="session")
def examples(database: Path, run: Run, revision: tuple) -> list[str]:
    doc = load_retrieval_documents(database, [run])[0]
    text = " ".join(doc.original_text.lower().split())
    phrases = (
        "access control",
        "authentication",
        "security roles",
        "responsibilities",
        "account",
        "password",
        "identity",
        "confidential",
        "access",
        "security",
    )
    return [phrase for phrase in phrases if phrase in text][:3]


def evidence_search(
    database: Path, policies: tuple[StoredRun, ...], offline: bool, backend: str, model: str | None
) -> None:
    st.title("Evidence search")
    st.caption("Rank local policy passages and open their complete extracted source sections.")
    if not policies:
        st.info("Import an organizational policy in Documents to begin searching.")
        return
    query = st.text_input("Search query", placeholder="Search for a policy provision…", key="query")
    scope = st.selectbox(
        "Policy filter",
        (None, *policies),
        format_func=lambda row: label(row) if row else "All policy versions",
    )
    terms = examples(database, (scope or policies[0]).ids, database_stamp(database))
    if terms:
        with st.container(horizontal=True, vertical_alignment="center"):
            st.caption("Try a query", width="content")
            for term in terms:
                st.button(
                    term,
                    key=f"example-{term}",
                    on_click=st.session_state.update,
                    args=({"query": term},),
                )
    with st.expander("Advanced search settings"):
        left, right = st.columns([2, 1])
        mode = left.selectbox(
            "Retrieval mode",
            ("hybrid", *(m for m in HYBRID_MODES if m != "hybrid")),
            format_func=MODES.__getitem__,
        )
        limit = int(right.number_input("Top-k", min_value=1, max_value=50, value=5))

    runs = (scope.ids,) if scope else tuple(row.ids for row in policies)
    request = (database, runs, database_stamp(database), query, mode, limit, offline)
    if st.button("Search policies", type="primary"):
        st.session_state.pop("search_result", None)
        if not query.strip():
            st.warning("Enter a search query.")
        else:
            with st.spinner("Preparing the local index and ranking passages…"):
                hits, elapsed = search(database, runs, query, mode, limit, offline)
            st.session_state["search_result"] = request, hits, elapsed
    result = st.session_state.get("search_result")
    if result is None or result[0] != request:
        return
    _, hits, elapsed = result
    st.subheader("Ranked passages")
    st.caption(f"{len(hits)} results · {elapsed:.1f} ms ranking · index preparation excluded")
    if not hits:
        st.info("No matching passages surfaced. Try a different query or policy filter.")
        return
    docs = {}
    for rank, hit in enumerate(hits, 1):
        chunk = hit.chunk
        if chunk.version_id not in docs:
            row = next(p for p in policies if p.version_id == chunk.version_id)
            docs[chunk.version_id] = load_doc(database, row)
        with st.container(border=True):
            st.badge(f"Rank {rank} · {MODES[mode]}", color="blue")
            st.text(f"{chunk.source.title} · score {hit.score:.4f}")
            st.text(f"{chunk.source.publication_version} · {location(chunk.spans[0])}")
            st.text(chunk.text)
            st.link_button(
                "Publisher source", str(chunk.source.source_url), key=f"publisher-{rank}"
            )
            with st.expander(f"Source context for result {rank}"):
                st.text(f"{chunk.chunk_id} · version {chunk.version_id}")
                for span in chunk.spans:
                    source_context(docs[chunk.version_id], span)
    st.subheader("Grounded answer")
    st.caption(
        "Generating sends the query and selected passages to external OpenAI."
        if backend == "openai"
        else (
            "Groq transmits public benchmark excerpts externally through the benchmark runner."
            if backend == "groq"
            else "Generation uses local policy excerpts only."
        )
    )
    answer_request = request, tuple(hit.chunk.chunk_id for hit in hits), backend, model
    if st.button("Generate grounded answer", disabled=model is None):
        st.session_state.pop("answer_result", None)
        with st.spinner("Checking the answer against the selected evidence…"):
            answer = verified_answer(generate_grounded(query, hits, provider(backend, model)), docs)
        st.session_state["answer_result"] = answer_request, answer
    answer_result = st.session_state.get("answer_result")
    if answer_result and answer_result[0] == answer_request:
        answer = answer_result[1]
        if not answer.claims:
            st.info("The supplied evidence was insufficient for a grounded answer.")
        for i, claim in enumerate(answer.claims):
            citation = next(c for c in answer.citations if c.source_id == claim.source_id)
            st.text(claim.answer)
            st.text(f"{citation.source.title} · {location(citation.spans[0])}")
            if claim.answer != claim.excerpt:
                st.text(claim.excerpt)
            st.link_button("Claim source", str(citation.source.source_url), key=f"claim-{i}")


def show_finding(doc: DocumentVersion, finding: Finding) -> None:
    st.badge(
        "Reviewed" if finding.human_review == "REVIEWED" else "Automated finding",
        color={"SATISFIED": "green", "PARTIALLY_SATISFIED": "orange", "NOT_ADDRESSED": "red"}.get(
            finding.classification, "gray"
        ),
    )
    st.subheader(finding.classification.replace("_", " ").capitalize())
    if finding.human_review == "REVIEWED":
        st.caption("Human-confirmed attestation · Documented alignment only")
    else:
        st.caption("Human review pending · Verified quotations can still be irrelevant.")
    if finding.classification == ABSTAIN:
        st.warning("The available evidence could not support a reliable conclusion.")
    st.text(finding.rationale)
    for relation, heading in (
        ("SUPPORTS", "Supporting provisions"),
        ("CONTRADICTS", "Conflicting provisions"),
        ("EXPLICIT_GAP", "Proposed gaps"),
        ("IRRELEVANT", "Other passages"),
    ):
        if any(c.relation == relation for c in finding.citations):
            st.markdown(f"**{heading}**")
        for i, citation in enumerate(finding.citations, 1):
            if citation.relation != relation or citation in finding.citations[: i - 1]:
                continue
            st.text(
                f"{citation.source_id} · "
                f"{citation.relation.replace('_', ' ').capitalize()} · {location(citation.span)}"
            )
            st.text(citation.excerpt)
            with st.expander(f"Citation {i} · verified source context"):
                st.text(citation.chunk_id)
                source_context(doc, citation.span)
    if review := finding.automated_review:
        st.caption(f"Reported full-policy coverage · {len(review.reviewed_segments)} segments")
        for obligation in review.obligations:
            st.text(f"{obligation.status.capitalize()} · {obligation.obligation}")
        for blocker in review.blockers:
            st.text(f"Blocker · {blocker}")
    if review := finding.absence_review:
        st.text(f"Attested by {review.reviewed_by} on {review.reviewed_on}")
        st.caption(f"Attested coverage · {len(review.reviewed_segments)} segments")
    with st.expander("Finding provenance"):
        st.json(finding.model_dump(mode="json"))
    st.download_button(
        "Download finding",
        finding.model_dump_json(indent=2),
        file_name="assessment-finding.json",
        mime="application/json",
        on_click="ignore",
    )


def assessment(
    database: Path,
    sources: Path,
    policies: tuple[StoredRun, ...],
    offline: bool,
    backend: str,
    model: str | None,
):
    st.title("Policy assessment")
    st.caption("Assess documented alignment with a selected NIST CSF 2.0 outcome.")
    if not policies:
        st.info("Import an organizational policy in Documents to begin an assessment.")
        return
    outcomes = current_outcomes(sources, source_stamps(sources))
    left, right = st.columns([2, 1])
    row = left.selectbox("Policy version", policies, format_func=label)
    outcome = outcomes[right.selectbox("NIST outcome", tuple(outcomes))]
    requirement = outcome.requirement()
    doc = load_doc(database, row)
    with st.container(border=True):
        st.badge(f"NIST CSF 2.0 · {outcome.outcome_id}", color="blue")
        st.text(outcome.text)
        st.markdown(f"[Official wording · PDF page {pages(outcome.model_dump())}]({outcome.url})")
    mode = st.radio(
        "Review scope", ("Retrieved passages", "Complete stored policy"), horizontal=True
    )
    full = mode == "Complete stored policy"
    st.write(
        "Review all stored sections for coverage, conflicts and missing provisions."
        if full
        else "Check the highest-ranked passages. A search miss cannot establish absence."
    )
    payload = "the complete extracted policy" if full else "selected policy excerpts"
    st.caption(
        f"Running this assessment sends the outcome and {payload} to external OpenAI."
        if backend == "openai"
        else (
            "Groq external processing is restricted to the public benchmark."
            if backend == "groq"
            else f"Ollama processes the outcome and {payload} locally."
        )
    )
    if not model:
        st.info(
            "Automation unavailable. Check provider settings in the sidebar. "
            "Local human review remains available."
        )
    target = (database, row.ids, database_stamp(database), outcome.outcome_id)
    auto_request = target, mode, backend, model
    if st.button("Run automated assessment", type="primary", disabled=model is None):
        st.session_state.pop("finding", None)
        with st.spinner("Reviewing policy evidence…"):
            if full:
                finding = review_full_policy(requirement, doc, model, backend=backend)
            else:
                finding = assess_policy(
                    requirement,
                    doc,
                    lambda q: search(database, (row.ids,), q, "hybrid", 10, offline)[0],
                    provider(backend, model)
                    if backend == "ollama"
                    else lambda req, context: structured_assessor(
                        provider(backend, model), req, context
                    ),
                )
        st.session_state["finding"] = auto_request, finding
    saved = st.session_state.get("finding")
    if saved and saved[0] in (auto_request, target):
        show_finding(doc, saved[1])

    with st.expander("Human confirmation of document-wide absence"):
        st.write(
            "Review every segment of the selected policy in Documents, then supply an "
            "attributed attestation. Confirmation runs locally and emits a finding for download."
        )
        st.caption(f"Selected version has {len(doc.segments)} stored segments.")
        with st.form(f"attestation-{row.version_id}-{outcome.outcome_id}"):
            reviewer = st.text_input("Reviewer")
            reviewed_on = st.date_input("Review date", value=date.today())
            segment_ids = st.text_input("Reviewed segment IDs", placeholder="Comma-separated IDs")
            rationale = st.text_area("Review rationale")
            complete = st.checkbox(
                "I reviewed the full policy and resolved material conflicts and references."
            )
            submit = st.form_submit_button("Validate absence attestation")
        if submit and not complete:
            st.warning("Confirm complete review before recording an attestation.")
        elif submit:
            try:
                review = AbsenceReview(
                    requirement=requirement,
                    document_id=doc.document_id,
                    version_id=doc.version_id,
                    reviewed_segments=tuple(int(v.strip()) for v in segment_ids.split(",")),
                    reviewed_by=reviewer,
                    reviewed_on=reviewed_on,
                    rationale=rationale,
                    conclusion="ABSENT_AFTER_FULL_POLICY_REVIEW",
                )
                st.session_state["finding"] = target, confirm_absence(doc, review)
                st.rerun()
            except ValueError:
                st.error("Enter reviewer, rationale and each stored segment ID exactly once.")


def pages(outcome: dict) -> str:
    first, last = outcome["page"], outcome["last_page"]
    return str(first) if first == last else f"{first}–{last}"


def highlighted(old: str, new: str) -> tuple[str, str]:
    """Use the report's word alignment. The pinned outcomes have single spaces."""
    a, b = old.split(" "), new.split(" ")
    left, right = [], []
    for op, i, j, k, end in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        for words, parts, tag in ((a[i:j], left, "del"), (b[k:end], right, "ins")):
            if words:
                text = escape(" ".join(words))
                parts.append(text if op == "equal" else f"<{tag}>{text}</{tag}>")
    return " ".join(left), " ".join(right)


def outcome_panel(version: str, outcome: dict | None, body: str) -> None:
    with st.container(border=True):
        st.subheader(f"CSF {version}")
        if not outcome:
            st.caption("No counterpart recorded in this mapping.")
            return
        st.markdown(
            f"**{outcome['outcome_id']}**  ·  [NIST PDF, page {pages(outcome)}]({outcome['url']})"
        )
        st.html(f'<div class="wording">{body}</div>')


def change_impact(
    database: Path,
    sources: Path,
    policies: tuple[StoredRun, ...],
    offline: bool,
    backend: str,
    model: str | None,
):
    st.title("Change impact")

    revision = source_stamps(sources)
    base = comparison(sources, revision)
    stats = base["coverage"]
    st.caption(
        f"NIST CSF 1.1 → 2.0  /  Identity and access management  ·  "
        f"{stats['mapped_links']} official links · "
        f"{stats['old_outcomes']} previous outcomes · {stats['new_outcomes']} current outcomes"
    )
    changes = base["changes"]

    def change_name(index: int) -> str:
        item = changes[index]
        outcome = item["current"] or item["previous"][0]["outcome"]
        return f"{outcome['outcome_id']} · {', '.join(item['structure'])}"

    left, right = st.columns([2, 3])
    index = left.selectbox("Outcome transition", range(len(changes)), format_func=change_name)
    row = right.selectbox(
        "Policy for impact review",
        (None, *policies),
        format_func=lambda value: label(value) if value else "Framework comparison only",
    )
    reassess = bool(
        row
        and model
        and st.checkbox(
            "Also reassess changed outcomes with the complete policy",
            key=f"reassess-{backend}-{row.ids}",
            help="One full-policy request per eligible outcome.",
        )
    )
    if reassess:
        st.warning(
            "Running impact review sends the complete policy to external OpenAI "
            "for each eligible outcome."
            if backend == "openai"
            else "Multiple local Ollama reviews may take several minutes."
        )
    request = (
        database,
        row.ids if row else None,
        database_stamp(database),
        revision,
        offline,
        backend,
        model,
        reassess,
    )
    if row and st.button("Find potentially affected passages", type="primary"):
        st.session_state.pop("impact_report", None)
        with st.spinner("Searching the selected policy for each changed outcome…"):
            doc = load_doc(database, row)
            report = policy_impact(
                base,
                doc,
                lambda q: search(database, (row.ids,), q, "hybrid", 3, offline)[0],
                reassess=(lambda req: review_full_policy(req, doc, model, backend=backend))
                if reassess
                else None,
            )
        st.session_state["impact_report"] = request, report
    saved = st.session_state.get("impact_report")
    report = saved[1] if saved and saved[0] == request else base
    if row and report is base:
        st.info("Run impact review to add local policy passages to the framework comparison.")
    if "policy" in report:
        st.info("Retrieved passages are candidates for reassessment. Confirm relevance in context.")
    change = report["changes"][index]
    new = change["current"]
    with st.container(horizontal=True):
        for kind in change["structure"]:
            st.badge("Structure · " + kind.replace("_", " ").capitalize(), color="blue")
    for item in change["previous"] or [None]:
        old = item["outcome"] if item else None
        before, after = escape(old["text"] if old else ""), escape(new["text"] if new else "")
        if old and new:
            before, after = highlighted(old["text"], new["text"])
            if item["wording"] == "modified":
                st.caption(
                    "Modified wording   ·   Strikethrough marks removals   /   "
                    "Underline marks additions"
                )
            else:
                st.caption("Unchanged wording")
        previous, current = st.columns(2)
        with previous:
            outcome_panel("1.1", old, before)
        with current:
            outcome_panel("2.0", new, after)
    with st.container(key="action"):
        st.markdown("**Recommended reassessment**")
        st.write(change["reassessment_focus"])
        if action := change.get("action"):
            st.write(action)
        st.caption("A change in wording or structure alone does not establish a policy gap.")
    with st.expander("Official mapping provenance"):
        st.link_button("NIST OLIR crosswalk", NIST_SOURCES["transition"]["url"])
        for mapping in change["reference_rows"]:
            st.text(f"Relationships row {mapping['row']} · {mapping['disposition']}")
            if mapping["comment"]:
                st.text(mapping["comment"])
        for note in report["limitations"]:
            st.caption(note)

    if row and "policy" in report:
        st.subheader("Candidate evidence")
        candidates = change["candidate_evidence"]
        if not candidates:
            st.caption("No verified passage surfaced for this outcome.")
        doc = load_doc(database, row)
        for i, evidence in enumerate(candidates, 1):
            span = SourceSpan.model_validate(evidence["span"])
            with st.container(border=True):
                st.text(f"Candidate {i} · {location(span)}")
                st.text(evidence["excerpt"])
                with st.expander(f"Source context for candidate {i}"):
                    st.text(evidence["chunk_id"])
                    source_context(doc, span)
        if review := change.get("automated_reassessment"):
            show_finding(doc, Finding.model_validate(review))
    st.markdown("**Download report**")
    downloads = st.container(horizontal=True)
    downloads.download_button(
        "Download Markdown",
        markdown_report(report),
        file_name="change-impact.md",
        mime="text/markdown",
        on_click="ignore",
    )
    downloads.download_button(
        "Download JSON",
        json.dumps(report, indent=2, ensure_ascii=False),
        file_name="change-impact.json",
        mime="application/json",
        on_click="ignore",
    )


def main() -> None:
    st.set_page_config(page_title="RegIntel · Analyst workspace", layout="wide")
    database = Path(os.getenv("REGINTEL_UI_DATABASE", "data/processed/regintel.db")).resolve()
    sources = Path(os.getenv("REGINTEL_UI_NIST_SOURCES", "data/raw")).resolve()
    offline = os.getenv("REGINTEL_UI_DOWNLOAD_MODELS") != "1"
    st.html("""
    <style>
      .st-key-navigation button { justify-content:start; padding: .65rem .9rem; }
      .st-key-action { background:#e8f5f3; border-left:4px solid #08796f;
          padding:1rem 1.25rem; border-radius:8px; }
      .wording { color:#192f48; line-height:1.65; font-size:1.05rem; overflow-wrap:anywhere; }
      .wording del { color:#852b32; background:#fceced; }
      .wording ins { color:#005e52; background:#d6f4ec; }
    </style>""")
    with st.sidebar:
        st.markdown("## :material/shield: RegIntel")
        st.caption("COMPLIANCE WORKSPACE")
        section = st.session_state.get("section", SECTIONS[0])
        with st.container(key="navigation"):
            for name, icon in zip(
                SECTIONS, ("compare_arrows", "folder_open", "search", "fact_check"), strict=True
            ):
                st.button(
                    name,
                    icon=f":material/{icon}:",
                    width="stretch",
                    type="primary" if section == name else "tertiary",
                    on_click=st.session_state.update,
                    args=({"section": name},),
                )
        st.divider()
        backend, model = provider_panel()
        st.caption(
            "Retrieval models · local cache" if offline else "Retrieval models · downloads enabled"
        )
    try:
        rows = list_document_runs(database)
        policies = tuple(row for row in rows if row.source.kind == "organizational_policy")
        with st.container(width=1100):
            if section == "Documents":
                documents(database, rows)
            elif section == "Evidence search":
                evidence_search(database, policies, offline, backend, model)
            elif section == "Policy assessment":
                assessment(database, sources, policies, offline, backend, model)
            else:
                change_impact(database, sources, policies, offline, backend, model)
    except ProviderError as exc:
        st.error(
            str(exc)
            if backend == "ollama"
            else "OpenAI could not complete the request. Check the server configuration."
        )
    except sqlite3.Error:
        st.error("The local document store could not be opened. Check the configured database.")
    except (IngestionError, OSError, ValueError, RuntimeError):
        st.error(
            "RegIntel could not complete this action. Check the configured source files, "
            "cached model and input limits. Sparse search is available through BM25 or TF-IDF."
        )


if __name__ == "__main__":
    main()
