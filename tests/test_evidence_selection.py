"""Controlled synthetic fixtures for local selection, never evaluation judgments."""

import pytest

from regintel import llm
from regintel.assessment import (
    ABSTAIN,
    Requirement,
    assess_policy,
    review_full_policy,
    verified_answer,
)
from regintel.ingestion.pipeline import ingest_bytes
from regintel.retrieval import SearchHit
from regintel.retrieval.grounded import generate_grounded
from regintel.storage import IngestionStore

REQ = Requirement(
    framework_version="2.0",
    outcome_id="PR.AA-03",
    text="Users, services, and hardware are authenticated",
)


@pytest.fixture
def sample(tmp_path, source):
    with IngestionStore(tmp_path / "fixture.db") as store:
        run = ingest_bytes(
            b"Users authenticate.\nServices authenticate.\nHardware is excluded.\n"
            b"Invoices are blue.",
            ".txt",
            source,
            store,
        )
        doc = store.get_document(run.version_id, run.processing_id)
        hits = [SearchHit(c, 1) for c in store.get_chunks(run.version_id, run.processing_id)]
    return doc, hits, llm.OllamaProvider("fixture")


def reply(data, schema, statuses=("SUPPORTED", "SUPPORTED", "GAP")):
    return schema(
        scope=data["scope"],
        obligations=[
            dict(
                id=f"O{i}",
                status=status,
                evidence_ids=[] if status in ("MISSING", "UNRESOLVED") else [f"E{i}"],
                reason="Fixture",
            )
            for i, status in enumerate(statuses, 1)
        ],
        **(
            dict(reviewed_segments=[0], blockers=[])
            if "reviewed_segments" in schema.model_fields
            else {}
        ),
    )


def test_selection_scope_and_exact_range(sample, monkeypatch):
    doc, hits, client = sample
    calls = []

    def respond(prompt, data, schema):
        assert data["requirement"] == REQ.model_dump()
        assert set(data["questions"]) == {"O1", "O2", "O3"}
        assert data["segments"]["0"]["E2"] == "Services authenticate."
        calls.append(reply(data, schema))
        return calls[0]

    monkeypatch.setattr(client, "structured", respond)
    result = assess_policy(REQ, doc, lambda _: hits, client)
    assert len(calls) == 1 and result.classification == ABSTAIN
    assert "Proposed shortfall" in result.rationale
    assert result.human_review == "UNREVIEWED"
    second = result.citations[1]
    assert second.source_id == "E2" and second.chunk_id == hits[0].chunk.chunk_id
    assert (
        second.excerpt
        == doc.original_text[second.span.start : second.span.end]
        == "Services authenticate."
    )
    assert assess_policy(REQ, doc, lambda _: hits, client).classification == ABSTAIN
    for field in ("version_id", "document_id"):
        wrong = doc.model_copy(update={field: "other"})
        assert assess_policy(REQ, wrong, lambda _: hits, client).verification == "REJECTED"
    assert len(calls) == 2


@pytest.mark.parametrize(
    "bad",
    ["duplicate", "missing", "extra", "foreign", "empty", "absence", "conflict", "unresolved"],
)
def test_invalid_or_unresolved(sample, monkeypatch, bad):
    doc, hits, client = sample

    def respond(prompt, data, schema):
        answer = reply(data, schema)
        decisions = answer.obligations
        if bad == "duplicate":
            decisions[1] = decisions[0]
        elif bad == "missing":
            decisions.pop()
        elif bad == "extra":
            decisions.append(decisions[0].model_copy(update={"id": "O4"}))
        elif bad == "foreign":
            decisions[0].evidence_ids[:] = ["E99"]
        elif bad == "empty":
            decisions[0].evidence_ids.clear()
        else:
            return reply(
                data,
                schema,
                (
                    "SUPPORTED",
                    "SUPPORTED",
                    {"absence": "MISSING", "conflict": "CONFLICT", "unresolved": "UNRESOLVED"}[bad],
                ),
            )
        return answer

    monkeypatch.setattr(client, "structured", respond)
    result = assess_policy(REQ, doc, lambda _: hits, client)
    assert result.classification == ABSTAIN
    if bad == "conflict":
        assert result.citations[-1].relation == "CONTRADICTS"


@pytest.mark.parametrize(
    "segments,blockers,expected",
    [([0], [], "NOT_ADDRESSED"), ([], [], ABSTAIN), ([0], ["external"], ABSTAIN)],
)
def test_complete_scope_required(sample, monkeypatch, segments, blockers, expected):
    doc, _, client = sample

    def respond(prompt, data, schema):
        return reply(data, schema, ("MISSING",) * 3).model_copy(
            update={"reviewed_segments": segments, "blockers": blockers}
        )

    monkeypatch.setattr(client, "structured", respond)
    monkeypatch.setattr(llm, "provider", lambda *args: client)
    result = review_full_policy(REQ, doc, client.model, backend="ollama")
    assert result.classification == expected and result.human_review == "UNREVIEWED"


def test_authenticity_does_not_determine_relevance(sample, monkeypatch):
    doc, hits, client = sample

    def respond(prompt, data, schema):
        return schema(scope=data["scope"], evidence_ids=["E4"])

    monkeypatch.setattr(client, "structured", respond)
    result = verified_answer(
        generate_grounded("Who authenticates?", hits, client), {doc.version_id: doc}
    )
    assert result.claims[0].excerpt == "Invoices are blue."
    assert result.citations[0].spans[0].start == doc.original_text.index("Invoices")
    monkeypatch.setattr(
        client,
        "structured",
        lambda p, d, s: s(scope="stale", evidence_ids=["E1"]),
    )
    assert generate_grounded("Who?", hits, client).status == ABSTAIN


def test_fail_closed(sample, monkeypatch):
    doc, hits, client = sample

    def fail(*args):
        raise llm.ProviderError("Fixture failure")

    monkeypatch.setattr(client, "structured", fail)
    assert assess_policy(REQ, doc, lambda _: hits, client).classification == ABSTAIN
    assert assess_policy(REQ, doc, lambda _: [], client).classification == ABSTAIN
    unknown = REQ.model_copy(update={"outcome_id": "unsupported"})
    assert "decomposition" in assess_policy(unknown, doc, lambda _: hits, client).rationale


def test_blanket_selection_and_unknown_id(sample, monkeypatch):
    _, hits, client = sample
    hits.append(SearchHit(hits[0].chunk.model_copy(update={"chunk_id": "another"}), 1))
    for all_ids in (True, False):

        def respond(prompt, data, schema, all_ids=all_ids):
            return schema(
                scope=data["scope"], evidence_ids=list(data["evidence"]) if all_ids else ["E_6"]
            )

        monkeypatch.setattr(client, "structured", respond)
        assert generate_grounded("Question", hits, client).status == ABSTAIN


def test_success_and_unsupported_absence(sample, monkeypatch):
    doc, hits, client = sample
    # This tests mechanical sufficiency only. Even an authentic contrary line
    # can be misrepresented as supporting by a model.
    monkeypatch.setattr(client, "structured", lambda p, d, s: reply(d, s, ("SUPPORTED",) * 3))
    assert assess_policy(REQ, doc, lambda _: hits, client).classification == "SATISFIED"
    monkeypatch.setattr(llm, "provider", lambda *_: client)
    monkeypatch.setattr(client, "structured", lambda p, d, s: reply(d, s, ("GAP",) * 3))
    assert review_full_policy(REQ, doc, client.model, backend="ollama").classification == ABSTAIN


def test_partial_requires_established_shortfall(sample, monkeypatch):
    doc, _, client = sample
    monkeypatch.setattr(llm, "provider", lambda *_: client)
    monkeypatch.setattr(client, "structured", lambda p, d, s: reply(d, s))
    result = review_full_policy(REQ, doc, client.model, backend="ollama")
    assert result.classification == "PARTIALLY_SATISFIED"
    assert result.automated_review.reviewed_segments == (0,)
    assert result.human_review == "UNREVIEWED"
