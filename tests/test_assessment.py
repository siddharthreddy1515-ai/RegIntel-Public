"""Controlled synthetic policy and provider responses, exclusively for wiring verification."""

import io
import json

import numpy as np
import pytest
from pydantic import ValidationError

from regintel import cli
from regintel.assessment import (
    ABSTAIN,
    AssessmentDraft,
    Finding,
    PassageJudgment,
    Requirement,
    assess_policy,
)
from regintel.assessment_evaluation import evaluate_assessments
from regintel.ingestion.pipeline import ingest
from regintel.retrieval import SearchHit
from regintel.retrieval.annotations import PolicySnapshot, RequirementCase, RequirementReview
from regintel.retrieval.dense import DenseIndex
from regintel.retrieval.embeddings import MODELS
from regintel.storage import IngestionStore

REQ = Requirement(
    framework_version="fixture-v1",
    outcome_id="fixture-01",
    text="Review accounts and revoke access.",
)
SUPPORT = "Review accounts and revoke access."
CONTRARY = "Administrators must skip account reviews."
IRRELEVANT = "Invoices are blue."


@pytest.fixture
def policy(tmp_path, source):
    path = tmp_path / "fixture.txt"
    path.write_text(f"Fixture   introduction. {SUPPORT} {CONTRARY} {IRRELEVANT}")
    with IngestionStore(tmp_path / "store.db") as store:
        run = ingest(path, source, store)
        doc = store.get_document(run.version_id, run.processing_id)
        (chunk,) = store.get_chunks(run.version_id, run.processing_id)
    return doc, chunk, run


def draft(label, passages):
    return AssessmentDraft(
        classification=label,
        rationale="Controlled assessment.",
        passages=[PassageJudgment(source_id="S1", excerpt=q, relation=r) for q, r in passages],
    )


@pytest.mark.parametrize(
    "proposal,passages,expected",
    [
        ("SATISFIED", [(SUPPORT, "SUPPORTS")], "SATISFIED"),
        ("PARTIALLY_SATISFIED", [("Review accounts", "SUPPORTS")], "PARTIALLY_SATISFIED"),
        ("NOT_ADDRESSED", [(CONTRARY, "CONTRADICTS")], ABSTAIN),
        ("NOT_ADDRESSED", [], ABSTAIN),
        ("SATISFIED", [(IRRELEVANT, "IRRELEVANT")], ABSTAIN),
        ("SATISFIED", [(SUPPORT, "SUPPORTS"), (CONTRARY, "CONTRADICTS")], ABSTAIN),
        (ABSTAIN, [(IRRELEVANT, "IRRELEVANT")], ABSTAIN),
    ],
)
def test_assessment_decisions(policy, proposal, passages, expected):
    doc, chunk, _ = policy
    finding = assess_policy(
        REQ, doc, lambda _: [SearchHit(chunk, 1)], lambda *_: draft(proposal, passages)
    )
    assert Finding.model_validate_json(finding.model_dump_json()) == finding
    assert finding.classification == expected and finding.human_review == "UNREVIEWED"
    assert finding.source == doc.source and finding.version_id == doc.version_id
    assert [(c.excerpt, c.relation) for c in finding.citations] == passages
    for citation in finding.citations:
        span = citation.span
        assert citation.authenticity == "VERIFIED" and span.section == chunk.spans[0].section
        assert doc.segments[0].normalized_text[span.start : span.end] == citation.excerpt


@pytest.mark.parametrize("quote", ["invented", "Fixture introduction."])
def test_rejects_fabrications_and_normalization_only_matches(policy, quote):
    doc, chunk, _ = policy
    result = assess_policy(
        REQ,
        doc,
        lambda _: [SearchHit(chunk, 1)],
        lambda *_: draft("SATISFIED", [(quote, "SUPPORTS")]),
    )
    assert (result.classification, result.verification, result.citations) == (
        ABSTAIN,
        "REJECTED",
        (),
    )


def test_fails_closed_on_search_and_wrong_version(policy):
    doc, chunk, _ = policy

    def failed(_):
        raise RuntimeError("fixture retrieval failure")

    for search in (
        failed,
        lambda _: [],
        lambda _: [SearchHit(chunk.model_copy(update={"version_id": "foreign"}), 1)],
    ):
        finding = assess_policy(REQ, doc, search, lambda *_: pytest.fail("Provider called"))
        assert finding.classification == ABSTAIN and finding.rationale


def test_assessment_cli_with_structured_provider(policy, tmp_path, monkeypatch, capsys):
    doc, chunk, run = policy
    model = MODELS["minilm-l6"]
    index = tmp_path / "fixture.npz"
    DenseIndex(
        model,
        (chunk.model_copy(update={"processing_id": "embed_fixture"}),),
        np.ones((1, model.dimension)),
    ).save(index)
    requirement = tmp_path / "requirement.json"
    requirement.write_text(REQ.model_dump_json())
    args = [
        "assess",
        str(requirement),
        str(index),
        "--mode",
        "bm25",
        "--run",
        run.version_id,
        run.processing_id,
        "--database",
        str(tmp_path / "store.db"),
        "--llm-model",
        "fixture",
    ]
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-test")

    def response(request, *, timeout):
        body = json.loads(request.data)
        assert body["text"]["format"]["schema"] == AssessmentDraft.model_json_schema()
        payload = json.loads(body["input"])
        assert payload["requirement"] == REQ.model_dump() and len(payload["evidence"]) == 1
        message = {
            "type": "output_text",
            "text": draft("SATISFIED", [(SUPPORT, "SUPPORTS")]).model_dump_json(),
        }
        return io.BytesIO(
            json.dumps(
                {"status": "completed", "output": [{"type": "message", "content": [message]}]}
            ).encode()
        )

    monkeypatch.setattr("regintel.retrieval.grounded.urlopen", response)
    assert cli.main(args) == 0
    finding = Finding.model_validate_json(capsys.readouterr().out)
    assert finding.classification == "SATISFIED" and finding.document_id == doc.document_id
    monkeypatch.delenv("OPENAI_API_KEY")
    assert cli.main(args) == 1 and "ProviderError" in capsys.readouterr().err


def test_schema_rejects_blank_outcome_or_unknown_classification():
    with pytest.raises(ValidationError):
        Requirement(framework_version="fixture", outcome_id="fixture", text=" ")
    with pytest.raises(ValidationError):
        draft("COMPLIANT", [])


def test_split_metrics_ignore_unreviewed_and_require_complete_predictions(policy):
    # In-memory arithmetic fixture. No annotation file is written.
    doc, chunk, _ = policy
    result = assess_policy(
        REQ,
        doc,
        lambda _: [SearchHit(chunk, 1)],
        lambda *_: draft("SATISFIED", [(SUPPORT, "SUPPORTS")]),
    )
    target = PolicySnapshot(
        key="fixture",
        split="development",
        source=doc.source,
        document_id=doc.document_id,
        version_id=doc.version_id,
        snapshot="fixture.html",
        sha256=doc.content_sha256,
        bytes=1,
    )
    documents = [target]
    cases = [
        RequirementCase(
            case_id=f"fixture-{i}",
            document_key=target.key,
            framework_version="2.0",
            outcome_id=f"PR.AA-0{i}",
            framework_page=24,
            judgment=None,
        )
        for i in (1, 2, 3, 4)
    ]
    empty = evaluate_assessments(documents, cases, [], target.split)
    assert empty["reviewed"] == 0 and empty["coverage"] is None and empty["accuracy"] is None
    predictions = []
    for i, (actual, predicted) in enumerate(
        [("SATISFIED", "SATISFIED"), ("SATISFIED", ABSTAIN), (ABSTAIN, "SATISFIED")]
    ):
        cases[i] = cases[i].model_copy(
            update={
                "judgment": RequirementReview(
                    reviewed_by="Synthetic fixture",
                    reviewed_on="2026-12-09",
                    rationale="Arithmetic test",
                    label=actual,
                    evidence=[dict(chunk_id=chunk.chunk_id, normalized_excerpt=SUPPORT)],
                )
            }
        )
        predictions.append(
            result.model_copy(
                update={
                    "requirement": REQ.model_copy(
                        update={"framework_version": "2.0", "outcome_id": cases[i].outcome_id}
                    ),
                    "version_id": target.version_id,
                    "document_id": target.document_id,
                    "classification": predicted,
                }
            )
        )
    metrics = evaluate_assessments(documents, cases, predictions, target.split)
    assert metrics["accuracy"] == metrics["false_assessment_rate"] == 1 / 3
    assert metrics["coverage"] == 2 / 3 and metrics["selective_accuracy"] == 0.5
    assert metrics["macro_f1"] == 0.5 and metrics["unlabelled"] == 1
    with pytest.raises(ValueError, match="Missing"):
        evaluate_assessments(documents, cases, predictions[:-1], target.split)
    with pytest.raises(ValueError, match="Duplicate"):
        evaluate_assessments(documents, cases, predictions * 2, target.split)


def test_rejects_false_locator_and_unknown_source(policy):
    doc, chunk, _ = policy
    span = chunk.spans[0].model_copy(update={"section": "wrong section"})
    for hit, source_id in [(chunk, "unknown"), (chunk.model_copy(update={"spans": (span,)}), "S1")]:
        response = AssessmentDraft(
            classification="SATISFIED",
            rationale="Fixture",
            passages=[PassageJudgment(source_id=source_id, excerpt=SUPPORT, relation="SUPPORTS")],
        )
        finding = assess_policy(
            REQ, doc, lambda _, hit=hit: [SearchHit(hit, 1)], lambda *_, response=response: response
        )
        assert finding.verification == "REJECTED" and not finding.citations


def test_grounded_original_verification(policy):
    from regintel.assessment import verified_answer
    from regintel.retrieval.grounded import Claim, Draft, generate_grounded

    doc, chunk, _ = policy
    for excerpt, expected in [(SUPPORT, "ANSWERED"), ("Fixture introduction.", ABSTAIN)]:
        draft = Draft(
            insufficient_evidence=False,
            claims=[Claim(answer="Fixture", source_id="S1", excerpt=excerpt)],
        )
        result = generate_grounded("fixture", [SearchHit(chunk, 1)], lambda *_, draft=draft: draft)
        assert result.status == "ANSWERED"
        assert verified_answer(result, {doc.version_id: doc}).status == expected
        assert verified_answer(result, {}).status == ABSTAIN


@pytest.mark.parametrize("mode", ["bm25", "tfidf", "dense", "hybrid", "reranked"])
def test_assessment_scope_precedes_top_one(policy, mode):
    from test_dense_retrieval import MODEL, StubEncoder

    from regintel.retrieval.hybrid import HybridRetriever, MetadataFilter

    doc, chunk, _ = policy
    other, old = [
        chunk.model_copy(update={"chunk_id": field, field: "excluded", "text": REQ.text})
        for field in ("document_id", "version_id")
    ]
    index = DenseIndex(MODEL, (other, old, chunk), [[1, 1], [1, 1], [-1, 0]])
    seen = []

    def rerank(query, texts):
        seen.extend(texts)
        return [1] * len(texts)

    scoped = HybridRetriever(
        index,
        StubEncoder(MODEL),
        rerank,
        filters=MetadataFilter(document_id=doc.document_id, version_id=doc.version_id),
    )

    def search(query):
        hits = scoped.search(query, mode, limit=1, candidates=1)
        assert [h.chunk for h in hits] == [chunk]
        return hits

    result = assess_policy(REQ, doc, search, lambda *_: draft("SATISFIED", [(SUPPORT, "SUPPORTS")]))
    assert result.classification == "SATISFIED"
    assert seen == ([chunk.text] if mode == "reranked" else [])
    for excluded in (other, old):
        rejected = assess_policy(
            REQ, doc, lambda _, c=excluded: [SearchHit(c, 1)], lambda *_: pytest.fail()
        )
        assert rejected.classification == ABSTAIN and rejected.verification == "REJECTED"
