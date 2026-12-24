from datetime import date
from pathlib import Path

import pytest
from pydantic import TypeAdapter, ValidationError

from regintel.ingestion.models import Chunk, SourceSpan
from regintel.retrieval import SearchHit
from regintel.retrieval.annotations import (
    Corpus,
    RequirementCase,
    RequirementReview,
    RetrievalCase,
    RetrievalReview,
    validate_document_reviews,
)
from regintel.retrieval.evaluation import QueryCase, evaluate_modes

FILES = Path("evaluation/iam")


@pytest.fixture
def corpus():
    return Corpus.model_validate_json((FILES / "corpus.json").read_bytes())


@pytest.fixture
def chunk(source, corpus):
    policy = corpus.documents[0]
    text = "SYNTHETIC test-only account evidence"
    return Chunk(
        chunk_id="fixture",
        document_id=policy.document_id,
        version_id=policy.version_id,
        processing_id="fixture",
        ordinal=0,
        text=text,
        token_count=4,
        source=source,
        spans=(SourceSpan(segment_index=0, start=0, end=len(text), section="Synthetic"),),
    )


@pytest.mark.skipif(
    not all((FILES / name).is_file() for name in ("retrieval.json", "requirement_policy.json")),
    reason="requires the private archived annotation pack",
)
def test_frozen_corpus_and_starter_cases(corpus):
    retrieval = TypeAdapter(list[RetrievalCase]).validate_json(
        (FILES / "retrieval.json").read_bytes()
    )
    requirements = TypeAdapter(list[RequirementCase]).validate_json(
        (FILES / "requirement_policy.json").read_bytes(),
    )
    assert [
        sum(p.split == split for p in corpus.documents)
        for split in ("development", "validation", "test")
    ] == [2, 1, 2]
    assert len(retrieval) == len(requirements) == 25
    assert all(row.judgment is None for row in [*retrieval, *requirements])
    assert {p.key for p in corpus.documents} == {r.document_key for r in retrieval}
    assert {p.key for p in corpus.documents} == {r.document_key for r in requirements}
    invalid = corpus.model_dump()
    invalid["documents"] = (*invalid["documents"], invalid["documents"][0])
    with pytest.raises(ValidationError, match="appears more than once"):
        Corpus.model_validate(invalid)


def test_review_export_and_evidence_scope(corpus, chunk):
    policy = corpus.documents[0]
    details = dict(
        reviewed_by="Synthetic test reviewer",
        reviewed_on=date(2026, 12, 9),
        rationale="Synthetic test rationale",
    )
    empty = RetrievalCase(
        case_id="no-match",
        document_key=policy.key,
        query="Fixture?",
        judgment=RetrievalReview(relevant_chunk_ids=(), **details),
    )
    pending = RetrievalCase(
        case_id="pending", document_key=policy.key, query="Other?", judgment=None
    )
    requirement = RequirementCase(
        case_id="req",
        document_key=policy.key,
        framework_version="2.0",
        outcome_id="PR.AA-01",
        framework_page=24,
        judgment=RequirementReview(
            label="PARTIALLY_SATISFIED",
            evidence=[
                {
                    "chunk_id": chunk.chunk_id,
                    "normalized_excerpt": "test-only account",
                }
            ],
            **details,
        ),
    )
    result = validate_document_reviews(policy, (chunk,), [empty, pending], [requirement])
    assert len(result) == 1 and result[0]["relevant_chunk_ids"] == ()
    bad = empty.model_copy(
        update={
            "judgment": RetrievalReview(relevant_chunk_ids=("different-document",), **details),
        }
    )
    with pytest.raises(ValueError, match="outside the document"):
        validate_document_reviews(policy, (chunk,), [bad], [])
    with pytest.raises(ValueError, match="invalid policy evidence"):
        validate_document_reviews(
            policy, (chunk.model_copy(update={"text": "Different"}),), [], [requirement]
        )
    with pytest.raises(ValidationError, match="require policy evidence"):
        RequirementReview(label="SATISFIED", evidence=[], **details)
    with pytest.raises(ValidationError, match="full policy review"):
        RequirementReview(label="NOT_ADDRESSED", evidence=[], **details)
    wrong_version = requirement.judgment.model_copy(
        update={"full_policy_review_version_id": "different-version"}
    )
    with pytest.raises(ValueError, match="different policy version"):
        validate_document_reviews(
            policy, (chunk,), [], [requirement.model_copy(update={"judgment": wrong_version})]
        )


def test_no_match_is_reported_separately_from_rank_metrics(chunk):
    def search(query, limit):
        return [] if query == "empty" else [SearchHit(chunk, 1.0)]

    label = "Synthetic test reviewer"
    answerable = QueryCase(query="has evidence", relevant_chunk_ids={"fixture"}, reviewed_by=label)
    no_match = [
        QueryCase(query=query, relevant_chunk_ids=set(), reviewed_by=label)
        for query in ("empty", "irrelevant hit")
    ]
    pending = QueryCase(query="unreviewed")
    args = (frozenset({"fixture"}),)
    report = evaluate_modes(
        *args, [answerable, *no_match, pending], {"fixture": search}, k=1, repetitions=1
    )
    assert report["answerable_queries"] == 1
    assert report["no_match_queries"] == 2
    assert report["unreviewed_queries"] == 1
    method = report["methods"]["fixture"]
    assert set(method["quality"].values()) == {1.0}
    assert method["no_match"] == {"queries": 2, "returned_any_at_k": 1, "empty_at_k_rate": 0.5}
    only_no_match = evaluate_modes(*args, no_match, {"fixture": search}, k=1, repetitions=1)
    assert only_no_match["methods"]["fixture"]["quality"] is None
    assert only_no_match["quality_blocker"] == "No reviewed answerable queries"


@pytest.mark.parametrize(
    ("ids", "k", "error"),
    [
        (["fixture", "fixture"], 2, "Duplicate"),
        (["foreign"], 2, "outside"),
        (["fixture", "second"], 1, "cutoff"),
    ],
)
@pytest.mark.parametrize("bad_call", [0, 1, 2])
def test_ranking_contract_on_every_call(chunk, ids, k, error, bad_call):
    invalid = [SearchHit(chunk.model_copy(update={"chunk_id": i}), 1) for i in ids]
    calls = iter([invalid if i == bad_call else [] for i in range(3)])
    with pytest.raises(ValueError, match=error):
        evaluate_modes(
            frozenset({"fixture", "second"}),
            [QueryCase(query="pending")],
            {"test": lambda *_: next(calls)},
            k=k,
            repetitions=2,
        )


def test_duplicate_replay_key_preserves_first_result(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from benchmark_development import record_ranking

    replay = {}
    record_ranking(replay, "same wording", ["first"])
    with pytest.raises(ValueError, match="Duplicate query"):
        record_ranking(replay, "same wording", ["second"])
    assert replay == {"same wording": ["first"]}
