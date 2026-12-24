"""Controlled synthetic policies and provider replies for full-policy workflow tests."""

import io
import json
from pathlib import Path

import pytest

from regintel import cli
from regintel.assessment import (
    ABSTAIN,
    AbsenceReview,
    Finding,
    FullPolicyDraft,
    Requirement,
    assess_policy,
    confirm_absence,
    review_full_policy,
)
from regintel.ingestion.pipeline import ingest
from regintel.retrieval.grounded import ProviderError
from regintel.storage import IngestionStore

REQUIREMENT = Requirement(
    framework_version="fixture", outcome_id="fixture", text="Review accounts and revoke access."
)
QUOTE = "Administrators must review accounts."
CONTRARY = "Administrators must skip account reviews."


@pytest.fixture
def policy(tmp_path, source, request):
    raw = tmp_path / "policy.html"
    exception = CONTRARY if getattr(request, "param", False) else "Exceptions require approval."
    raw.write_text(
        f"<main><h1>Fixture</h1><p>Invoices are blue.</p>"
        f"<h2>Accounts</h2><p>{QUOTE}</p>"
        f"<h2>Exception</h2><p>{exception}</p></main>",
        encoding="utf-8",
    )
    database = tmp_path / "fixture.db"
    with IngestionStore(database) as store:
        run = ingest(raw, source, store)
        doc = store.get_document(run.version_id, run.processing_id)
    return doc, database, run


def review(payload, *, status="MISSING", quotes=(), blockers=(), reviewed=None):
    policy = payload["policy"]
    return FullPolicyDraft.model_validate(
        {
            "reviewed_segments": [s["segment_index"] for s in policy]
            if reviewed is None
            else reviewed,
            "obligations": [
                {
                    "obligation": "Account review",
                    "status": status,
                    "passages": [
                        {
                            "excerpt": quote,
                            "relation": relation,
                            "source_id": next(
                                (s["source_id"] for s in policy if quote in s["text"]), "S1"
                            ),
                        }
                        for quote, relation in quotes
                    ],
                },
                {"obligation": "Access revocation", "status": "MISSING", "passages": []},
            ],
            "blockers": list(blockers),
            "rationale": "Controlled reply for workflow testing.",
        }
    )


def test_evidence_outside_retrieval(policy):
    doc, _, _ = policy
    retrieval = assess_policy(REQUIREMENT, doc, lambda _: [], lambda *_: pytest.fail("provider"))
    assert retrieval.classification == ABSTAIN and retrieval.automated_review is None

    def reply(payload):
        assert [s["text"] for s in payload["policy"]] == [s.normalized_text for s in doc.segments]
        return review(payload, status="SUPPORTED", quotes=[(QUOTE, "SUPPORTS")])

    finding = review_full_policy(REQUIREMENT, doc, "fixture", provider=reply)
    assert finding.classification == "PARTIALLY_SATISFIED"
    assert finding.citations[0].excerpt == QUOTE
    assert finding.automated_review.reviewed_segments == tuple(range(len(doc.segments)))


def test_document_wide_absence(policy):
    doc, _, _ = policy
    target = REQUIREMENT.model_copy(update={"text": "Require encryption and monitor exports."})

    def reply(payload):
        draft = review(payload)
        return draft.model_copy(
            update={
                "obligations": tuple(
                    o.model_copy(update={"obligation": name})
                    for o, name in zip(
                        draft.obligations, ("Encryption", "Export monitoring"), strict=True
                    )
                )
            }
        )

    finding = review_full_policy(target, doc, "fixture", provider=reply)
    assert finding.classification == "NOT_ADDRESSED" and not finding.citations
    assert finding.human_review == "UNREVIEWED" and finding.absence_review is None
    assert Finding.model_validate_json(finding.model_dump_json()) == finding


@pytest.mark.parametrize(
    ("kwargs", "verification"),
    [
        ({"blockers": ["Required procedure unavailable."]}, "NO_CITATIONS"),
        ({"status": "UNRESOLVED"}, "NO_CITATIONS"),
        ({"reviewed": [0]}, "REJECTED"),
        ({"status": "SUPPORTED", "quotes": [("Invented clause.", "SUPPORTS")]}, "REJECTED"),
        ({"status": "SUPPORTED"}, "NO_CITATIONS"),
    ],
)
def test_uncertain_full_reviews_abstain(policy, kwargs, verification):
    doc, _, _ = policy
    result = review_full_policy(REQUIREMENT, doc, "fixture", provider=lambda p: review(p, **kwargs))
    assert result.classification == ABSTAIN and result.verification == verification


@pytest.mark.parametrize("policy", [True], indirect=True)
def test_conflicting_full_review_preserves_both_citations(policy):
    quotes = [(QUOTE, "SUPPORTS"), (CONTRARY, "CONTRADICTS")]
    result = review_full_policy(
        REQUIREMENT,
        policy[0],
        "fixture",
        provider=lambda p: review(p, status="SUPPORTED", quotes=quotes),
    )
    assert result.classification == ABSTAIN
    assert [(c.excerpt, c.relation) for c in result.citations] == quotes


def test_unavailable_or_oversized_policy(policy, monkeypatch):
    doc, _, _ = policy

    def never(_):
        pytest.fail("invalid or oversized policy reached provider")

    incomplete = doc.model_copy(update={"segments": doc.segments[:-1]})
    result = review_full_policy(REQUIREMENT, incomplete, "fixture", provider=never)
    assert result.classification == ABSTAIN and "coverage" in result.rationale
    monkeypatch.setattr("regintel.assessment.CONTEXT_CHARACTERS", 1)
    result = review_full_policy(REQUIREMENT, doc, "fixture", provider=never)
    assert result.classification == ABSTAIN and "budget" in result.rationale


def test_provider_failure(policy):
    def rejected(_):
        raise ProviderError("Context length rejected by provider")

    result = review_full_policy(REQUIREMENT, policy[0], "fixture", provider=rejected)
    assert result.classification == ABSTAIN and "provider failed" in result.rationale


def test_attributed_absence_requires_exact_version_and_segments(policy, tmp_path, capsys):
    doc, database, run = policy
    review = AbsenceReview(
        requirement=REQUIREMENT.model_copy(update={"text": "Require encryption."}),
        document_id=doc.document_id,
        version_id=doc.version_id,
        reviewed_segments=tuple(s.index for s in doc.segments),
        reviewed_by="Synthetic test reviewer",
        reviewed_on="2026-12-09",
        rationale="Complete fixture review found no encryption rule.",
        conclusion="ABSENT_AFTER_FULL_POLICY_REVIEW",
    )
    finding = confirm_absence(doc, review)
    assert finding.classification == "NOT_ADDRESSED" and finding.absence_review == review
    assert finding.human_review == "REVIEWED" and finding.automated_review is None
    path = tmp_path / "attestation.json"
    path.write_text(review.model_dump_json(), encoding="utf-8")
    assert (
        cli.main(
            [
                "confirm-absence",
                str(path),
                "--database",
                str(database),
                "--run",
                run.version_id,
                run.processing_id,
            ]
        )
        == 0
    )
    assert Finding.model_validate_json(capsys.readouterr().out) == finding
    for update in (
        {"version_id": "other"},
        {"reviewed_segments": ()},
        {"reviewed_segments": (*review.reviewed_segments, 0)},
    ):
        with pytest.raises(ValueError, match="Full-policy"):
            confirm_absence(doc, review.model_copy(update=update))


def test_full_policy_cli(policy, tmp_path, monkeypatch, capsys):
    _, database, run = policy
    path = Path(tmp_path / "requirement.json")
    path.write_text(REQUIREMENT.model_dump_json(), encoding="utf-8")
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-test")

    def response(request, *, timeout):
        body = json.loads(request.data)
        assert body["truncation"] == "disabled"
        result = review(json.loads(body["input"]), blockers=["Controlled integration response."])
        return io.BytesIO(
            json.dumps(
                {
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "content": [{"type": "output_text", "text": result.model_dump_json()}],
                        }
                    ],
                }
            ).encode()
        )

    monkeypatch.setattr("regintel.retrieval.grounded.urlopen", response)
    assert (
        cli.main(
            [
                "assess",
                str(path),
                "--full-policy",
                "--database",
                str(database),
                "--run",
                run.version_id,
                run.processing_id,
                "--llm-model",
                "fixture",
            ]
        )
        == 0
    )
    result = Finding.model_validate_json(capsys.readouterr().out)
    assert result.version_id == run.version_id and result.automated_review.model == "fixture"
    assert result.classification == ABSTAIN
