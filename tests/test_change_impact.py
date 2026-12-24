"""Synthetic regression cases plus opt-in pinned NIST integration checks."""

import os
from pathlib import Path

import pytest

from regintel import cli
from regintel.assessment import ABSTAIN, Finding
from regintel.change_impact import (
    Outcome,
    TransitionRow,
    compare,
    extract_outcomes,
    framework_report,
    policy_impact,
)
from regintel.ingestion.pipeline import ingest
from regintel.retrieval import SearchHit
from regintel.storage import IngestionStore


def outcome(version, key, text):
    return Outcome(
        framework_version=version,
        outcome_id=key,
        text=text,
        page=1,
        last_page=1,
        url="https://example.invalid/fixture#page=1",
    )


def test_framework_comparison():
    old = {
        k: outcome("1.1", k, text)
        for k, text in {
            "A": "Review access",
            "B": "Revoke access",
            "C": "Grant access",
            "D": "Log activity",
            "E": "Retired task",
            "F": "Unknown task",
        }.items()
    }
    new = {
        k: outcome("2.0", k, text)
        for k, text in {
            "X": "Review access",
            "Y": "Revoke and grant access",
            "Z": "Revoke access",
            "D": "Log activity",
            "N": "Verify identity",
            "U": "Unknown task",
        }.items()
    }
    pairs = [
        ("A", "X", "mapped"),
        ("B", "Y", "mapped"),
        ("C", "Y", "mapped"),
        ("B", "Z", "mapped"),
        ("D", "D", "mapped"),
        ("E", "", "removed"),
        ("", "N", "new"),
    ]
    changes = compare(
        old,
        new,
        [
            TransitionRow(old_id=o, new_id=n, disposition=d, row=i)
            for i, (o, n, d) in enumerate(pairs, 2)
        ],
    )
    current = {c["current"]["outcome_id"]: c for c in changes if c["current"]}
    assert current["X"]["structure"] == ["relocated"]
    assert current["X"]["previous"][0]["wording"] == "unchanged"
    assert current["Y"]["structure"] == ["merge", "split"]
    assert current["Y"]["previous"][0]["differences"] == [{"old": "", "new": "and grant"}]
    assert current["D"]["structure"] == ["same_identifier"]
    assert current["Z"]["structure"] == ["split"]
    assert current["N"]["structure"] == ["new"]
    assert current["U"]["structure"] == ["unresolved"]
    retired = {
        c["previous"][0]["outcome"]["outcome_id"]: c["structure"]
        for c in changes
        if not c["current"]
    }
    assert retired == {"E": ["removed"], "F": ["unresolved"]}
    with pytest.raises(ValueError, match="CSF 1.1"):
        compare(new, old, [])


def test_impact_citations_and_staleness(tmp_path, source):
    fixture = tmp_path / "fixture.txt"
    fixture.write_text("Review access to the service.", encoding="utf-8")
    with IngestionStore(tmp_path / "fixture.db") as store:
        run = ingest(fixture, source, store)
        doc = store.get_document(run.version_id, run.processing_id)
        (chunk,) = store.get_chunks(run.version_id, run.processing_id)
    chunk = chunk.model_copy(update={"processing_id": "embed_fixture"})
    old = outcome("1.1", "A", "Review access to the service.")
    new = outcome("2.0", "B", "Review access to the service and revoke unused rights.")
    report = {
        "changes": compare(
            {"A": old},
            {"B": new},
            [TransitionRow(old_id="A", new_id="B", row=2, disposition="mapped")],
        )
    }
    historical = Finding(
        requirement=old.requirement(),
        document_id=doc.document_id,
        version_id=doc.version_id,
        source=doc.source,
        classification=ABSTAIN,
        rationale="Synthetic fixture.",
        verification="NO_CITATIONS",
        citations=(),
    )
    (empty,) = policy_impact(report, doc, lambda _: [], [historical])["changes"]
    assert empty["impact"] == "POTENTIAL_REVIEW" and not empty["candidate_evidence"]
    assert empty["automated_reassessment"] is None
    assert len(empty["possibly_stale_assessments"]) == 1
    (filtered,) = policy_impact(
        report, doc, lambda _: [], [historical.model_copy(update={"version_id": "older"})]
    )["changes"]
    assert not filtered["possibly_stale_assessments"]

    (result,) = policy_impact(report, doc, lambda _: [SearchHit(chunk, 1)])["changes"]
    (quote,) = result["candidate_evidence"]
    assert quote["excerpt"] == fixture.read_text(encoding="utf-8")
    assert quote["authenticity"] == "VERIFIED" and "relation" not in quote
    with pytest.raises(ValueError, match="does not match"):
        fabricated = chunk.model_copy(update={"text": "Invented evidence"})
        policy_impact(report, doc, lambda _: [SearchHit(fabricated, 1)])
    with pytest.raises(ValueError, match="different policy version"):
        wrong = chunk.model_copy(update={"version_id": "older"})
        policy_impact(report, doc, lambda _: [SearchHit(wrong, 1)])
    with pytest.raises(ValueError, match="different outcome"):
        policy_impact(report, doc, lambda _: [], reassess=lambda _: historical)


def test_renumbering_does_not_trigger_reassessment(tmp_path, source):
    fixture = tmp_path / "fixture.txt"
    fixture.write_text("Review access.", encoding="utf-8")
    with IngestionStore(tmp_path / "fixture.db") as store:
        run = ingest(fixture, source, store)
        doc = store.get_document(run.version_id, run.processing_id)
    old, current = outcome("1.1", "Old", "Review access."), outcome("2.0", "New", "Review access.")
    report = {
        "changes": compare(
            {"Old": old},
            {"New": current},
            [TransitionRow(old_id="Old", new_id="New", row=2, disposition="mapped")],
        )
    }
    (change,) = policy_impact(
        report, doc, lambda _: [], reassess=lambda _: pytest.fail("Unchanged wording")
    )["changes"]
    assert "migration" in change["action"] and change["automated_reassessment"] is None


@pytest.mark.skipif(
    os.environ.get("REGINTEL_NIST_SOURCES") != "1",
    reason="Requires all three pinned public NIST sources",
)
def test_pinned_nist_sources_and_cli(tmp_path):
    folder = Path("data/raw")
    report = framework_report(folder)
    assert report["coverage"] == {
        "old_outcomes": 8,
        "new_outcomes": 7,
        "mapped_links": 11,
        "reference_rows": 12,
        "unresolved_entries": 0,
    }
    assert {r["row"] for c in report["changes"] for r in c["reference_rows"]} == {
        *range(100, 110),
        140,
        141,
    }
    change = next(c for c in report["changes"] if c["current"]["outcome_id"] == "PR.AA-04")
    assert change["structure"] == ["new"] and change["current"]["page"] == 24
    with pytest.raises(ValueError, match="cover does not match"):
        extract_outcomes((folder / "nist-csf-1.1.pdf").read_bytes(), "2.0")
    report_path = tmp_path / "report.md"
    assert (
        cli.main(
            [
                "change-impact",
                "--sources",
                str(folder),
                "--format",
                "markdown",
                "--output",
                str(report_path),
            ]
        )
        == 0
    )
    assert "[NIST Relationships rows 104]" in report_path.read_text(encoding="utf-8")
