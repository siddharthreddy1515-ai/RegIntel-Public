"""The only policy material used here is the two pinned development captures."""

import os
import re
from pathlib import Path
from unittest.mock import Mock

import pytest

from regintel.ingestion.models import ProcessingLimits
from regintel.ingestion.pipeline import parse_isolated
from regintel.retrieval.annotations import Corpus
from regintel.retrieval.dense import DenseIndex
from regintel.retrieval.hybrid import HybridRetriever


@pytest.fixture
def calibration(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import prepare_assessment_review

    return prepare_assessment_review


def test_no_search_results_cannot_produce_a_decision(calibration):
    retriever = Mock(spec=HybridRetriever)
    retriever.search.return_value = []
    with pytest.raises(ValueError, match="Empty search"):
        calibration.search_index(retriever, ("proofing",), "C")


def test_preserve_edited_sheet(calibration, tmp_path, monkeypatch):
    monkeypatch.setattr(calibration, "FOLDER", tmp_path)
    monkeypatch.setattr(calibration, "worksheet", lambda: calibration.INTRO)
    calibration.main()
    output = tmp_path / "assessment-calibration.md"
    assert output.read_text(encoding="utf-8") == calibration.INTRO
    calibration.main()
    output.write_text(calibration.INTRO + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Preserve your edits"):
        calibration.main()
    assert output.read_text(encoding="utf-8") == calibration.INTRO + "\n"


prepared = pytest.mark.skipif(
    os.environ.get("REGINTEL_CALIBRATION") != "1",
    reason="Requires prepared development sources, L6 cache and indexes",
)


@prepared
def test_reject_missing_reordered_or_wrong_original(calibration):
    corpus = Corpus.model_validate_json((calibration.TRACKED / "corpus.json").read_bytes())
    policy = next(p for p in corpus.documents if p.key == "cmu-information-security")
    raw = calibration.check_file(policy, calibration.RAW)
    segments = parse_isolated(raw.read_bytes(), "text/html", ProcessingLimits())
    chunks = DenseIndex.load(calibration.FOLDER / f"{policy.key}.npz").chunks
    with pytest.raises(ValueError, match="Incomplete"):
        calibration.verified_passages(policy, chunks[:-1], segments, "C")
    with pytest.raises(ValueError, match="span mismatch"):
        calibration.verified_passages(policy, chunks[::-1], segments, "C")
    wrong = segments[0].model_copy(update={"original_text": segments[1].original_text})
    with pytest.raises(ValueError, match="Unverified source line"):
        calibration.verified_passages(policy, chunks, (wrong, *segments[1:]), "C")


@prepared
def test_csf_outcomes_on_pinned_pdf(calibration):
    corpus = Corpus.model_validate_json((calibration.TRACKED / "corpus.json").read_bytes())
    _, cases = calibration.read_cases(
        calibration.FOLDER,
        {p.key for p in corpus.documents if p.split == "development"},
        "development",
    )
    targets = {
        "PR.AA-01": (
            24,
            "Identities and credentials for authorized users, services, and "
            "hardware are managed by the organization",
        ),
        "PR.AA-02": (
            24,
            "Identities are proofed and bound to credentials based on the context of interactions",
        ),
        "PR.AA-03": (24, "Users, services, and hardware are authenticated"),
        "PR.AA-04": (24, "Identity assertions are protected, conveyed, and verified"),
        "PR.AA-05": (
            25,
            "Access permissions, entitlements, and authorizations are defined "
            "in a policy, managed, enforced, and reviewed, and incorporate the "
            "principles of least privilege and separation of duties",
        ),
    }
    with calibration.pymupdf.open(calibration.check_file(corpus.reference, calibration.RAW)) as pdf:
        for case in cases:
            page, wording = targets[case.outcome_id]
            assert case.framework_page == page
            assert calibration.official_text(pdf, case.outcome_id, page) == (wording, page)
        with pytest.raises(ValueError, match="Cannot locate unique"):
            calibration.official_text(pdf, "PR.AA-04", 25)

        # Move the page break through the authentic PR.AA-05 text. Keep both running
        # headers, page numbers and the next authentic outcome marker in the test input.
        first, continuation = pdf[24].get_text().split("managed, enforced,", 1)
        next_header = pdf[25].get_text().split("o PR.IR-02:", 1)[0]
        pages = [
            Mock(get_text=Mock(return_value=first)),
            Mock(get_text=Mock(return_value=next_header + "managed, enforced," + continuation)),
        ]
        assert calibration.official_text(pages, "PR.AA-05", 1) == (targets["PR.AA-05"][1], 2)


@prepared
@pytest.mark.parametrize("batch_2", [False, True])
def test_calibration_end_to_end(calibration, monkeypatch, batch_2):
    searches = []
    search = HybridRetriever.search

    def observe(self, query, mode):
        assert mode == "hybrid"
        hits = search(self, query, mode)
        searches.append((query, [h.chunk for h in hits]))
        # Replay an actual hit to exercise deduplication without inventing passages.
        return hits + hits[:1]

    monkeypatch.setattr(HybridRetriever, "search", observe)
    sheet = calibration.worksheet(batch_2=batch_2)
    forms, tail = sheet.split("## Search index")
    rankings, appendix = tail.split("## Captured policies")
    identities = (
        "Identities are proofed and bound to credentials based on the context of interactions"
    )
    if batch_2:
        assert re.findall(r"`([a-z-]+-PR.AA-\d+)`", forms) == [
            "txstate-iam-PR.AA-02",
            "txstate-iam-PR.AA-05",
        ]
        assert re.findall(r"^> (.*)$", forms, re.M) == [
            identities,
            "Access permissions, entitlements, and authorizations are defined in a policy, "
            "managed, enforced, and reviewed, and incorporate the principles of least "
            "privilege and separation of duties",
        ]
        assert "#page=24" in forms and "#page=25" in forms
    else:
        assert re.findall(r"`([a-z-]+-PR.AA-\d+)`", forms) == [
            "txstate-iam-PR.AA-03",
            "cmu-information-security-PR.AA-02",
        ]
        assert re.findall(r"^> (.*)$", forms, re.M) == [
            "Users, services, and hardware are authenticated",
            identities,
        ]
    assert forms.count("- [ ] I read the complete version") == 2
    assert forms.count("Initial whole-outcome classification and rationale —\n") == 2
    assert forms.count("Final classification, rationale and reason for any change —\n") == 2
    assert "Unverified AI proposal" not in sheet and "file:///" not in sheet
    questions = re.findall(r"^\| Q\d \| (.*?) \| \| \| \|$", forms, re.M)
    assert len(questions) == (10 if batch_2 else 7) and questions == [q for q, _ in searches]
    rows = re.findall(r"^\| Q\d \| (.*?) \|$", rankings, re.M)
    for i, (row, (_, hits)) in enumerate(zip(rows, searches, strict=True)):
        assert len({c.version_id for c in hits}) == 1
        assert len(hits) == len(set(c.chunk_id for c in hits))
        assert re.findall(r"\[([TC]\d+)\]", row) == [
            ("T" if batch_2 or i < 3 else "C") + str(c.ordinal) for c in hits
        ]

    policies = [("txstate-iam", "T")]
    if not batch_2:
        policies.append(("cmu-information-security", "C"))
    assert re.findall(r"^### Policy (.)$", appendix, re.M) == [p for _, p in policies]
    for key, prefix in policies:
        index = DenseIndex.load(calibration.FOLDER / f"{key}.npz")
        headings = re.findall(rf"^#### {prefix}(\d+)$", appendix, re.M)
        assert headings == [str(c.ordinal) for c in index.chunks]
        for c in index.chunks:
            assert appendix.count(c.chunk_id) == 1
        raw = (calibration.RAW / f"{key}.html").read_bytes()
        segments = parse_isolated(raw, "text/html", ProcessingLimits())
        part = appendix.split(f"### Policy {prefix}\n")[1].split("### Policy")[0]
        assert re.findall(r"^> (.*)$", part, re.M) == [
            line.strip() for s in segments for line in s.original_text.splitlines() if line.strip()
        ]
