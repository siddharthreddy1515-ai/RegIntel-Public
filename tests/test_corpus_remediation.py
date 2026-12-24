"""Regression checks for the frozen corpus remediation and human-review boundary."""

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from regintel.ingestion.models import ProcessingLimits
from regintel.ingestion.parsers import parse
from regintel.retrieval.annotations import Corpus, ReviewTask
from scripts.review_annotations import TRACKED, read_cases


def test_landmarks_nested_lists_and_source_evidence():
    html = b"""<header>site brand</header><main><nav><div>search menu</div></nav>
    <h1>Policy</h1><h2>Exceptions</h2><p>Approval requires:</p><ol><li>Written reasons.</li>
    <li>Manager review.</li></ol><table><tr><td>Owner</td><td>Security</td></tr></table>
    </main><footer>other policies</footer>"""
    segments = parse(html, "text/html", ProcessingLimits())
    assert any("[items 1, 2]" in segment.section for segment in segments)
    body = " ".join(s.original_text for s in segments)
    assert all(x in body for x in ["Written reasons.", "Manager review.", "Security"])
    assert all(x not in body for x in ["search menu", "other policies", "site brand"])
    assert any(
        "Policy / Exceptions" in s.section and "Approval requires:" in s.original_text
        for s in segments
    )


@pytest.mark.skipif(
    not all(
        (TRACKED / split / name).is_file()
        for split in ("development", "validation", "test")
        for name in ("retrieval.json", "requirement_policy.json")
    ),
    reason="requires the private frozen annotation packs",
)
def test_all_revised_tasks_pending_and_split_is_frozen():
    old = Corpus.model_validate_json(Path("evaluation/iam/corpus.json").read_bytes())
    new = Corpus.model_validate_json((TRACKED / "corpus.json").read_bytes())
    assert new.id != old.id and new.documents == old.documents
    for split in ["development", "validation", "test"]:
        keys = {p.key for p in new.documents if p.split == split}
        rows, requirements = read_cases(TRACKED / split, keys, split)
        assert all(r.status == "pending" and r.judgment is None for r in rows)
        assert all(r.judgment is None for r in requirements)
        assert len(rows) == 5 * len(keys)
        if split != "development":
            assert not any(r.proposal_anchors for r in rows)


@pytest.mark.skipif(
    not all(
        (TRACKED / "development" / name).is_file()
        for name in ("retrieval.json", "requirement_policy.json")
    ),
    reason="requires the private frozen development annotation pack",
)
def test_export_rejects_unverified_and_stale_tasks(tmp_path):
    original = TRACKED / "development"
    tasks = json.loads((original / "retrieval.json").read_bytes())
    with pytest.raises(ValidationError):
        ReviewTask.model_validate(dict(tasks[0], status="accepted"))
    (tmp_path / "requirement_policy.json").write_bytes(
        (original / "requirement_policy.json").read_bytes()
    )
    tasks[0]["query"] = "altered scope"
    (tmp_path / "retrieval.json").write_text(json.dumps(tasks))
    with pytest.raises(ValueError, match="frozen"):
        read_cases(tmp_path, {r["document_key"] for r in tasks}, "development")


def test_model_chunk_boundaries_and_long_word_failure(tmp_path, source):
    from types import SimpleNamespace

    from regintel.ingestion.pipeline import ingest
    from regintel.retrieval.model_chunks import model_chunks
    from regintel.storage import IngestionStore

    class CharacterTokenizer:
        is_fast = True

        def num_special_tokens_to_add(self, *, pair):
            return 2

        def __call__(self, text, **kwargs):
            assert kwargs["truncation"] is False
            return {"offset_mapping": [(i, i + 1) for i, c in enumerate(text) if not c.isspace()]}

    class Encoder:
        encoder = SimpleNamespace(tokenizer=CharacterTokenizer())
        model = SimpleNamespace(repository="synthetic", revision="1")
        max_tokens = 20

        def token_lengths(self, texts):
            return [2 + sum(not c.isspace() for c in t) for t in texts]

    p = tmp_path / "example.txt"
    with IngestionStore(tmp_path / "example.db") as store:
        p.write_text("One ends. Two follows. Many separate long words remain.")
        run = ingest(p, source, store)
        doc = store.get_document(run.version_id, run.processing_id)
        chunks = model_chunks((doc,), Encoder())
        assert chunks[0].text.strip() == "One ends."
        assert all(c.text.endswith(" ") for c in chunks[:-1])
        assert "".join(c.text for c in chunks) == doc.segments[0].normalized_text
        assert all(c.token_count <= 20 for c in chunks)
        p.write_text("A" * 40)
        run = ingest(p, source, store)
        with pytest.raises(ValueError, match="One word"):
            model_chunks((store.get_document(run.version_id, run.processing_id),), Encoder())
