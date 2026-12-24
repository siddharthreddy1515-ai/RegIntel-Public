"""Streamlit workflow tests. Uploaded policies and provider replies are synthetic fixtures."""

import json
from pathlib import Path

import pytest

from regintel.assessment import AssessmentDraft, PassageJudgment
from regintel.change_impact import NIST_SOURCES
from regintel.retrieval import SearchHit
from regintel.retrieval.grounded import Claim, Draft
from regintel.storage import list_document_runs, load_retrieval_chunks

AppTest = pytest.importorskip("streamlit.testing.v1").AppTest
analyst = pytest.importorskip("regintel.analyst")


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setenv("REGINTEL_LLM_PROVIDER", "openai")
    db = tmp_path / "workspace.db"
    monkeypatch.setenv("REGINTEL_UI_DATABASE", str(db))
    monkeypatch.setenv("REGINTEL_UI_NIST_SOURCES", str(Path("data/raw").resolve()))
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_MODEL", raising=False)
    app = AppTest.from_string("from regintel.analyst import main\nmain()", default_timeout=30)
    return app, db


def field(app, kind, label):
    return next(widget for widget in getattr(app, kind) if widget.label == label)


def open_page(app, name):
    field(app.run(), "button", name).click().run()
    assert not app.exception
    return app


def import_policy(app, title, url, filename, content, mime):
    app.get("file_uploader")[0].upload(filename, content, mime)
    for key, value in {
        "Document title": title,
        "Publisher": "Synthetic fixture",
        "Source URL": url,
    }.items():
        field(app, "text_input", key).set_value(value)
    field(app, "button", "Ingest document").click().run()
    assert not app.exception


def seed(db, title="IAM fixture", url="https://example.invalid/iam"):
    return analyst.uploaded_document(
        db,
        "policy.txt",
        b"Review and revoke access. Validate account identity.",
        title,
        "Synthetic fixture",
        "",
        url,
        "organizational_policy",
    )


@pytest.mark.parametrize(
    ("filename", "mime"),
    [
        ("policy.txt", "text/plain"),
        ("policy.html", "text/html"),
        ("policy.pdf", "application/pdf"),
    ],
)
def test_upload_and_duplicate(workspace, filename, mime, pdf_bytes):
    app, db = workspace
    imported = open_page(app, "Documents")
    content = {
        "policy.txt": b"SYNTHETIC FIXTURE\nAlpha access policy.",
        "policy.html": b"<h1>SYNTHETIC FIXTURE</h1><p>Alpha access policy.</p>",
        "policy.pdf": pdf_bytes,
    }[filename]
    args = ("IAM fixture", "https://example.invalid/iam", filename, content, mime)
    import_policy(imported, *args)
    assert len(list_document_runs(db)) == 1
    assert imported.success and any("Synthetic fixture" in t.value for t in imported.text)
    assert any("Alpha access policy" in text.value for text in imported.text)
    import_policy(imported, *args)
    assert any("already stored" in notice.value for notice in imported.success)
    assert len(list_document_runs(db)) == 1


def test_invalid_ingestion(workspace):
    app, db = workspace
    open_page(app, "Documents")
    field(app, "button", "Ingest document").click().run()
    assert any("Choose a" in warning.value for warning in app.warning)
    import_policy(
        app,
        "Broken PDF",
        "https://example.invalid/broken",
        "broken.pdf",
        b"bad content",
        "application/pdf",
    )
    assert app.error and not list_document_runs(db)


def test_sparse_search_filter_context_and_cache(workspace, monkeypatch):
    app, db = workspace
    seed(db)
    calls = []
    original = analyst.load_retrieval_chunks

    def observe(*args):
        calls.append(args)
        return original(*args)

    monkeypatch.setattr(analyst, "load_retrieval_chunks", observe)
    open_page(app, "Evidence search")
    assert field(app, "selectbox", "Retrieval mode").value == "hybrid"
    field(app, "selectbox", "Retrieval mode").set_value("bm25")
    field(app, "button", "Search policies").click().run()
    assert app.warning
    field(app, "text_input", "Search query").set_value("access")
    field(app, "button", "Search policies").click().run()
    assert not app.exception and not app.error
    assert any("ms ranking" in caption.value for caption in app.caption)
    assert any("Review and revoke access" in text.value for text in app.text)
    assert any("offsets" in text.value for text in app.text)
    assert field(app, "button", "Generate grounded answer").proto.disabled
    app.run()
    field(app, "button", "Search policies").click().run()
    assert len(calls) == 1
    seed(db, "Second fixture", "https://example.invalid/other")
    app.run()
    assert not any("ms ranking" in caption.value for caption in app.caption)
    field(app, "button", "Search policies").click().run()
    assert len(calls) == 3
    selector = field(app, "selectbox", "Policy filter")
    row = next(x for x in list_document_runs(db) if x.source.title == "Second fixture")
    selector.set_value(row).run()
    field(app, "button", "Search policies").click().run()
    assert not app.exception
    assert any("Second fixture · score" in text.value for text in app.text)
    assert not any("IAM fixture · score" in text.value for text in app.text)


def test_grounded_answer_dispatch_and_rerun(workspace, monkeypatch):
    app, db = workspace
    seed(db)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-fixture-key")
    monkeypatch.setenv("OPENAI_MODEL", "fixture-model")
    calls = []

    def provider(query, evidence):
        calls.append(query)
        assert "Review and revoke access." in evidence[0]["text"]
        return Draft(
            insufficient_evidence=False,
            claims=[
                Claim(
                    answer="The fixture describes revocation.",
                    source_id=evidence[0]["source_id"],
                    excerpt="Review and revoke access.",
                ),
            ],
        )

    monkeypatch.setattr(analyst, "provider", lambda backend, model: provider)
    open_page(app, "Evidence search")
    field(app, "selectbox", "Retrieval mode").set_value("tfidf")
    field(app, "text_input", "Search query").set_value("access")
    field(app, "button", "Search policies").click().run()
    assert not calls
    field(app, "button", "Generate grounded answer").click().run()
    assert any("describes revocation" in text.value for text in app.text)
    app.run()
    assert calls == ["access"]


requires_nist = pytest.mark.skipif(
    not all((Path("data/raw") / source["filename"]).exists() for source in NIST_SOURCES.values()),
    reason="The UI test uses the verified local NIST snapshots.",
)


@requires_nist
def test_assessment_availability_and_attestation(workspace, monkeypatch):
    app, db = workspace
    run = seed(db)
    open_page(app, "Policy assessment")
    assert field(app, "button", "Run automated assessment").proto.disabled
    assert any("Identities and credentials" in item.value for item in app.text)
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-fixture-key")
    monkeypatch.setenv("OPENAI_MODEL", "fixture-model")
    calls = []
    chunk = load_retrieval_chunks(db, [(run.version_id, run.processing_id)])[0]
    monkeypatch.setattr(analyst, "search", lambda *args: ([SearchHit(chunk, 1.0)], 1.0))

    def draft(*args):
        calls.append(1)
        return AssessmentDraft(
            classification="SATISFIED",
            rationale="Supplied controlled test response.",
            passages=[
                PassageJudgment(
                    source_id="S1", excerpt="Review and revoke access.", relation="SUPPORTS"
                ),
                PassageJudgment(
                    source_id="S1", excerpt="Validate account identity.", relation="CONTRADICTS"
                ),
            ],
        )

    monkeypatch.setattr(analyst, "structured_assessor", draft)
    app.run()
    field(app, "button", "Run automated assessment").click().run()
    assert any("Insufficient evidence" == h.value for h in app.subheader)
    assert any("Contradicts" in text.value for text in app.text)
    app.run()
    assert len(calls) == 1
    field(app, "radio", "Review scope").set_value("Complete stored policy").run()
    assert any("complete extracted policy" in caption.value for caption in app.caption)

    # Oversized stored policy coverage is handled by the existing full-policy gate.
    monkeypatch.setattr("regintel.assessment.CONTEXT_CHARACTERS", 1)
    field(app, "button", "Run automated assessment").click().run()
    assert any("exceeds the full-policy" in text.value for text in app.text)
    assert len(calls) == 1

    field(app, "text_input", "Reviewer").set_value("Synthetic test reviewer")
    field(app, "text_area", "Review rationale").set_value("Controlled coverage test.")
    app.checkbox[0].check()
    field(app, "text_input", "Reviewed segment IDs").set_value("10")
    field(app, "button", "Validate absence attestation").click().run()
    assert app.error
    field(app, "text_input", "Reviewed segment IDs").set_value("0")
    field(app, "button", "Validate absence attestation").click().run()
    assert not app.exception
    assert any("Human-confirmed attestation" in caption.value for caption in app.caption)


@requires_nist
def test_change_impact_and_report_downloads(workspace, monkeypatch):
    app, db = workspace
    seed(db)
    downloads = {}
    generator = type(analyst.st._main)
    download = generator.download_button

    def capture(self, label, data, **kwargs):
        downloads[label] = data
        return download(self, label, data, **kwargs)

    monkeypatch.setattr(generator, "download_button", capture)
    calls = []
    original = analyst.policy_impact

    def observe(*args, **kwargs):
        calls.append(1)
        assert kwargs["reassess"] is None
        return original(*args, **kwargs)

    monkeypatch.setattr(analyst, "policy_impact", observe)
    monkeypatch.setattr(analyst, "search", lambda *args: ([], 0.0))
    app.run()
    assert not app.exception and not app.error
    assert "CSF 1.1" in [h.value for h in app.subheader]
    items = json.loads(downloads["Download JSON"])
    assert items["coverage"]["mapped_links"] == 11
    assert "# NIST CSF IAM change impact" in downloads["Download Markdown"]
    assert len(app.get("download_button")) == 2
    row = list_document_runs(db)[0]
    field(app, "selectbox", "Policy for impact review").set_value(row).run()
    field(app, "button", "Find potentially affected passages").click().run()
    assert not app.exception and not app.error
    assert json.loads(downloads["Download JSON"])["policy"]["version_id"] == row.version_id
    assert any("candidates for reassessment" in notice.value for notice in app.info)
    app.run()
    assert calls == [1]


def test_reingest_preserves_history_and_source_offsets(workspace, monkeypatch):
    from regintel.ingestion import pipeline
    from regintel.storage import IngestionStore

    app, db = workspace
    raw = b"<nav>Menu</nav><main><h1>Fixture</h1><p>Access     control.</p></main>"
    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "PARSER_SIGNATURE", "fixture-v1")
        analyst.uploaded_document(
            db,
            "fixture.html",
            raw,
            "Fixture",
            "Test",
            "1",
            "https://example.invalid/v1",
            "organizational_policy",
        )
    old = list_document_runs(db)[0]
    original = analyst.load_doc(db, old)
    open_page(app, "Documents")
    field(app, "button", "Re-ingest stored version").click().run()
    assert not app.exception and app.success
    (current,) = list_document_runs(db)
    assert current.version_id == old.version_id and current.processing_id != old.processing_id
    doc = analyst.load_doc(db, current)
    assert doc.source == original.source and analyst.load_doc(db, old) == original
    assert "Menu" not in doc.original_text and "Access     control." in doc.original_text
    assert doc.segments[0].normalized_text in [item.value for item in app.text]
    assert analyst.reingest(db, doc).duplicate
    with IngestionStore(db) as store:
        assert store.get_raw(old.version_id) == raw
        assert store.counts()["ingestions"] == 2
    monkeypatch.setattr(IngestionStore, "get_raw", lambda *_: b"changed")
    with pytest.raises(ValueError, match="Stored bytes"):
        analyst.reingest(db, doc)


def test_highlights_preserve_words_and_escape_markup():
    import re
    from html import unescape

    pair = ("first <script> & second", "first new & second")
    old, new = analyst.highlighted(*pair)
    assert "<script>" not in old and "<del>" in old and "<ins>" in new
    assert tuple(unescape(re.sub(r"</?(ins|del)>", "", s)) for s in (old, new)) == pair


def test_query_example_does_not_run_search(workspace, monkeypatch):
    app, db = workspace
    seed(db)
    monkeypatch.setattr(analyst, "search", lambda *_: pytest.fail("unexpected search"))
    open_page(app, "Evidence search")
    field(app, "button", "identity").click().run()
    assert not app.exception and field(app, "text_input", "Search query").value == "identity"


@requires_nist
def test_local_provider_switch_and_no_external_request(workspace, monkeypatch):
    app, db = workspace
    seed(db)
    monkeypatch.setenv("REGINTEL_LLM_PROVIDER", "ollama")
    monkeypatch.setattr(analyst.OllamaProvider, "check", lambda self: "fixture")
    monkeypatch.setattr("regintel.llm.OpenAIProvider", lambda *_: pytest.fail("external"))
    open_page(app, "Policy assessment")
    assert not field(app, "button", "Run automated assessment").proto.disabled
    field(app, "selectbox", "Inference provider").set_value("openai").run()
    assert field(app, "button", "Run automated assessment").proto.disabled
    field(app, "selectbox", "Inference provider").set_value("ollama").run()
    assert not field(app, "button", "Run automated assessment").proto.disabled
    calls = []

    def local(self, instructions, data, schema):
        calls.append(data)
        return schema(
            scope=data["scope"],
            obligations=[
                dict(id=key, status="SUPPORTED", reason="Fixture", evidence_ids=["E999"])
                for key in data["questions"]
            ],
        )

    monkeypatch.setattr(analyst.OllamaProvider, "structured", local)
    monkeypatch.setattr(
        analyst,
        "search",
        lambda *args: (
            [SearchHit(load_retrieval_chunks(db, [list_document_runs(db)[0].ids])[0], 1)],
            1,
        ),
    )
    field(app, "button", "Run automated assessment").click().run()
    assert len(calls) == 1 and any("Invalid evidence selection" in t.value for t in app.text)
    field(app, "selectbox", "Inference provider").set_value("openai").run()
    assert not any("Invalid evidence selection" in t.value for t in app.text)


@requires_nist
def test_groq_selection_restricts_private_actions(workspace, monkeypatch):
    app, db = workspace
    seed(db)
    monkeypatch.setenv("GROQ_API_KEY", "fixture-key")
    monkeypatch.setattr(analyst, "provider", lambda *_: pytest.fail("unexpected provider call"))
    open_page(app, "Policy assessment")
    field(app, "selectbox", "Inference provider").set_value("groq").run()
    assert not app.exception
    assert field(app, "button", "Run automated assessment").proto.disabled
    assert any("Credentials configured" in x.value for x in app.caption)
    assert any("public development benchmark" in x.value.lower() for x in app.info)
    field(app, "selectbox", "Inference provider").set_value("openai").run()
    assert field(app, "button", "Run automated assessment").proto.disabled
