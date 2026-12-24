"""Synthetic protocol fixtures. No network, model or evaluation data required."""

import json
from unittest.mock import Mock

import pytest

from regintel import llm
from regintel.assessment import AssessmentDraft
from regintel.retrieval.grounded import ContextOverflow, ProviderError


@pytest.fixture
def client(monkeypatch):
    monkeypatch.setenv("REGINTEL_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("OLLAMA_MODEL", "fixture")
    monkeypatch.setenv("OLLAMA_BASE_URL", "http://localhost:11434")
    monkeypatch.setenv("OLLAMA_NUM_CTX", "4096")
    monkeypatch.setattr(llm, "OpenAIProvider", lambda *_: pytest.fail("external fallback"))
    return llm.provider(*llm.selection())


@pytest.mark.parametrize("error", [ConnectionRefusedError(), TimeoutError()])
def test_unavailable(client, monkeypatch, error):
    conn = Mock()
    conn.request.side_effect = error
    monkeypatch.setattr(llm, "HTTPConnection", lambda *a, **kw: conn)
    with pytest.raises(ProviderError, match="unavailable|timed out"):
        client("question", [])
    conn.close.assert_called_once()


def test_missing_model(client, monkeypatch):
    monkeypatch.setattr(llm, "request", lambda *_: {"models": []})
    with pytest.raises(ProviderError, match="model unavailable"):
        client("question", [])


@pytest.mark.parametrize(
    "url", ["https://example.invalid", "http://localhost@remote.invalid", "http://127.0.0.1/proxy"]
)
def test_local_only(monkeypatch, url):
    monkeypatch.setenv("OLLAMA_BASE_URL", url)
    with pytest.raises(ValueError):
        llm.OllamaProvider("fixture")


@pytest.fixture
def response(client, monkeypatch):
    monkeypatch.setattr(client, "check", lambda: "fixture-digest")
    monkeypatch.setattr(llm, "token_counter", lambda *_: len)
    body = dict(
        model="fixture",
        done=True,
        done_reason="stop",
        load_duration=1,
        prompt_eval_duration=2,
        eval_duration=3,
        total_duration=6,
        eval_count=14,
        message={"role": "assistant", "content": '{"insufficient_evidence":true,"claims":[]}'},
    )

    def send(host, port, route, timeout, data):
        assert host == "127.0.0.1" and route == "chat"
        assert data["options"] == {"temperature": 0, "num_ctx": 4096, "num_predict": 1024}
        assert not data["stream"] and not data["truncate"]
        assert data["format"]["additionalProperties"] is False
        body.setdefault("prompt_eval_count", sum(len(m["content"]) for m in data["messages"]) + 13)
        return body

    monkeypatch.setattr(llm, "request", send)
    return body


def test_structured_and_limit(client, response):
    with pytest.raises(ContextOverflow):
        client("x" * 3000, [])
    assert "prompt_eval_count" not in response
    assert client.structured("query", {}, llm.Draft).insufficient_evidence
    assert client.metrics["eval_count"] == 14


@pytest.mark.parametrize(
    "bad",
    [
        {"done": False},
        {"done_reason": "length"},
        {"prompt_eval_count": 2},
        {"eval_count": 1025},
        {"message": {"content": "{", "role": "assistant"}},
        {
            "message": {
                "content": '{"insufficient_evidence":"false","claims":[]}',
                "role": "assistant",
            }
        },
        {"message": {"content": "{}", "role": "assistant"}},
    ],
)
def test_malformed_or_truncated(client, response, bad):
    response.update(bad)
    with pytest.raises(ProviderError):
        client("query", [])


def test_nonblank_validation_retained(client, response):
    response["message"]["content"] = json.dumps(
        dict(classification="SATISFIED", rationale=" ", passages=[])
    )
    with pytest.raises(ProviderError):
        client.structured("Assess", {}, AssessmentDraft)


def test_no_fallback_on_typo(monkeypatch):
    monkeypatch.setenv("REGINTEL_LLM_PROVIDER", "olama")
    with pytest.raises(ValueError):
        llm.selection()


def test_cloud_model_rejected_before_prompt(client, monkeypatch):
    def tags(*args):
        assert args[2] == "tags"
        return {"models": [{"name": "fixture", "digest": "abc", "remote_model": "external"}]}

    monkeypatch.setattr(llm, "request", tags)
    with pytest.raises(ProviderError, match="Remote"):
        client("question", [])


def test_full_policy_context_gate(client, response, tmp_path, source, monkeypatch):
    from regintel.assessment import Requirement, review_full_policy
    from regintel.ingestion.pipeline import ingest_bytes
    from regintel.storage import IngestionStore

    monkeypatch.setattr(llm.OllamaProvider, "check", lambda self: "fixture")
    monkeypatch.setenv("OLLAMA_NUM_CTX", "1100")
    with IngestionStore(tmp_path / "fixture.db") as store:
        run = ingest_bytes(b"Fixture text.", ".txt", source, store)
        doc = store.get_document(run.version_id, run.processing_id)
    req = Requirement(
        framework_version="2.0",
        outcome_id="PR.AA-03",
        text="Users, services, and hardware are authenticated",
    )
    result = review_full_policy(req, doc, "fixture")
    assert result.classification == "INSUFFICIENT_EVIDENCE"
    assert "context budget" in result.rationale and "prompt_eval_count" not in response
