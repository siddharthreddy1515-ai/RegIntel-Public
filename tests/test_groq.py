"""Mocked Groq transport and paired-request regression tests."""

import io
import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from regintel import llm
from regintel.retrieval.grounded import ContextOverflow, ProviderError


@pytest.fixture
def hosted(monkeypatch):
    monkeypatch.setenv("GROQ_API_KEY", "fixture-only")
    monkeypatch.setenv("REGINTEL_LLM_PROVIDER", "groq")
    monkeypatch.setattr(llm, "sleep", lambda _: None)
    monkeypatch.setattr(llm, "OpenAIProvider", lambda *_: pytest.fail("unexpected fallback"))
    return llm.provider(*llm.selection())


def approve(client, data):
    client._approved = (
        "instructions",
        llm.compact(data),
        llm.compact(llm.generation_schema(llm.SelectedAnswer)),
    )


def test_missing_key_and_unapproved_input(hosted, monkeypatch):
    monkeypatch.setattr(llm, "HTTPSConnection", lambda *_, **kw: pytest.fail("network"))
    with pytest.raises(ProviderError, match="restricted"):
        hosted.structured("instructions", {"private": "fixture"}, llm.SelectedAnswer)
    monkeypatch.delenv("GROQ_API_KEY")
    with pytest.raises(ProviderError, match="unavailable"):
        hosted.structured("instructions", {}, llm.SelectedAnswer)


def mock_response(status, content):
    response = io.BytesIO(json.dumps(content).encode())
    response.status = status
    response.getheader = lambda _: "1"
    return response


def valid():
    return {
        "model": llm.GROQ_MODEL,
        "usage": {"prompt_tokens": 500, "completion_tokens": 20},
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "role": "assistant",
                    "content": json.dumps({"scope": "scope", "evidence_ids": ["E1"]}),
                },
            }
        ],
    }


def test_retry_and_single_use(hosted, monkeypatch):
    data = {"scope": "scope", "evidence": {"E1": "fixture"}}
    approve(hosted, data)
    conn = Mock()
    conn.getresponse.side_effect = [mock_response(429, {}), mock_response(200, valid())]
    monkeypatch.setattr(llm, "HTTPSConnection", lambda *a, **kw: conn)
    assert hosted.structured("instructions", data, llm.SelectedAnswer).evidence_ids == ["E1"]
    assert hosted.metrics["attempts"] == 2 and hosted.metrics["retries"] == 1
    payload = json.loads(conn.request.call_args.kwargs["body"])
    assert payload["messages"][1]["content"] == llm.compact(data)
    assert payload["temperature"] == 0 and payload["max_completion_tokens"] == 1024
    assert payload["response_format"]["json_schema"]["strict"]
    assert conn.request.call_args.args == ("POST", "/openai/v1/chat/completions")
    with pytest.raises(ProviderError, match="restricted"):
        hosted.structured("instructions", data, llm.SelectedAnswer)


def test_pacing_separate_from_request_and_retry(hosted, monkeypatch):
    clock = [10.0]

    def advance(seconds):
        clock[0] += seconds

    monkeypatch.setattr(llm, "perf_counter", lambda: clock[0])
    monkeypatch.setattr(llm, "sleep", advance)
    conn = Mock()
    conn.request.side_effect = lambda *a, **kw: advance(1)
    conn.getresponse.side_effect = [
        mock_response(200, valid()),
        mock_response(429, {}),
        mock_response(200, valid()),
    ]
    monkeypatch.setattr(llm, "HTTPSConnection", lambda *a, **kw: conn)
    approve(hosted, {})
    hosted.structured("instructions", {}, llm.SelectedAnswer)
    assert hosted.metrics["rate_limit_wait_s"] == 0
    advance(10)  # Work between paired calls consumes part of the spacing interval.
    approve(hosted, {})
    hosted.structured("instructions", {}, llm.SelectedAnswer)
    assert hosted.metrics["rate_limit_wait_s"] == 50 + 60
    assert hosted.metrics["request_s"] == 2
    assert hosted.metrics["attempt_latency_s"] == [1, 1]
    assert hosted.metrics["schema_validation_s"] == 0
    assert hosted.metrics["wall_s"] == 112


@pytest.mark.parametrize("malformed", [False, True])
def test_bad_request_safe_diagnostics_no_retry(hosted, monkeypatch, malformed):
    approve(hosted, {})
    conn = Mock()
    secret = "private input fixture-only"
    error = dict(
        code="json_validate_failed",
        type="invalid_request_error",
        message=secret,
        failed_generation=secret,
        param=secret,
    )
    conn.getresponse.return_value = mock_response(400, secret if malformed else {"error": error})
    monkeypatch.setattr(llm, "HTTPSConnection", lambda *a, **kw: conn)
    with pytest.raises(ProviderError, match="HTTP 400") as exc:
        hosted.structured("instructions", {}, llm.SelectedAnswer)
    conn.request.assert_called_once()
    assert "fixture-only" not in str(exc.value) + json.dumps(hosted.metrics)
    details = hosted.metrics["bad_request"]
    if malformed:
        assert details == {"diagnostic": "unavailable"}
    else:
        assert details == dict(
            type="invalid_request_error",
            code="json_validate_failed",
            param="unknown",
            failed_generation_present=True,
        )


@pytest.mark.parametrize("status,error", [(401, "401"), (429, "429"), (503, "503")])
def test_http_failure(hosted, monkeypatch, status, error):
    approve(hosted, {})
    conn = Mock()
    conn.getresponse.side_effect = lambda: mock_response(status, {})
    monkeypatch.setattr(llm, "HTTPSConnection", lambda *a, **kw: conn)
    with pytest.raises(ProviderError, match=error):
        hosted.structured("instructions", {}, llm.SelectedAnswer)
    assert conn.request.call_count == (3 if status == 429 else 1)


@pytest.mark.parametrize("failure", ["timeout", "schema", "overflow", "truncated"])
def test_transport_failure(hosted, monkeypatch, failure):
    approve(hosted, {})
    conn = Mock()
    body = valid()
    if failure == "timeout":
        conn.request.side_effect = TimeoutError()
    elif failure == "schema":
        body["choices"][0]["message"]["content"] = "invalid"
    elif failure == "overflow":
        body["usage"]["prompt_tokens"] = 4096
    else:
        body["choices"][0]["finish_reason"] = "length"
    conn.getresponse.return_value = mock_response(200, body)
    monkeypatch.setattr(llm, "HTTPSConnection", lambda *a, **kw: conn)
    with pytest.raises(ContextOverflow if failure == "overflow" else ProviderError):
        hosted.structured("instructions", {}, llm.SelectedAnswer)


def test_paired_prompt_rejects_drift(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    from benchmark_models import PairedClient

    capture = PairedClient("scope")
    evidence = [{"source_id": "E1", "text": "controlled evidence"}]
    with pytest.raises(ProviderError, match="prepared"):
        capture("question", evidence)
    transport = Mock(model="fixture")
    transport.structured.return_value = llm.SelectedAnswer(scope="scope", evidence_ids=["E1"])
    model = PairedClient("scope", transport, capture.request)
    assert model("question", evidence).claims[0].excerpt == "controlled evidence"
    with pytest.raises(ProviderError, match="differs"):
        model("question", [{"source_id": "E1", "text": "different"}])
    assert transport.structured.call_count == 1
    transport.structured.return_value = llm.SelectedAnswer(scope="scope", evidence_ids=["E999"])
    assert model("question", evidence).insufficient_evidence
