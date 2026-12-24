"""Controlled benchmark fixtures only. No inference or policy data."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from regintel import llm


@pytest.fixture
def benchmark(monkeypatch):
    monkeypatch.syspath_prepend(str(Path("scripts").resolve()))
    import benchmark_models

    return benchmark_models


def test_summary_distinguishes_abstention_from_failure(benchmark):
    rows = [
        dict(
            status="executed",
            raw=raw,
            result={"classification": benchmark.ABSTAIN},
            latency_s=wall,
            metrics=metrics,
            validation=validation,
        )
        for raw, wall, metrics, validation in (
            (
                {},
                52,
                {"rate_limit_wait_s": 50, "request_s": 1, "queue_time": 0.3},
                "abstention; semantic review pending",
            ),
            (None, 46, {"rate_limit_wait_s": 45, "request_s": 0.5}, "technical failure"),
            ({}, 55, {"rate_limit_wait_s": 53, "request_s": 1.5}, "technical validation failure"),
        )
    ]
    stats = benchmark.summarize([*rows, {"status": "context refusal"}])
    assert stats["scheduled_runs"] == 4 and stats["executed"] == 3
    assert stats["technical_failures"] == 2 and stats["context_refusals"] == 1
    assert stats["application_abstentions"] == 3 and stats["validated_abstentions"] == 1
    assert stats["median_rate_limit_wait_s"] == 50
    assert stats["median_request_s"] == 1
    assert stats["median_end_to_end_s"] == 52
    assert stats["median_queue_s"] == 0.3 and stats["median_load_s"] is None


def test_rejected_selection_and_budget_types(benchmark, monkeypatch):
    case = Mock(full=False)
    transport = Mock(model="fixture")
    data = {"scope": "test"}
    schema = llm.SelectedAnswer
    prepared = ("ask", llm.compact(data), llm.compact(llm.generation_schema(schema)))
    monkeypatch.setattr(benchmark, "inspect_response", lambda *_: {})

    def run(client):
        client.structured("ask", data, schema)
        return Mock(model_dump=lambda **kw: {"status": benchmark.ABSTAIN})

    case.run.side_effect = run
    transport.structured.return_value = schema(scope="test", evidence_ids=["E1"])
    row = benchmark.execute(case, prepared, "test", transport, {})
    assert row["validation"] == "technical validation failure"
    assert 0 <= row["metrics"]["result_validation_s"] <= row["latency_s"]
    transport.structured.side_effect = llm.ProviderError("Daily request budget reached.")
    assert (
        benchmark.execute(case, prepared, "test", transport, {})["validation"]
        == "technical failure"
    )
    transport.structured.side_effect = llm.ContextOverflow("Excess input")
    assert (
        benchmark.execute(case, prepared, "test", transport, {})["validation"]
        == "context budget refusal"
    )


def test_blind_grouping_preserves_differences_and_runs(benchmark):
    from prepare_benchmark_review import group_responses

    def row(scope, reason):
        return {
            "raw": {"scope": scope, "obligations": [{"reason": reason}]},
            "result": {"classification": benchmark.ABSTAIN},
        }

    records = [
        dict(
            repeat=i,
            request={"data": {"scope": str(i)}},
            results={"first": row(str(i), "same"), "second": other},
        )
        for i, other in enumerate([row("1", "changed"), row("wrong", "same"), {}], 1)
    ]
    before = json.dumps(records)
    groups, unavailable = group_responses(records, {"Model A": "first", "Model B": "second"})
    assert list(groups.values()) == [["A1", "A2", "A3"], ["B1"], ["B2"]]
    assert unavailable == ["B3"]
    assert json.dumps(records) == before


def test_original_line_uses_source_spacing_and_rejects_drift(benchmark):
    from prepare_benchmark_review import original_line

    doc = Mock(segments=[Mock(normalized_text="A B\nA B", original_text="A B\n\nA  B")])
    item = Mock(spans=[Mock(segment_index=0, start=4, end=7)], normalized_excerpt="A B")
    assert original_line(doc, item) == "A  B"
    doc.segments[0].original_text = "A B\n\nC"
    with pytest.raises(ValueError, match="differs"):
        original_line(doc, item)
