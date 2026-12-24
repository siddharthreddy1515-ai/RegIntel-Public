import json
from math import log, log2, sqrt

import pytest
from rank_bm25 import BM25Okapi

from regintel.cli import main
from regintel.ingestion.models import Chunk, SourceSpan
from regintel.ingestion.pipeline import ingest
from regintel.retrieval import METHODS, SparseIndex
from regintel.retrieval.evaluation import QueryCase, evaluate
from regintel.storage import IngestionStore


@pytest.fixture
def chunks(source):
    return [
        Chunk(
            chunk_id=key,
            document_id="synthetic",
            version_id="v",
            processing_id="p",
            ordinal=i,
            text=text,
            token_count=len(text.split()),
            source=source,
            spans=(SourceSpan(segment_index=i, start=0, end=len(text), section=f"Test {i}"),),
        )
        for i, (key, text) in enumerate(
            [("a", "alpha alpha beta"), ("b", "Alpha gamma"), ("c", "delta")]
        )
    ]


def ids(hits):
    return [hit.chunk.chunk_id for hit in hits]


def test_index_and_boolean(chunks):
    index = SparseIndex(reversed(chunks))
    assert index.vocabulary == ("alpha", "beta", "delta", "gamma")
    assert index.term_frequencies("a") == {"alpha": 2, "beta": 1}
    assert index.postings("alpha") == (("a", 2), ("b", 1))
    assert index.postings("missing") == ()
    assert ids(index.search("ALPHA, beta alpha", "and")) == ["a"]
    assert ids(index.search("alpha missing", "and")) == []
    assert ids(index.search("gamma beta missing", "or")) == ["a", "b"]


def test_tfidf_cosine_hand_calculation(chunks):
    index = SparseIndex(chunks)
    alpha, beta = 1 + log(4 / 3), 1 + log(2)
    hits = index.search("alpha beta", "tfidf")
    assert ids(hits) == ["a", "b"]
    query_norm = sqrt(alpha**2 + beta**2)
    assert hits[0].score == pytest.approx(
        (2 * alpha**2 + beta**2) / (query_norm * sqrt(4 * alpha**2 + beta**2))
    )
    assert hits[1].score == pytest.approx(alpha**2 / query_norm**2)


def test_bm25_hand_calculation_and_reference(chunks):
    index = SparseIndex(chunks)
    hits = index.search("alpha", "bm25")
    assert ids(hits) == ["a", "b"]
    alpha = log(1.6)
    assert [hit.score for hit in hits] == pytest.approx([alpha * 5 / 4.0625, alpha])

    reference = BM25Okapi([chunk.text.lower().split() for chunk in chunks])
    # Align the reference's IDF variant while exercising its unmodified scorer.
    for term, df in {"alpha": 2, "beta": 1, "gamma": 1, "delta": 1}.items():
        reference.idf[term] = log(4 / (df + 0.5))
    expected = reference.get_scores(["alpha", "alpha", "gamma", "unknown"])
    hits = index.search("alpha alpha gamma unknown")
    assert ids(hits) == [
        chunks[i].chunk_id
        for i in sorted(
            (0, 1),
            key=lambda i: -expected[i],
        )
    ]
    by_id = {hit.chunk.chunk_id: hit.score for hit in hits}
    assert [by_id.get(chunk.chunk_id, 0) for chunk in chunks] == pytest.approx(expected)


@pytest.mark.parametrize("method", METHODS)
def test_empty_missing_ties_and_limit(chunks, method):
    tied = chunks[1].model_copy(update={"chunk_id": "z"})
    index = SparseIndex([tied, *chunks])
    for query in ("", " \t", "!?_", "missing"):
        assert index.search(query, method) == []
    assert SparseIndex([]).search("gamma", method) == []
    assert ids(index.search("gamma", method)) == ["b", "z"]
    assert index.search("gamma", method, limit=1) == SparseIndex(
        [*chunks, tied],
    ).search("gamma", method, limit=1)


def test_invalid_inputs(chunks):
    with pytest.raises(ValueError, match="Duplicate"):
        SparseIndex([chunks[0], chunks[0]])
    with pytest.raises(ValueError, match="positive"):
        SparseIndex(chunks).search("alpha", limit=0)
    with pytest.raises(ValueError, match="reviewer"):
        QueryCase(query="alpha", relevant_chunk_ids={"a"})
    with pytest.raises(ValueError, match="outside the corpus"):
        evaluate(
            SparseIndex(chunks),
            [QueryCase(query="alpha", relevant_chunk_ids={"unknown"}, reviewed_by="Test fixture")],
        )


def test_evaluation_distinguishes_labels_from_unlabelled_queries(chunks):
    index = SparseIndex(chunks)
    unlabelled = QueryCase(query="gamma")
    blocked = evaluate(index, [unlabelled], repetitions=2)
    assert blocked["verified_queries"] == 0
    assert blocked["quality_blocker"]
    assert all(row["quality"] is None for row in blocked["methods"].values())
    reviewed = QueryCase(query="alpha", relevant_chunk_ids={"b", "c"}, reviewed_by="Test fixture")
    report = evaluate(index, [unlabelled, reviewed], k=2, repetitions=2)
    assert report["verified_queries"] == 1
    assert report["methods"]["or"]["quality"] == pytest.approx(
        {
            "recall_at_k": 0.5,
            "precision_at_k": 0.5,
            "mrr_at_k": 0.5,
            "ndcg_at_k": (1 / log2(3)) / (1 + 1 / log2(3)),
        }
    )
    assert report["methods"]["or"]["latency_samples"] == 4


def test_cli_search_and_evaluate_stored_chunks(tmp_path, source, capsys):
    path = tmp_path / "fixture.txt"
    path.write_text("SYNTHETIC multifactor authentication.", encoding="utf-8")
    database = tmp_path / "test.db"
    with IngestionStore(database) as store:
        result = ingest(path, source, store)
    run = ["--database", str(database), "--run", result.version_id, result.processing_id]
    assert main(["search", "authentication", *run]) == 0
    (hit,) = json.loads(capsys.readouterr().out)
    assert hit["chunk"]["chunk_id"] == result.chunk_ids[0]
    assert hit["chunk"]["source"]["source_url"] == str(source.source_url)
    assert hit["chunk"]["spans"][0]["section"] == "Paragraph 1"
    queries = tmp_path / "queries.json"
    queries.write_text('[{"query":"authentication"}]', encoding="utf-8")
    assert main(["evaluate", str(queries), *run]) == 0
    assert json.loads(capsys.readouterr().out)["quality_blocker"]
    assert main(["search", "authentication", *run, "--run", *run[-2:]]) == 1
    assert "one ingestion run per document" in capsys.readouterr().err
    assert main(["search", "authentication", *run[:-1], "unknown"]) == 1
    assert "Unknown ingestion run" in capsys.readouterr().err


def test_binary_metric_denominators_and_cutoffs():
    from math import log2

    from regintel.retrieval.evaluation import binary_metrics

    gold = frozenset({"a", "b"})
    assert binary_metrics(["x", "a", "b"], gold, 2) == pytest.approx(
        {"precision_at_k": 0.5, "recall_at_k": 0.5, "mrr_at_k": 0.5, "ndcg_at_k": 1 / (1 + log2(3))}
    )
    assert binary_metrics(["a"], gold, 10)["precision_at_k"] == 0.1
    for ids, positive in [(["a", "a"], gold), ([], frozenset())]:
        with pytest.raises(ValueError):
            binary_metrics(ids, positive, 1)
