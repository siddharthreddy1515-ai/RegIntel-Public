import io
import json
import os
from pathlib import Path
from urllib.error import HTTPError

import pytest
from test_dense_retrieval import MODEL, StubEncoder

from regintel.ingestion.pipeline import ingest
from regintel.retrieval import SearchHit
from regintel.retrieval.dense import DenseIndex
from regintel.retrieval.embeddings import MODELS, SentenceTransformerEmbedder
from regintel.retrieval.evaluation import QueryCase, evaluate_modes
from regintel.retrieval.grounded import (
    Claim,
    Draft,
    OpenAIProvider,
    ProviderError,
    build_context,
    generate_grounded,
)
from regintel.retrieval.hybrid import (
    HYBRID_MODES,
    CrossEncoderReranker,
    HybridRetriever,
    MetadataFilter,
    reciprocal_rank_fusion,
)
from regintel.retrieval.model_chunks import model_chunks
from regintel.storage import IngestionStore, load_retrieval_documents


@pytest.fixture
def corpus(tmp_path, source):
    path = tmp_path / "fixture.html"
    path.write_text(
        "<h1>Access</h1><p>Synthetic policy requires authentication for all users.</p>"
        "<h2>Exceptions</h2><p>Synthetic exceptions require written approval.</p>",
        encoding="utf-8",
    )
    database = tmp_path / "source.db"
    with IngestionStore(database) as store:
        run = ingest(path, source, store)
    return load_retrieval_documents(database, [(run.version_id, run.processing_id)])


def verify_coverage(documents, chunks, encoder):
    assert chunks == model_chunks(documents, encoder)
    assert all(chunk.token_count <= encoder.max_tokens for chunk in chunks)
    assert encoder.token_lengths([chunk.text for chunk in chunks]) == [
        chunk.token_count for chunk in chunks
    ]
    for doc in documents:
        for segment in doc.segments:
            pieces = [
                c
                for c in chunks
                if c.version_id == doc.version_id and c.spans[0].segment_index == segment.index
            ]
            start = 0
            for piece in pieces:
                (span,) = piece.spans
                assert span.start == start
                assert piece.text == segment.normalized_text[span.start : span.end]
                assert piece.source == doc.source
                assert span.page == segment.page and span.section == segment.section
                start = span.end
            assert start == len(segment.normalized_text)


def test_model_chunks_preserve_sections_and_all_normalized_text(corpus):
    encoder = StubEncoder(MODEL)
    chunks = model_chunks(corpus, encoder)
    assert len(chunks) > len(corpus[0].segments)
    verify_coverage(corpus, chunks, encoder)


def test_rrf_hand_computed_and_deterministic(corpus):
    a, b, c, *_ = model_chunks(corpus, StubEncoder(MODEL))
    first = [SearchHit(a, 1.0), SearchHit(b, 0.1)]
    second = [SearchHit(c, -1.0), SearchHit(b, -9.0)]
    fused = reciprocal_rank_fusion(first, second, k=2)
    assert [hit.chunk for hit in fused] == [b, *sorted((a, c), key=lambda x: x.chunk_id)]
    assert [hit.score for hit in fused] == pytest.approx([2 / 4, 1 / 3, 1 / 3])
    assert reciprocal_rank_fusion(first, second) == reciprocal_rank_fusion(second, first)


def test_filters_reranking_and_all_evaluation_modes(corpus):
    encoder = StubEncoder(MODEL)
    a, b, *_ = model_chunks(corpus, encoder)
    blocked = a.model_copy(
        update={
            "chunk_id": "excluded",
            "document_id": "excluded",
            "source": a.source.model_copy(update={"kind": "reference"}),
        }
    )
    index = DenseIndex(MODEL, (a, b, blocked), [[0, 1], [1, 0], [1, 1]])
    seen = []

    def reranker(query, texts):
        seen.extend(texts)
        return [float(text == a.text) for text in texts]

    retriever = HybridRetriever(
        index,
        encoder,
        reranker,
        filters=MetadataFilter(
            document_id=a.document_id,
            source_url=str(a.source.source_url),
            kind="synthetic_fixture",
            version_id=a.version_id,
        ),
    )
    query = "Synthetic access"
    assert retriever.search(query, "reranked", limit=1)[0].chunk == a
    assert len(seen) == 2
    for mode in HYBRID_MODES:
        hits = retriever.search(query, mode)
        assert hits and all(hit.chunk in (a, b) for hit in hits)
    assert HybridRetriever(index, filters=MetadataFilter(version_id="unknown")).search(query) == []
    report = evaluate_modes(
        retriever.chunk_ids,
        [QueryCase(query=query)],
        {mode: lambda q, k, mode=mode: retriever.search(q, mode, limit=k) for mode in HYBRID_MODES},
        repetitions=1,
    )
    assert tuple(report["methods"]) == HYBRID_MODES
    assert all(row["quality"] is None for row in report["methods"].values())


def test_grounding_citations_abstention_and_budget(corpus):
    chunks = model_chunks(corpus, StubEncoder(MODEL))
    hits = [SearchHit(c, 1) for c in chunks]
    assert not build_context(hits, max_characters=1)
    assert generate_grounded("Question", [], lambda *_: pytest.fail("provider called")).status == (
        "INSUFFICIENT_EVIDENCE"
    )
    assert (
        generate_grounded(
            "Question",
            hits,
            lambda *_: Draft(
                insufficient_evidence=True,
                claims=[],
            ),
        ).status
        == "INSUFFICIENT_EVIDENCE"
    )

    def draft(source_id, excerpt):
        return Draft(
            insufficient_evidence=False,
            claims=[
                Claim(answer="Synthetic answer", source_id=source_id, excerpt=excerpt),
            ],
        )

    assert generate_grounded("Question", hits, lambda *_: draft("S99", chunks[0].text)).status == (
        "INSUFFICIENT_EVIDENCE"
    )
    assert generate_grounded("Question", hits, lambda *_: draft("S1", "fabricated")).status == (
        "INSUFFICIENT_EVIDENCE"
    )
    result = generate_grounded("Question", hits, lambda *_: draft("S1", chunks[0].text))
    assert result.status == "ANSWERED"
    (citation,) = result.citations
    assert citation.spans == chunks[0].spans and citation.source == chunks[0].source


def test_openai_structured_output_and_http_error(monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    provider = OpenAIProvider("fixture-model")
    with pytest.raises(ProviderError, match="OPENAI_API_KEY"):
        provider("Test", [])
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-test-key")

    def response(request, *, timeout):
        payload = json.loads(request.data)
        assert not payload["store"] and payload["text"]["format"]["strict"]
        assert payload["model"] == "fixture-model" and timeout == 30
        return io.BytesIO(
            json.dumps(
                {
                    "status": "completed",
                    "output": [
                        {
                            "type": "message",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": Draft(
                                        insufficient_evidence=True, claims=[]
                                    ).model_dump_json(),
                                }
                            ],
                        }
                    ],
                }
            ).encode()
        )

    monkeypatch.setattr("regintel.retrieval.grounded.urlopen", response)
    assert provider("Test", []).insufficient_evidence

    def rate_limited(request, *, timeout):
        raise HTTPError(request.full_url, 429, "Synthetic rate limit", {}, None)

    monkeypatch.setattr("regintel.retrieval.grounded.urlopen", rate_limited)
    with pytest.raises(ProviderError, match="HTTP 429"):
        provider("Test", [])


@pytest.mark.skipif(
    os.environ.get("REGINTEL_HYBRID_MODELS") != "1",
    reason="Opt in after caching both embedders and the reranker",
)
def test_real_model_chunk_coverage_and_reranking():
    report = json.loads(Path("evaluation/phase1_results.json").read_text(encoding="utf-8"))
    runs = [
        (r["version_id"], r["processing_id"])
        for source in report["sources"]
        for r in source["strategies"]
        if r["configuration"]["strategy"] == "structure"
    ]
    corpus = load_retrieval_documents(Path("data/processed/regintel.db"), runs)
    for model in MODELS.values():
        encoder = SentenceTransformerEmbedder(model, offline=True)
        chunks = model_chunks(corpus, encoder)
        verify_coverage(corpus, chunks, encoder)
        with pytest.raises(ValueError, match="exceeds"):
            encoder.encode(["authentication " * (encoder.max_tokens + 1)])
    reranker = CrossEncoderReranker(offline=True)
    retrieval = HybridRetriever(DenseIndex.build(chunks, encoder), encoder, reranker)
    hits = retrieval.search("identity management", "reranked", limit=3, candidates=5)
    assert len(hits) == 3
    assert all(hit.chunk in chunks and hit.chunk.spans for hit in hits)
