import json
import os
import re
from dataclasses import replace
from math import sqrt
from types import SimpleNamespace

import numpy as np
import pytest

from regintel import cli
from regintel.ingestion.models import Chunk, SourceSpan
from regintel.ingestion.pipeline import ingest
from regintel.retrieval.dense import DenseIndex
from regintel.retrieval.embeddings import MODELS, EmbeddingModel, SentenceTransformerEmbedder
from regintel.storage import IngestionStore

MODEL = EmbeddingModel("synthetic-test", "fixture", 2)


@pytest.fixture
def chunks(source):
    return tuple(
        Chunk(
            chunk_id=key,
            document_id="test",
            version_id="v",
            processing_id="p",
            ordinal=i,
            text="Synthetic fixture",
            token_count=2,
            source=source,
            spans=(SourceSpan(segment_index=i, start=0, end=17, section="Synthetic"),),
        )
        for i, key in enumerate(("b", "a", "c", "d"))
    )


def test_exact_scores_order_and_tie_break(chunks):
    index = DenseIndex(MODEL, chunks, [[2, 1], [2, 1], [1, 0], [-1, 0]])
    cosine = index.search([1, 0])
    dot = index.search([1, 0], "dot")
    assert [hit.chunk.chunk_id for hit in cosine] == ["c", "a", "b", "d"]
    assert [hit.score for hit in cosine] == pytest.approx([1, 2 / sqrt(5), 2 / sqrt(5), -1])
    assert [hit.chunk.chunk_id for hit in dot] == ["a", "b", "c", "d"]
    assert [hit.score for hit in dot] == [2, 2, 1, -1]
    assert index.search([1, 0], limit=1) == cosine[:1]
    assert DenseIndex(MODEL, (), np.empty((0, 2))).search([1, 0]) == []


@pytest.mark.parametrize("vectors", [[], [[1, 2, 3]], [[float("nan"), 2]], [[0, 0]]])
def test_rejects_invalid_document_vectors(chunks, vectors):
    with pytest.raises(ValueError):
        DenseIndex(MODEL, chunks[:1], vectors)


@pytest.mark.parametrize("query", [[1], [[1, 2]], [float("inf"), 1], [0, 0]])
def test_rejects_invalid_query_vectors(chunks, query):
    with pytest.raises(ValueError):
        DenseIndex(MODEL, chunks[:1], [[1, 2]]).search(query)


def test_snapshot_roundtrip_and_invalid_storage(tmp_path, chunks):
    path = tmp_path / "index.npz"
    original = DenseIndex(MODEL, chunks, [[1, 1], [2, 1], [1, 0], [-1, 0]])
    original.save(path)
    loaded = DenseIndex.load(path)
    assert loaded.model == MODEL
    assert loaded.chunks == chunks
    for metric in ("cosine", "dot"):
        assert loaded.search([1, 1], metric) == original.search([1, 1], metric)
    with pytest.raises(ValueError, match="duplicate"):
        DenseIndex(MODEL, (chunks[0], chunks[0]), [[1, 1], [1, 1]])
    np.savez(path, metadata=np.array('{"format":59}'), vectors=np.array([[1, 2]]))
    with pytest.raises(ValueError, match="Unsupported"):
        DenseIndex.load(path)


class StubEncoder:
    """Deterministic synthetic vectors for offline wiring checks."""

    def __init__(self, model, **kwargs):
        self.model = model
        self.encoder = SimpleNamespace(tokenizer=StubTokenizer())
        self.max_tokens = 5

    def token_lengths(self, texts):
        return [len(text.split()) + 2 for text in texts]

    def encode(self, texts):
        return np.ones((len(texts), self.model.dimension), dtype=np.float32)


class StubTokenizer:
    is_fast = True

    def num_special_tokens_to_add(self, *, pair):
        return 2

    def __call__(self, text, **kwargs):
        return {"offset_mapping": [match.span() for match in re.finditer(r"\S+", text)]}


def test_search_rejects_wrong_encoder_revision(chunks):
    index = DenseIndex.build(chunks, StubEncoder(MODEL))
    with pytest.raises(ValueError, match="match the index model"):
        index.search_text("fixture", StubEncoder(replace(MODEL, revision="other")))
    assert index.search_text("  ", StubEncoder(MODEL)) == []


def test_cli_build_search_keeps_provenance(tmp_path, source, monkeypatch, capsys):
    monkeypatch.setattr(cli, "SentenceTransformerEmbedder", StubEncoder)
    path = tmp_path / "fixture.txt"
    path.write_text("SYNTHETIC evidence", encoding="utf-8")
    database = tmp_path / "ingest.db"
    with IngestionStore(database) as store:
        run = ingest(path, source, store)
    index = tmp_path / "index.npz"
    assert (
        cli.main(
            [
                "dense-build",
                str(index),
                "--database",
                str(database),
                "--run",
                run.version_id,
                run.processing_id,
                "--offline",
            ]
        )
        == 0
    )
    assert json.loads(capsys.readouterr().out)["chunks"] == 1
    assert cli.main(["dense-search", str(index), "evidence", "--offline", "--metric", "dot"]) == 0
    (hit,) = json.loads(capsys.readouterr().out)
    assert hit["chunk"]["version_id"] == run.version_id
    assert hit["chunk"]["processing_id"].startswith("embed_")
    assert hit["chunk"]["source"]["source_url"] == str(source.source_url)
    assert hit["chunk"]["spans"][0]["section"] == "Paragraph 1"


@pytest.mark.skipif(
    os.environ.get("REGINTEL_DENSE_MODELS") != "1",
    reason="Enable with REGINTEL_DENSE_MODELS=1 after caching both public models",
)
@pytest.mark.parametrize("model", MODELS.values())
def test_cached_cpu_models_embed_index_and_query(model, chunks, tmp_path):
    encoder = SentenceTransformerEmbedder(model, offline=True)
    index = DenseIndex.build(chunks, encoder)
    index.save(tmp_path / "index.npz")
    hits = DenseIndex.load(tmp_path / "index.npz").search_text("fixture", encoder, limit=1)
    assert len(hits) == 1
    assert -1.00001 <= hits[0].score <= 1.00001
