"""Independent retrieval modes and deterministic rank fusion over one corpus."""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from math import isfinite
from typing import Literal

from regintel.ingestion.models import Chunk
from regintel.retrieval import SearchHit, SparseIndex
from regintel.retrieval.dense import DenseIndex
from regintel.retrieval.embeddings import Embedder

HybridMode = Literal["tfidf", "bm25", "dense", "hybrid", "reranked"]
HYBRID_MODES = ("tfidf", "bm25", "dense", "hybrid", "reranked")
Reranker = Callable[[str, list[str]], Sequence[float]]
RRF_K = 60
DEFAULT_CANDIDATES = 20
RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L2-v2"
RERANKER_REVISION = "1b5cd67b15209f24824c50370e0397743aa9b787"


class CrossEncoderReranker:
    def __init__(self, *, offline: bool = False):
        try:
            from sentence_transformers import CrossEncoder
        except ImportError as exc:
            raise ValueError("Install the dense extra to enable the cross-encoder") from exc
        self.model = CrossEncoder(
            RERANKER_MODEL,
            revision=RERANKER_REVISION,
            device="cpu",
            trust_remote_code=False,
            local_files_only=offline,
            model_kwargs={"use_safetensors": True},
        )

    def __call__(self, query: str, texts: list[str]) -> list[float]:
        pairs = [(query, text) for text in texts]
        tokenizer = self.model.tokenizer
        encoded = tokenizer([query] * len(texts), texts, truncation=False, verbose=False)
        if any(len(ids) > self.model.max_seq_length for ids in encoded["input_ids"]):
            raise ValueError("Query and passage exceed the reranker token limit")
        return self.model.predict(pairs, show_progress_bar=False).tolist()


@dataclass(frozen=True)
class MetadataFilter:
    document_id: str | None = None
    version_id: str | None = None
    source_url: str | None = None
    kind: str | None = None

    def matches(self, chunk: Chunk) -> bool:
        fields = (
            (self.document_id, chunk.document_id),
            (self.version_id, chunk.version_id),
            (self.source_url, str(chunk.source.source_url)),
            (self.kind, chunk.source.kind),
        )
        return all(expected is None or expected == actual for expected, actual in fields)


def reciprocal_rank_fusion(*rankings: list[SearchHit], k: int = RRF_K) -> list[SearchHit]:
    if k < 1:
        raise ValueError("RRF k must be positive")
    scores: dict[str, float] = {}
    chunks: dict[str, Chunk] = {}
    for ranking in rankings:
        seen = set()
        for position, hit in enumerate(ranking, 1):
            key = hit.chunk.chunk_id
            if key in seen:
                raise ValueError(f"Duplicate chunk in a ranking: {key}")
            seen.add(key)
            scores[key] = scores.get(key, 0.0) + 1 / (k + position)
            chunks[key] = hit.chunk
    return [
        SearchHit(chunks[key], scores[key])
        for key in sorted(scores, key=lambda key: (-scores[key], key))
    ]


class HybridRetriever:
    def __init__(
        self,
        index: DenseIndex,
        embedder: Embedder | None = None,
        reranker: Reranker | None = None,
        *,
        filters: MetadataFilter | None = None,
    ):
        self.index, self.embedder, self.reranker = index, embedder, reranker
        self.chunks = tuple(
            chunk for chunk in index.chunks if filters is None or filters.matches(chunk)
        )
        self.chunk_ids = frozenset(chunk.chunk_id for chunk in self.chunks)
        self.sparse = SparseIndex(self.chunks)

    def search(
        self,
        query: str,
        mode: HybridMode = "hybrid",
        *,
        limit: int = 10,
        candidates: int = DEFAULT_CANDIDATES,
    ) -> list[SearchHit]:
        if limit < 1 or candidates < 1 or mode not in HYBRID_MODES:
            raise ValueError("Search requires a supported mode and positive limits")
        if not query.strip() or not self.chunks:
            return []
        if mode in ("tfidf", "bm25"):
            return self.sparse.search(query, mode, limit=limit)
        if self.embedder is None:
            raise ValueError("Dense retrieval requires an embedding model")
        depth = limit if mode == "dense" else max(candidates, limit)
        dense = self.index.search_text(
            query, self.embedder, limit=depth, allowed_ids=self.chunk_ids
        )
        if mode == "dense":
            return dense
        fused = reciprocal_rank_fusion(self.sparse.search(query, "bm25", limit=depth), dense)
        if mode == "hybrid":
            return fused[:limit]
        if self.reranker is None:
            raise ValueError("Reranked retrieval requires a cross-encoder")
        pool = fused[:depth]
        scores = self.reranker(query, [hit.chunk.text for hit in pool])
        if len(scores) != len(pool) or not all(isfinite(score) for score in scores):
            raise ValueError("Reranker returned invalid scores")
        ranked = [
            SearchHit(hit.chunk, float(score)) for hit, score in zip(pool, scores, strict=True)
        ]
        return sorted(ranked, key=lambda hit: (-hit.score, hit.chunk.chunk_id))[:limit]
