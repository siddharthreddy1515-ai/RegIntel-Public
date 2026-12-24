"""Exact vector search and standalone, atomically written NumPy index snapshots."""

import json
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Literal
from zipfile import BadZipFile

import numpy as np
from numpy.typing import ArrayLike, NDArray
from pydantic import TypeAdapter

from regintel.ingestion.models import Chunk
from regintel.retrieval import SearchHit
from regintel.retrieval.embeddings import Embedder, EmbeddingModel

Metric = Literal["cosine", "dot"]
METRICS = ("cosine", "dot")
INDEX_FORMAT = 1


def _vectors(values: ArrayLike, shape: tuple[int, ...]) -> NDArray[np.float32]:
    array = np.asarray(values, dtype=np.float32)
    if array.shape != shape:
        raise ValueError(f"Expected embedding shape {shape}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("Embeddings must contain only finite values")
    return array


def _unit_rows(matrix: NDArray[np.float32]) -> NDArray[np.float32]:
    norms = np.linalg.norm(matrix.astype(np.float64), axis=-1, keepdims=True)
    if np.any(norms == 0):
        raise ValueError("Zero vectors cannot be used for cosine similarity")
    return (matrix / norms).astype(np.float32)


class DenseIndex:
    def __init__(
        self,
        model: EmbeddingModel,
        chunks: tuple[Chunk, ...],
        vectors: ArrayLike,
    ) -> None:
        if type(model.dimension) is not int or model.dimension < 1:
            raise ValueError("Embedding dimension must be a positive integer")
        if len({chunk.chunk_id for chunk in chunks}) != len(chunks):
            raise ValueError("Dense index contains duplicate chunk IDs")
        self.model = model
        self.chunks = chunks
        self._raw = _vectors(vectors, (len(chunks), model.dimension)).copy()
        self._unit = _unit_rows(self._raw)

    @classmethod
    def build(cls, chunks: tuple[Chunk, ...], embedder: Embedder) -> "DenseIndex":
        return cls(embedder.model, chunks, embedder.encode([chunk.text for chunk in chunks]))

    @property
    def vector_bytes(self) -> int:
        return self._raw.nbytes + self._unit.nbytes

    def search(
        self,
        query: ArrayLike,
        metric: Metric = "cosine",
        *,
        limit: int = 10,
        allowed_ids: frozenset[str] | None = None,
    ) -> list[SearchHit]:
        if limit < 1:
            raise ValueError("limit must be positive")
        if metric not in METRICS:
            raise ValueError(f"Unknown dense metric: {metric}")
        vector = _vectors(query, (self.model.dimension,))
        with np.errstate(over="ignore", invalid="ignore"):
            scores = self._unit @ _unit_rows(vector) if metric == "cosine" else self._raw @ vector
        if not np.isfinite(scores).all():
            raise ValueError("Similarity computation produced non-finite scores")
        ranked = sorted(
            (
                i
                for i, chunk in enumerate(self.chunks)
                if allowed_ids is None or chunk.chunk_id in allowed_ids
            ),
            key=lambda i: (-scores[i], self.chunks[i].chunk_id),
        )[:limit]
        return [SearchHit(self.chunks[i], float(scores[i])) for i in ranked]

    def search_text(
        self,
        query: str,
        embedder: Embedder,
        metric: Metric = "cosine",
        *,
        limit: int = 10,
        allowed_ids: frozenset[str] | None = None,
    ) -> list[SearchHit]:
        if embedder.model != self.model:
            raise ValueError("Query encoder must match the index model and revision")
        if limit < 1 or metric not in METRICS:
            raise ValueError("Search requires a positive limit and a supported metric")
        if not query.strip():
            return []
        batch = _vectors(embedder.encode([query]), (1, self.model.dimension))
        return self.search(batch[0], metric, limit=limit, allowed_ids=allowed_ids)

    def save(self, path: Path) -> None:
        metadata = json.dumps(
            {
                "format": INDEX_FORMAT,
                "model": asdict(self.model),
                "chunks": [chunk.model_dump(mode="json") for chunk in self.chunks],
            }
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = Path(handle.name)
        try:
            with temporary.open("wb") as handle:
                np.savez(handle, metadata=np.array(metadata), vectors=self._raw)
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)

    @classmethod
    def load(cls, path: Path) -> "DenseIndex":
        try:
            with np.load(path, allow_pickle=False) as archive:
                metadata = json.loads(archive["metadata"].item())
                if metadata["format"] != INDEX_FORMAT:
                    raise ValueError("Unsupported dense index format")
                model = EmbeddingModel(**metadata["model"])
                chunks = TypeAdapter(tuple[Chunk, ...]).validate_python(metadata["chunks"])
                return cls(model, chunks, archive["vectors"])
        except (KeyError, TypeError, AttributeError, EOFError, BadZipFile) as exc:
            raise ValueError(f"Invalid dense index: {path}") from exc
