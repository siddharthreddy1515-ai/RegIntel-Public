"""In-memory sparse retrieval over provenance-bearing ingestion chunks."""

from collections import Counter, defaultdict
from collections.abc import Iterable
from dataclasses import dataclass
from math import log, log1p, sqrt
from typing import Literal

from regintel.ingestion.models import Chunk
from regintel.ingestion.text import normalize_text, tokenize

Method = Literal["and", "or", "tfidf", "bm25"]
METHODS = ("and", "or", "tfidf", "bm25")
BM25_K1 = 1.5
BM25_B = 0.75


def terms(text: str) -> list[str]:
    return [
        token.value
        for token in tokenize(normalize_text(text))
        if any(character.isalnum() for character in token.value)
    ]


@dataclass(frozen=True)
class SearchHit:
    chunk: Chunk
    score: float


class SparseIndex:
    def __init__(self, chunks: Iterable[Chunk]) -> None:
        self._chunks: dict[str, Chunk] = {}
        self._forward: dict[str, Counter[str]] = {}
        self._postings: dict[str, dict[str, int]] = defaultdict(dict)
        self._lengths: dict[str, int] = {}
        for chunk in chunks:
            key = chunk.chunk_id
            if key in self._chunks:
                raise ValueError(f"Duplicate chunk ID: {key}")
            self._chunks[key] = chunk
            counts = Counter(terms(chunk.text))
            self._forward[key] = counts
            self._lengths[key] = counts.total()
            for term, count in counts.items():
                self._postings[term][key] = count
        size = len(self._chunks)
        self._average_length = sum(self._lengths.values()) / size if size else 0.0
        self._tfidf = {
            term: 1 + log((size + 1) / (len(posting) + 1))
            for term, posting in self._postings.items()
        }
        self._bm25 = {
            term: log1p((size - len(posting) + 0.5) / (len(posting) + 0.5))
            for term, posting in self._postings.items()
        }
        self._norms = {
            key: sqrt(sum((counts[t] * self._tfidf[t]) ** 2 for t in sorted(counts)))
            for key, counts in self._forward.items()
        }

    @property
    def vocabulary(self) -> tuple[str, ...]:
        return tuple(sorted(self._postings))

    @property
    def chunk_ids(self) -> frozenset[str]:
        return frozenset(self._chunks)

    def term_frequencies(self, chunk_id: str) -> dict[str, int]:
        return dict(self._forward[chunk_id])

    def postings(self, term: str) -> tuple[tuple[str, int], ...]:
        """Return (chunk ID, term frequency) pairs for one preprocessed term."""
        return tuple(sorted(self._postings.get(term, {}).items()))

    def search(self, query: str, method: Method = "bm25", *, limit: int = 10) -> list[SearchHit]:
        if method not in METHODS:
            raise ValueError(f"Unknown retrieval method: {method}")
        if limit < 1:
            raise ValueError("limit must be positive")
        counts = Counter(terms(query))
        known = sorted(counts.keys() & self._postings.keys())
        if not known or (method == "and" and len(known) != len(counts)):
            return []

        scores: dict[str, float] = defaultdict(float)
        if method in ("and", "or"):
            for term in known:
                for key in self._postings[term]:
                    scores[key] += 1
            scores = {
                key: 1.0 for key, count in scores.items() if method == "or" or count == len(known)
            }
        elif method == "tfidf":
            weights = {term: counts[term] * self._tfidf[term] for term in known}
            query_norm = sqrt(sum(weight**2 for weight in weights.values()))
            for term, weight in weights.items():
                for key, frequency in self._postings[term].items():
                    scores[key] += weight * frequency * self._tfidf[term]
            for key in scores:
                scores[key] /= query_norm * self._norms[key]
        else:
            for term in known:
                for key, frequency in self._postings[term].items():
                    length_ratio = self._lengths[key] / self._average_length
                    saturation = BM25_K1 * (1 - BM25_B + BM25_B * length_ratio)
                    scores[key] += (
                        counts[term]
                        * self._bm25[term]
                        * frequency
                        * (BM25_K1 + 1)
                        / (frequency + saturation)
                    )
        ranked = sorted(scores, key=lambda key: (-scores[key], key))[:limit]
        return [SearchHit(self._chunks[key], scores[key]) for key in ranked]
