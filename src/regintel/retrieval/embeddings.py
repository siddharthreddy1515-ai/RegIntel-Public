"""Pinned Sentence Transformers models for CPU inference."""

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray


@dataclass(frozen=True)
class EmbeddingModel:
    repository: str
    revision: str
    dimension: int = 384


MODELS = {
    "minilm-l3": EmbeddingModel(
        "sentence-transformers/paraphrase-MiniLM-L3-v2",
        "4ca70771034acceecb2e72475f72050fcdde4ddc",
    ),
    "minilm-l6": EmbeddingModel(
        "sentence-transformers/all-MiniLM-L6-v2",
        "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    ),
}
DEFAULT_MODEL = "minilm-l6"
DEFAULT_BATCH_SIZE = 16


class Embedder(Protocol):
    model: EmbeddingModel

    def encode(self, texts: list[str]) -> NDArray[np.float32]: ...


class SentenceTransformerEmbedder:
    def __init__(
        self,
        model: EmbeddingModel,
        *,
        batch_size: int = DEFAULT_BATCH_SIZE,
        threads: int = 2,
        offline: bool = False,
    ) -> None:
        if batch_size < 1 or threads < 1:
            raise ValueError("batch_size and threads must be positive")
        try:
            import torch
            from sentence_transformers import SentenceTransformer
        except ImportError as exc:
            raise ValueError("Install embedding inference with uv sync --extra dense") from exc
        torch.set_num_threads(threads)
        self.model = model
        self.batch_size = batch_size
        self.encoder = SentenceTransformer(
            model.repository,
            revision=model.revision,
            device="cpu",
            trust_remote_code=False,
            local_files_only=offline,
            model_kwargs={"use_safetensors": True},
        )
        if self.encoder.get_embedding_dimension() != model.dimension:
            raise ValueError("Unexpected embedding dimension from model")

    @property
    def max_tokens(self) -> int:
        return min(self.encoder.max_seq_length, self.encoder.tokenizer.model_max_length)

    def token_lengths(self, texts: list[str]) -> list[int]:
        tokens = self.encoder.tokenizer(
            [text.strip() for text in texts],
            truncation=False,
            verbose=False,
        )
        return [len(ids) for ids in tokens["input_ids"]]

    def encode(self, texts: list[str]) -> NDArray[np.float32]:
        if not texts:
            return np.empty((0, self.model.dimension), dtype=np.float32)
        for start in range(0, len(texts), self.batch_size):
            if any(
                n > self.max_tokens
                for n in self.token_lengths(texts[start : start + self.batch_size])
            ):
                raise ValueError(f"Embedding input exceeds {self.max_tokens} model tokens")
        return self.encoder.encode(
            texts,
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=False,
            show_progress_bar=False,
        )
