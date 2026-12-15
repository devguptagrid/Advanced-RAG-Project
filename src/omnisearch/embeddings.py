"""Encode document chunks and search queries for dense retrieval."""

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from sentence_transformers import SentenceTransformer

from omnisearch.models import Chunk


DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class SentenceTransformerEmbedder:
    """Reuse one model to produce unit-length vectors for cosine search."""

    def __init__(
        self,
        model_name: str = DEFAULT_EMBEDDING_MODEL,
        *,
        device: str = "cpu",
        batch_size: int = 32,
    ) -> None:
        if batch_size < 1:
            raise ValueError("Embedding batch size must be at least 1.")

        self._model = SentenceTransformer(model_name, device=device)
        dimension = self._model.get_embedding_dimension()
        if dimension is None:
            raise ValueError(f"Could not determine embedding dimension for {model_name!r}.")
        self._dimension = dimension
        self._batch_size = batch_size

    @property
    def dimension(self) -> int:
        """Return the number of values in each embedding."""
        return self._dimension

    def embed_chunks(self, chunks: Sequence[Chunk]) -> NDArray[np.float32]:
        """Return one matrix row per chunk, in the original order."""
        if len(chunks) == 0:
            return np.empty((0, self.dimension), dtype=np.float32)
        return self._encode([chunk.text for chunk in chunks])

    def embed_query(self, query: str) -> NDArray[np.float32]:
        """Return a single query vector."""
        query = query.strip()
        if not query:
            raise ValueError("Search query must contain text.")
        return self._encode([query])[0]

    def _encode(self, texts: list[str]) -> NDArray[np.float32]:
        embeddings = self._model.encode(
            texts,
            batch_size=self._batch_size,
            show_progress_bar=False,
            convert_to_numpy=True,
            normalize_embeddings=True,
        )
        return np.ascontiguousarray(embeddings, dtype=np.float32)
