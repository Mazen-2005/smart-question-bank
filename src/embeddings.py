"""Local semantic embedding generation and NumPy .npz caching."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np

from config.settings import EMBEDDING_MODEL, EMBEDDINGS_CACHE_PATH, PROJECT_ROOT


def _resolve_cache_path(cache_path: Optional[Union[str, Path]] = None) -> Path:
    """Resolve relative cache paths against PROJECT_ROOT while preserving absolute paths."""
    raw = Path(cache_path) if cache_path is not None else Path(EMBEDDINGS_CACHE_PATH)
    if not raw.is_absolute():
        return (PROJECT_ROOT / raw).resolve()
    return raw


class EmbeddingManager:
    """Lazy-loaded SentenceTransformer wrapper with ID-indexed .npz disk caching."""

    def __init__(
        self,
        model_name: str = EMBEDDING_MODEL,
        cache_path: Optional[Union[str, Path]] = None,
        batch_size: int = 64,
    ) -> None:
        self.model_name = model_name
        self.cache_path = _resolve_cache_path(cache_path)
        self.batch_size = batch_size
        self._model: Any = None

    @property
    def model(self) -> Any:
        """Lazily load the SentenceTransformer model on first encoding request."""
        if self._model is None:
            os.environ.setdefault("USE_TF", "0")
            os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
            from sentence_transformers import SentenceTransformer

            self._model = SentenceTransformer(self.model_name)
        return self._model

    def load_cache(self) -> Dict[int, np.ndarray]:
        """Load cached embeddings from disk as a mapping of question_id -> vector."""
        if not self.cache_path.exists():
            return {}

        with np.load(self.cache_path) as data:
            ids = data["ids"]
            embeddings = data["embeddings"]

        if ids.size == 0:
            return {}

        return {
            int(q_id): np.asarray(vec, dtype=np.float32)
            for q_id, vec in zip(ids.tolist(), embeddings)
        }

    def save_cache(self, id_to_embedding: Mapping[int, np.ndarray]) -> None:
        """Persist question_id -> embedding mapping to the .npz cache file."""
        self.cache_path.parent.mkdir(parents=True, exist_ok=True)

        if not id_to_embedding:
            np.savez(
                self.cache_path,
                ids=np.empty((0,), dtype=np.int64),
                embeddings=np.empty((0, 0), dtype=np.float32),
            )
            return

        sorted_ids = sorted(int(q_id) for q_id in id_to_embedding.keys())
        ids_array = np.asarray(sorted_ids, dtype=np.int64)
        embeddings_matrix = np.vstack(
            [np.asarray(id_to_embedding[q_id], dtype=np.float32) for q_id in sorted_ids]
        ).astype(np.float32, copy=False)

        np.savez(self.cache_path, ids=ids_array, embeddings=embeddings_matrix)

    def _encode_texts(
        self, texts: Sequence[str], *, normalize_embeddings: bool = True
    ) -> np.ndarray:
        """Encode a list of texts into a float32 2D embedding matrix."""
        vectors = self.model.encode(
            list(texts),
            batch_size=self.batch_size,
            convert_to_numpy=True,
            normalize_embeddings=normalize_embeddings,
            show_progress_bar=False,
        )
        arr = np.asarray(vectors, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr.reshape(1, -1)
        return arr

    def get_or_compute_embeddings(
        self,
        questions: Union[Mapping[int, str], Sequence[Tuple[int, str]]],
        *,
        normalize_embeddings: bool = True,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Return aligned (ids, embeddings) computing vectors ONLY for uncached IDs.

        Args:
            questions: Either a dict `{question_id: question_text}` or a sequence of
                `(question_id, question_text)` tuples.
            normalize_embeddings: Whether to L2-normalize newly computed vectors.

        Returns:
            Tuple of `(ids, embeddings)` aligned to the input order, where `ids` has
            shape `(N,)` (int64) and `embeddings` has shape `(N, D)` (float32).
        """
        if isinstance(questions, Mapping):
            ordered_items: List[Tuple[int, str]] = [
                (int(q_id), text) for q_id, text in questions.items()
            ]
        else:
            ordered_items = [(int(q_id), text) for q_id, text in questions]

        if not ordered_items:
            return np.empty((0,), dtype=np.int64), np.empty((0, 0), dtype=np.float32)

        cache = self.load_cache()

        missing_ids: List[int] = []
        missing_texts: List[str] = []
        seen_missing: set[int] = set()
        for q_id, text in ordered_items:
            if q_id not in cache and q_id not in seen_missing:
                missing_ids.append(q_id)
                missing_texts.append(text)
                seen_missing.add(q_id)

        if missing_ids:
            new_vectors = self._encode_texts(
                missing_texts, normalize_embeddings=normalize_embeddings
            )
            for q_id, vec in zip(missing_ids, new_vectors):
                cache[q_id] = np.asarray(vec, dtype=np.float32)
            self.save_cache(cache)

        aligned_ids = np.asarray([q_id for q_id, _ in ordered_items], dtype=np.int64)
        aligned_embeddings = np.vstack(
            [cache[q_id] for q_id, _ in ordered_items]
        ).astype(np.float32, copy=False)

        return aligned_ids, aligned_embeddings
