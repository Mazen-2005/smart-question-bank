"""Semantic similarity engine and duplicate pair persistence helpers."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
from sqlalchemy import select
from sqlalchemy.orm import joinedload

from config.settings import SIMILARITY_THRESHOLD
from src.database import (
    Question,
    SimilarityPair,
    create_similarity_pair,
    get_all_questions,
    get_session,
    init_db,
    update_question,
    update_similarity_pair_status,
)
from src.embeddings import EmbeddingManager


def compute_similarity_matrix(embeddings: np.ndarray) -> np.ndarray:
    """Compute the N x N pairwise cosine similarity matrix for question embeddings."""
    arr = np.asarray(embeddings, dtype=np.float32)
    if arr.size == 0 or arr.shape[0] == 0:
        return np.empty((0, 0), dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    return cosine_similarity(arr)


def find_similar_pairs(
    question_ids: Union[Sequence[int], np.ndarray],
    embeddings: np.ndarray,
    threshold: Optional[float] = None,
) -> List[Tuple[int, int, float]]:
    """Find upper-triangle (i < j) pairs with cosine similarity >= threshold.

    Returns canonicalized tuples `(question_a_id, question_b_id, similarity_score)`
    with `question_a_id < question_b_id`, sorted descending by similarity score.
    """
    cutoff = SIMILARITY_THRESHOLD if threshold is None else float(threshold)
    ids = [int(q_id) for q_id in question_ids]
    n = len(ids)

    if n < 2:
        return []

    sim_matrix = compute_similarity_matrix(embeddings)
    if sim_matrix.shape[0] != n:
        raise ValueError(
            f"Length mismatch: {n} question IDs vs {sim_matrix.shape[0]} embeddings."
        )

    upper_i, upper_j = np.triu_indices(n, k=1)
    scores = sim_matrix[upper_i, upper_j]
    above_mask = scores >= cutoff

    pairs: List[Tuple[int, int, float]] = []
    for idx_i, idx_j, score in zip(
        upper_i[above_mask].tolist(),
        upper_j[above_mask].tolist(),
        scores[above_mask].tolist(),
    ):
        qid_i = ids[idx_i]
        qid_j = ids[idx_j]
        if qid_i == qid_j:
            continue
        a_id, b_id = (qid_i, qid_j) if qid_i < qid_j else (qid_j, qid_i)
        pairs.append((a_id, b_id, min(1.0, float(score))))

    pairs.sort(key=lambda item: item[2], reverse=True)
    return pairs


def detect_and_store_duplicates(
    question_ids: Union[Sequence[int], np.ndarray],
    embeddings: np.ndarray,
    threshold: Optional[float] = None,
    database_url: Optional[str] = None,
) -> List[SimilarityPair]:
    """Detect similar pairs above threshold and upsert them into `similarity_pairs`."""
    init_db(database_url)
    flagged = find_similar_pairs(question_ids, embeddings, threshold=threshold)
    if not flagged:
        return []

    stored_pairs: List[SimilarityPair] = []
    with get_session(database_url) as session:
        for a_id, b_id, score in flagged:
            pair = create_similarity_pair(
                session,
                question_a_id=a_id,
                question_b_id=b_id,
                similarity_score=score,
                status="pending",
            )
            stored_pairs.append(pair)
    return stored_pairs


def run_similarity_detection(
    database_url: Optional[str] = None,
    cache_path: Optional[Union[str, Path]] = None,
    threshold: Optional[float] = None,
    embedding_manager: Optional[EmbeddingManager] = None,
    include_duplicates: bool = False,
) -> List[SimilarityPair]:
    """End-to-end helper: fetch DB questions, embed uncached ones, and store similar pairs."""
    init_db(database_url)
    with get_session(database_url) as session:
        questions = get_all_questions(session, include_duplicates=include_duplicates)

    if len(questions) < 2:
        return []

    manager = embedding_manager or EmbeddingManager(cache_path=cache_path)
    q_items = [(q.id, q.question_text) for q in questions]
    ids, embeddings = manager.get_or_compute_embeddings(q_items)
    return detect_and_store_duplicates(
        ids, embeddings, threshold=threshold, database_url=database_url
    )


def get_flagged_pairs_with_text(
    database_url: Optional[str] = None,
    *,
    status: Optional[str] = None,
    min_score: Optional[float] = None,
) -> List[Dict[str, Any]]:
    """Fetch flagged similarity pairs along with full texts and metadata for both questions."""
    init_db(database_url)
    with get_session(database_url) as session:
        stmt = (
            select(SimilarityPair)
            .options(
                joinedload(SimilarityPair.question_a),
                joinedload(SimilarityPair.question_b),
            )
            .order_by(SimilarityPair.similarity_score.desc())
        )
        if status is not None:
            stmt = stmt.where(SimilarityPair.status == status)
        if min_score is not None:
            stmt = stmt.where(SimilarityPair.similarity_score >= min_score)

        rows = session.execute(stmt).scalars().all()
        return [
            {
                "pair_id": pair.id,
                "question_a_id": pair.question_a_id,
                "question_a_text": pair.question_a.question_text,
                "question_a_topic": pair.question_a.topic or "Unclassified",
                "question_a_difficulty": pair.question_a.difficulty or "Unclassified",
                "question_a_usage_count": int(pair.question_a.usage_count),
                "question_a_is_duplicate": pair.question_a.is_duplicate,
                "question_b_id": pair.question_b_id,
                "question_b_text": pair.question_b.question_text,
                "question_b_topic": pair.question_b.topic or "Unclassified",
                "question_b_difficulty": pair.question_b.difficulty or "Unclassified",
                "question_b_usage_count": int(pair.question_b.usage_count),
                "question_b_is_duplicate": pair.question_b.is_duplicate,
                "similarity_score": pair.similarity_score,
                "status": pair.status,
            }
            for pair in rows
        ]


def update_pair_status(
    pair_id: int,
    status: str,
    database_url: Optional[str] = None,
) -> Optional[SimilarityPair]:
    """Update a similarity pair's review status ('pending', 'resolved', or 'ignored')."""
    with get_session(database_url) as session:
        return update_similarity_pair_status(session, pair_id, status)


def mark_question_as_duplicate(
    question_id: int,
    *,
    is_duplicate: bool = True,
    pair_id: Optional[int] = None,
    database_url: Optional[str] = None,
) -> Optional[Question]:
    """Mark a question's `is_duplicate` flag and optionally resolve its associated pair."""
    with get_session(database_url) as session:
        updated = update_question(session, question_id, is_duplicate=is_duplicate)
        if updated is not None and pair_id is not None:
            update_similarity_pair_status(session, pair_id, "resolved")
        return updated
