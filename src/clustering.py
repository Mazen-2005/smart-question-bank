"""Topic clustering (PCA + K-Means with Silhouette selection) and syllabus gap detection."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Union

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sqlalchemy.orm import Session

from src.database import Question, get_session


def _persist_cluster_assignments(
    session: Session,
    cluster_assignments: Dict[int, int],
) -> None:
    """Update `cluster_id` for each question ID inside an active SQLAlchemy session."""
    for q_id, cluster_id in cluster_assignments.items():
        question = session.get(Question, int(q_id))
        if question is not None:
            question.cluster_id = int(cluster_id)
    session.flush()


def run_topic_clustering(
    question_ids: Union[Sequence[int], np.ndarray],
    embeddings: np.ndarray,
    db_session: Optional[Session] = None,
    *,
    database_url: Optional[str] = None,
    min_k: int = 2,
    max_k: int = 10,
    max_pca_components: int = 20,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Cluster question embeddings via PCA + K-Means (optimal K by Silhouette Score).

    Updates `cluster_id` in the `questions` table using `db_session` if provided,
    otherwise opens a managed session against `database_url`.
    """
    ids = [int(q_id) for q_id in question_ids]
    n_samples = len(ids)

    if n_samples == 0:
        return {
            "optimal_k": 0,
            "silhouette_score": None,
            "silhouette_scores_by_k": {},
            "pca_components": 0,
            "cluster_assignments": {},
            "cluster_sizes": {},
        }

    emb = np.asarray(embeddings, dtype=np.float32)
    if emb.ndim == 1:
        emb = emb.reshape(1, -1)

    if emb.shape[0] != n_samples:
        raise ValueError(
            f"Length mismatch: {n_samples} question IDs vs {emb.shape[0]} embeddings."
        )

    # Not enough samples for multi-cluster Silhouette Score evaluation
    if n_samples < 3:
        assignments = {q_id: 0 for q_id in ids}
        if db_session is not None:
            _persist_cluster_assignments(db_session, assignments)
        else:
            with get_session(database_url) as session:
                _persist_cluster_assignments(session, assignments)
        return {
            "optimal_k": 1,
            "silhouette_score": None,
            "silhouette_scores_by_k": {},
            "pca_components": min(emb.shape[1], n_samples),
            "cluster_assignments": assignments,
            "cluster_sizes": {0: n_samples},
        }

    n_features = emb.shape[1]
    pca_dim = min(max_pca_components, n_samples - 1, n_features)
    if pca_dim >= 2 and n_features > pca_dim:
        pca = PCA(n_components=pca_dim, random_state=random_state)
        reduced = pca.fit_transform(emb)
    else:
        reduced = emb
        pca_dim = n_features

    upper_k = min(max_k, n_samples - 1)
    lower_k = max(2, min(min_k, upper_k))

    best_k = lower_k
    best_score = -2.0
    best_labels: Optional[np.ndarray] = None
    scores_by_k: Dict[int, float] = {}

    for k in range(lower_k, upper_k + 1):
        km = KMeans(n_clusters=k, n_init="auto", random_state=random_state)
        labels = km.fit_predict(reduced)
        unique_labels = len(set(labels.tolist()))
        if unique_labels < 2 or unique_labels >= n_samples:
            continue

        score = float(silhouette_score(reduced, labels))
        scores_by_k[k] = score
        if score > best_score:
            best_score = score
            best_k = k
            best_labels = labels

    if best_labels is None:
        # Degenerate fallback (e.g., all embeddings identical)
        best_labels = np.zeros(n_samples, dtype=int)
        best_k = 1
        final_silhouette: Optional[float] = None
    else:
        final_silhouette = best_score

    assignments = {q_id: int(lbl) for q_id, lbl in zip(ids, best_labels.tolist())}
    cluster_sizes = dict(sorted(Counter(assignments.values()).items()))

    if db_session is not None:
        _persist_cluster_assignments(db_session, assignments)
    else:
        with get_session(database_url) as session:
            _persist_cluster_assignments(session, assignments)

    return {
        "optimal_k": best_k,
        "silhouette_score": final_silhouette,
        "silhouette_scores_by_k": scores_by_k,
        "pca_components": pca_dim,
        "cluster_assignments": assignments,
        "cluster_sizes": cluster_sizes,
    }


def detect_weakly_covered_topics(
    questions: Sequence[Any],
    *,
    share_threshold: float = 0.10,
    std_factor: float = 1.0,
    exclude_duplicates: bool = True,
) -> List[Dict[str, Any]]:
    """Flag topics representing < 10% of the bank or > 1 SD below the mean topic count.

    Args:
        questions: Sequence of ORM `Question` objects, dicts with `'topic'`, or topic strings.
        share_threshold: Minimum proportional share (default 0.10 = 10%).
        std_factor: Number of standard deviations below mean count to flag (default 1.0).
        exclude_duplicates: Ignore items where `is_duplicate` is True (when attribute/key exists).

    Returns:
        List of flagged weak-topic dicts sorted from lowest count to highest.
    """
    topics: List[str] = []
    for item in questions:
        if isinstance(item, str):
            topic = item.strip()
            is_dup = False
        elif isinstance(item, dict):
            is_dup = bool(item.get("is_duplicate", False))
            raw_topic = item.get("topic")
            topic = str(raw_topic).strip() if raw_topic else ""
        else:
            is_dup = bool(getattr(item, "is_duplicate", False))
            raw_topic = getattr(item, "topic", None)
            topic = str(raw_topic).strip() if raw_topic else ""

        if exclude_duplicates and is_dup:
            continue
        if topic:
            topics.append(topic)

    if not topics:
        return []

    counts = Counter(topics)
    total = sum(counts.values())
    count_values = np.asarray(list(counts.values()), dtype=np.float64)
    mean_count = float(np.mean(count_values))
    std_count = float(np.std(count_values, ddof=0))
    std_cutoff = mean_count - std_factor * std_count

    weak_topics: List[Dict[str, Any]] = []
    for topic, count in counts.items():
        share = count / total
        reasons: List[str] = []
        if share < share_threshold:
            reasons.append(
                f"Below {share_threshold * 100:.0f}% bank share ({share * 100:.1f}%)"
            )
        if std_count > 0 and count < std_cutoff:
            reasons.append(
                f"More than {std_factor:.1f} SD below mean ({count} < {std_cutoff:.1f})"
            )

        if reasons:
            weak_topics.append(
                {
                    "topic": topic,
                    "count": int(count),
                    "share": round(share, 4),
                    "mean_count": round(mean_count, 2),
                    "std_count": round(std_count, 2),
                    "reasons": reasons,
                }
            )

    weak_topics.sort(key=lambda entry: (entry["count"], entry["topic"]))
    return weak_topics
