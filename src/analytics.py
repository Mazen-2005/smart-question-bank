"""Analytics engine computing question bank KPIs, distributions, heatmaps, and usage stats."""

from __future__ import annotations

from collections import Counter
from contextlib import nullcontext
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from src.clustering import detect_weakly_covered_topics
from src.database import (
    Exam,
    Question,
    SimilarityPair,
    get_all_exams,
    get_all_questions,
    get_session,
    init_db,
    update_question,
)
from src.schemas import DifficultyLevel

DIFFICULTY_ORDER = [
    DifficultyLevel.EASY.value,
    DifficultyLevel.MEDIUM.value,
    DifficultyLevel.HARD.value,
]


def _session_scope(
    session: Optional[Session], database_url: Optional[str] = None
):
    """Yield the caller's session directly, or open a managed session if None."""
    if session is not None:
        return nullcontext(session)
    init_db(database_url)
    return get_session(database_url)


def get_kpis(
    session: Optional[Session] = None,
    *,
    database_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Compute top-level KPI metrics for the Analytics Dashboard."""
    with _session_scope(session, database_url) as db:
        active = get_all_questions(db, include_duplicates=False)
        total_questions = len(active)
        unique_topics = {
            q.topic.strip() for q in active if q.topic and q.topic.strip()
        }
        verified_questions = sum(1 for q in active if q.is_verified)
        avg_usage = (
            float(np.mean([q.usage_count for q in active])) if active else 0.0
        )

        pending_duplicates = int(
            db.execute(
                select(func.count(SimilarityPair.id)).where(
                    SimilarityPair.status == "pending"
                )
            ).scalar_one()
        )
        total_exams = int(
            db.execute(select(func.count(Exam.id))).scalar_one()
        )

    return {
        "total_questions": total_questions,
        "total_topics": len(unique_topics),
        "potential_duplicates": pending_duplicates,
        "average_usage": round(avg_usage, 2),
        "verified_questions": verified_questions,
        "total_exams": total_exams,
    }


def get_difficulty_distribution(
    session: Optional[Session] = None,
    *,
    database_url: Optional[str] = None,
) -> pd.DataFrame:
    """Return counts and percentages per DifficultyLevel as a Plotly-ready DataFrame."""
    with _session_scope(session, database_url) as db:
        active = get_all_questions(db, include_duplicates=False)

    total = len(active)
    counts = Counter(
        q.difficulty.strip() if q.difficulty and q.difficulty.strip() else "Unclassified"
        for q in active
    )

    ordered_labels = list(DIFFICULTY_ORDER)
    if counts.get("Unclassified", 0) > 0:
        ordered_labels.append("Unclassified")
    for extra in sorted(counts.keys()):
        if extra not in ordered_labels:
            ordered_labels.append(extra)

    rows = [
        {
            "difficulty": label,
            "count": int(counts.get(label, 0)),
            "percentage": round((counts.get(label, 0) / total) * 100.0, 2)
            if total > 0
            else 0.0,
        }
        for label in ordered_labels
    ]
    return pd.DataFrame(rows, columns=["difficulty", "count", "percentage"])


def get_topic_distribution(
    session: Optional[Session] = None,
    *,
    database_url: Optional[str] = None,
) -> pd.DataFrame:
    """Return counts, percentages, and weak-topic flags per topic."""
    with _session_scope(session, database_url) as db:
        active = get_all_questions(db, include_duplicates=False)

    if not active:
        return pd.DataFrame(
            columns=["topic", "count", "percentage", "is_weak", "weak_reasons"]
        )

    weak_entries = detect_weakly_covered_topics(active)
    weak_map = {entry["topic"]: entry["reasons"] for entry in weak_entries}

    total = len(active)
    counts = Counter(
        q.topic.strip() if q.topic and q.topic.strip() else "Unclassified"
        for q in active
    )

    rows = []
    for topic, count in counts.items():
        reasons = weak_map.get(topic, [])
        rows.append(
            {
                "topic": topic,
                "count": int(count),
                "percentage": round((count / total) * 100.0, 2),
                "is_weak": bool(reasons),
                "weak_reasons": "; ".join(reasons),
            }
        )

    df = pd.DataFrame(rows)
    return df.sort_values(by=["count", "topic"], ascending=[False, True]).reset_index(
        drop=True
    )


def get_topic_difficulty_matrix(
    session: Optional[Session] = None,
    *,
    database_url: Optional[str] = None,
) -> pd.DataFrame:
    """Return a Topics x Difficulty Levels pivot DataFrame for heatmap visualization."""
    with _session_scope(session, database_url) as db:
        active = get_all_questions(db, include_duplicates=False)

    if not active:
        return pd.DataFrame(columns=DIFFICULTY_ORDER)

    records = [
        {
            "topic": q.topic.strip() if q.topic and q.topic.strip() else "Unclassified",
            "difficulty": (
                q.difficulty.strip()
                if q.difficulty and q.difficulty.strip()
                else "Unclassified"
            ),
        }
        for q in active
    ]
    df = pd.DataFrame(records)
    matrix = pd.crosstab(df["topic"], df["difficulty"])

    # Ensure canonical Easy/Medium/Hard columns always exist in order
    for col in DIFFICULTY_ORDER:
        if col not in matrix.columns:
            matrix[col] = 0

    ordered_cols = list(DIFFICULTY_ORDER) + [
        c for c in matrix.columns if c not in DIFFICULTY_ORDER
    ]
    matrix = matrix[ordered_cols].astype(int)
    matrix.index.name = "topic"
    matrix.columns.name = "difficulty"
    return matrix.sort_index()


def get_question_type_distribution(
    session: Optional[Session] = None,
    *,
    database_url: Optional[str] = None,
) -> pd.DataFrame:
    """Return counts and percentages per QuestionType."""
    with _session_scope(session, database_url) as db:
        active = get_all_questions(db, include_duplicates=False)

    if not active:
        return pd.DataFrame(columns=["question_type", "count", "percentage"])

    total = len(active)
    counts = Counter(
        q.question_type.strip()
        if q.question_type and q.question_type.strip()
        else "Unclassified"
        for q in active
    )
    rows = [
        {
            "question_type": q_type,
            "count": int(count),
            "percentage": round((count / total) * 100.0, 2),
        }
        for q_type, count in counts.items()
    ]
    df = pd.DataFrame(rows)
    return df.sort_values(
        by=["count", "question_type"], ascending=[False, True]
    ).reset_index(drop=True)


def get_usage_frequency_stats(
    session: Optional[Session] = None,
    *,
    database_url: Optional[str] = None,
    top_n: int = 10,
) -> Dict[str, Any]:
    """Compute usage frequency distribution, most-used questions, and never-used questions."""
    with _session_scope(session, database_url) as db:
        active = get_all_questions(db, include_duplicates=False)

    if not active:
        return {
            "usage_counts": [],
            "histogram_df": pd.DataFrame(columns=["usage_count", "question_count"]),
            "min_usage": 0,
            "max_usage": 0,
            "mean_usage": 0.0,
            "median_usage": 0.0,
            "never_used_count": 0,
            "never_used_questions": [],
            "most_used_questions": [],
        }

    usage_counts = [int(q.usage_count) for q in active]
    hist_counter = Counter(usage_counts)
    histogram_df = pd.DataFrame(
        [
            {"usage_count": u, "question_count": c}
            for u, c in sorted(hist_counter.items())
        ]
    )

    def _serialize(q: Question) -> Dict[str, Any]:
        return {
            "id": q.id,
            "question_text": q.question_text,
            "topic": q.topic,
            "difficulty": q.difficulty,
            "question_type": q.question_type,
            "usage_count": int(q.usage_count),
        }

    never_used = [_serialize(q) for q in active if q.usage_count == 0]
    most_used = [
        _serialize(q)
        for q in sorted(active, key=lambda q: (-q.usage_count, q.id))[:top_n]
    ]

    return {
        "usage_counts": usage_counts,
        "histogram_df": histogram_df,
        "min_usage": int(min(usage_counts)),
        "max_usage": int(max(usage_counts)),
        "mean_usage": round(float(np.mean(usage_counts)), 2),
        "median_usage": round(float(np.median(usage_counts)), 2),
        "never_used_count": len(never_used),
        "never_used_questions": never_used,
        "most_used_questions": most_used,
    }


def get_full_analytics_summary(
    session: Optional[Session] = None,
    *,
    database_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Build an aggregated JSON-ready summary compatible with `generate_bank_insights()`."""
    with _session_scope(session, database_url) as db:
        kpis = get_kpis(db)
        diff_df = get_difficulty_distribution(db)
        topic_df = get_topic_distribution(db)
        type_df = get_question_type_distribution(db)
        usage_stats = get_usage_frequency_stats(db, top_n=5)
        active = get_all_questions(db, include_duplicates=False)
        weak_topics = detect_weakly_covered_topics(active)

    return {
        **kpis,
        "difficulty_distribution": diff_df.to_dict(orient="records"),
        "topic_distribution": topic_df.to_dict(orient="records"),
        "question_type_distribution": type_df.to_dict(orient="records"),
        "usage_summary": {
            "min_usage": usage_stats["min_usage"],
            "max_usage": usage_stats["max_usage"],
            "mean_usage": usage_stats["mean_usage"],
            "median_usage": usage_stats["median_usage"],
            "never_used_count": usage_stats["never_used_count"],
        },
        "weak_topics": weak_topics,
    }


def get_questions_dataframe(
    session: Optional[Session] = None,
    *,
    database_url: Optional[str] = None,
    include_duplicates: bool = False,
) -> pd.DataFrame:
    """Return all questions as a clean DataFrame for Streamlit viewing and manual verification."""
    with _session_scope(session, database_url) as db:
        questions = get_all_questions(db, include_duplicates=include_duplicates)

    columns = [
        "id",
        "question_text",
        "topic",
        "difficulty",
        "bloom_level",
        "question_type",
        "usage_count",
        "cluster_id",
        "is_verified",
        "is_duplicate",
        "answer_key",
    ]
    if not questions:
        return pd.DataFrame(columns=columns)

    rows = [
        {
            "id": q.id,
            "question_text": q.question_text,
            "topic": q.topic or "",
            "difficulty": q.difficulty or "",
            "bloom_level": q.bloom_level or "",
            "question_type": q.question_type or "",
            "usage_count": int(q.usage_count),
            "cluster_id": q.cluster_id,
            "is_verified": bool(q.is_verified),
            "is_duplicate": bool(q.is_duplicate),
            "answer_key": q.answer_key or "",
        }
        for q in questions
    ]
    return pd.DataFrame(rows, columns=columns)


def update_verified_questions(
    updates: Sequence[Dict[str, Any]],
    *,
    database_url: Optional[str] = None,
) -> int:
    """Persist manual instructor edits and set `is_verified = True` on modified records."""
    if not updates:
        return 0
    allowed_fields = {"topic", "difficulty", "bloom_level", "question_type", "answer_key"}
    updated_count = 0
    with get_session(database_url) as db:
        for record in updates:
            q_id = int(record["id"])
            fields = {
                k: (v.strip() if isinstance(v, str) else v)
                for k, v in record.items()
                if k in allowed_fields
            }
            if fields:
                fields["is_verified"] = True
                if update_question(db, q_id, **fields) is not None:
                    updated_count += 1
    return updated_count


def get_approved_exams_summary(
    session: Optional[Session] = None,
    *,
    database_url: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Return a chronological summary list of approved exams for UI display."""
    with _session_scope(session, database_url) as db:
        exams = get_all_exams(db)
        return [
            {
                "id": exam.id,
                "title": exam.title,
                "total_questions": int(exam.total_questions),
                "created_at": exam.created_at.strftime("%Y-%m-%d %H:%M UTC")
                if exam.created_at
                else "",
            }
            for exam in exams
        ]
