"""Data ingestion, validation, normalization, and SHA-256 deduplication."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Set, Union

import pandas as pd
from sqlalchemy import select

from src.database import Question, compute_text_hash, get_session, init_db

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}


@dataclass
class IngestionSummary:
    """Structured report of a question bank ingestion operation."""

    total_rows: int = 0
    newly_added: int = 0
    exact_duplicates_skipped: int = 0
    already_in_db_skipped: int = 0
    empty_rows_skipped: int = 0
    added_question_ids: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "total_rows": self.total_rows,
            "newly_added": self.newly_added,
            "exact_duplicates_skipped": self.exact_duplicates_skipped,
            "already_in_db_skipped": self.already_in_db_skipped,
            "empty_rows_skipped": self.empty_rows_skipped,
            "added_question_ids": list(self.added_question_ids),
        }


def normalize_text(text: str) -> str:
    """Strip leading/trailing whitespace and collapse internal whitespace runs."""
    return " ".join(str(text).strip().split())


def _clean_optional_str(value: Any) -> Optional[str]:
    """Convert a cell value to a stripped string, or None if missing/empty."""
    if value is None or pd.isna(value):
        return None
    cleaned = normalize_text(str(value))
    return cleaned if cleaned else None


def _clean_usage_count(value: Any) -> int:
    """Parse usage_count as a non-negative integer, defaulting to 0."""
    if value is None or pd.isna(value):
        return 0
    try:
        parsed = int(float(value))
        return max(0, parsed)
    except (ValueError, TypeError):
        return 0


def read_questions_file(
    file_source: Union[str, Path, BinaryIO],
    filename: Optional[str] = None,
) -> pd.DataFrame:
    """Load a CSV or Excel (.xlsx/.xls) file into a Pandas DataFrame."""
    if isinstance(file_source, (str, Path)):
        path = Path(file_source)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
        ext = path.suffix.lower()
    else:
        if not filename:
            filename = getattr(file_source, "name", "")
        ext = Path(filename).suffix.lower() if filename else ""

    if ext not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format {ext!r}. Expected one of {sorted(SUPPORTED_EXTENSIONS)}."
        )

    if ext == ".csv":
        df = pd.read_csv(file_source)
    else:
        df = pd.read_excel(file_source, engine="openpyxl")

    # Normalize column headers (strip spaces and lowercase)
    df.columns = [str(col).strip().lower() for col in df.columns]
    return df


def validate_questions_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Validate required columns and normalize optional column names."""
    if "question_text" not in df.columns:
        raise ValueError(
            "Input file must contain a 'question_text' column. "
            f"Found columns: {list(df.columns)}"
        )

    if df.empty:
        raise ValueError("Input file contains no rows.")

    cleaned_df = df.copy()

    # Map optional 'answer' alias to 'answer_key' when needed
    if "answer_key" not in cleaned_df.columns and "answer" in cleaned_df.columns:
        cleaned_df["answer_key"] = cleaned_df["answer"]
    elif "answer_key" in cleaned_df.columns and "answer" in cleaned_df.columns:
        cleaned_df["answer_key"] = cleaned_df["answer_key"].combine_first(
            cleaned_df["answer"]
        )

    # Verify at least one non-empty question_text exists
    non_empty_mask = cleaned_df["question_text"].apply(
        lambda v: _clean_optional_str(v) is not None
    )
    if not non_empty_mask.any():
        raise ValueError("All rows in 'question_text' are empty.")

    return cleaned_df


def ingest_dataframe(
    df: pd.DataFrame,
    database_url: Optional[str] = None,
) -> IngestionSummary:
    """Validate, deduplicate, and persist questions from a DataFrame into SQLite."""
    validated_df = validate_questions_dataframe(df)
    init_db(database_url)

    summary = IngestionSummary(total_rows=len(validated_df))
    seen_in_file: Set[str] = set()

    with get_session(database_url) as session:
        existing_hashes: Set[str] = set(
            session.execute(select(Question.text_hash)).scalars().all()
        )

        new_questions: List[Question] = []

        for _, row in validated_df.iterrows():
            raw_text = _clean_optional_str(row.get("question_text"))
            if raw_text is None:
                summary.empty_rows_skipped += 1
                continue

            text_hash = compute_text_hash(raw_text)

            if text_hash in seen_in_file:
                summary.exact_duplicates_skipped += 1
                continue
            seen_in_file.add(text_hash)

            if text_hash in existing_hashes:
                summary.already_in_db_skipped += 1
                continue

            question = Question(
                text_hash=text_hash,
                question_text=raw_text,
                question_type=_clean_optional_str(row.get("question_type")),
                answer_key=_clean_optional_str(row.get("answer_key")),
                topic=_clean_optional_str(row.get("topic")),
                difficulty=_clean_optional_str(row.get("difficulty")),
                usage_count=_clean_usage_count(row.get("usage_count")),
            )
            session.add(question)
            new_questions.append(question)
            existing_hashes.add(text_hash)

        session.flush()
        summary.newly_added = len(new_questions)
        summary.added_question_ids = [q.id for q in new_questions]

    return summary


def ingest_file(
    file_source: Union[str, Path, BinaryIO],
    database_url: Optional[str] = None,
    filename: Optional[str] = None,
) -> IngestionSummary:
    """Read a CSV/Excel file, deduplicate via SHA-256, and persist new questions."""
    df = read_questions_file(file_source, filename=filename)
    return ingest_dataframe(df, database_url=database_url)
