"""Data ingestion, validation, normalization, and SHA-256 deduplication."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Dict, List, Optional, Set, Union

import pandas as pd
from sqlalchemy import select

from config.settings import PROJECT_ROOT
from src.database import Question, compute_text_hash, get_session, init_db

SUPPORTED_EXTENSIONS = {".csv", ".xlsx", ".xls"}
QUESTION_BANKS_DIR: Path = PROJECT_ROOT / "data" / "raw" / "question_banks"

BUILTIN_QUESTION_BANKS: List[Dict[str, str]] = [
    {
        "key": "machine_learning",
        "label": "Machine Learning (300 Qs)",
        "domain": "Machine Learning",
        "path": "data/raw/question_banks/machine_learning_bank.csv",
    },
    {
        "key": "deep_learning",
        "label": "Deep Learning (300 Qs)",
        "domain": "Deep Learning",
        "path": "data/raw/question_banks/deep_learning_bank.csv",
    },
    {
        "key": "data_analysis",
        "label": "Data Analysis (285 Qs)",
        "domain": "Data Analysis",
        "path": "data/raw/question_banks/data_analysis_bank.csv",
    },
    {
        "key": "data_mining",
        "label": "Data Mining (285 Qs)",
        "domain": "Data Mining",
        "path": "data/raw/question_banks/data_mining_bank.csv",
    },
    {
        "key": "nlp",
        "label": "Natural Language Processing — NLP (290 Qs)",
        "domain": "Natural Language Processing",
        "path": "data/raw/question_banks/nlp_bank.csv",
    },
    {
        "key": "computer_vision",
        "label": "Computer Vision (285 Qs)",
        "domain": "Computer Vision",
        "path": "data/raw/question_banks/computer_vision_bank.csv",
    },
    {
        "key": "genai",
        "label": "Generative AI — GenAI (295 Qs)",
        "domain": "Generative AI",
        "path": "data/raw/question_banks/genai_bank.csv",
    },
    {
        "key": "cs_python_sample",
        "label": "CS & Python Sample Bank (70 Qs — Uncategorized)",
        "domain": "Computer Science & Python",
        "path": "data/raw/sample_questions.csv",
    },
]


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
                bloom_level=_clean_optional_str(row.get("bloom_level")),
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


def list_builtin_question_banks() -> List[Dict[str, Any]]:
    """Return metadata and availability for all built-in question bank CSVs."""
    catalog: List[Dict[str, Any]] = []
    for entry in BUILTIN_QUESTION_BANKS:
        abs_path = (PROJECT_ROOT / entry["path"]).resolve()
        exists = abs_path.exists()
        row_count = 0
        if exists:
            try:
                with abs_path.open("r", encoding="utf-8") as fh:
                    row_count = max(0, sum(1 for _ in fh) - 1)
            except OSError:
                row_count = 0
        catalog.append(
            {
                **entry,
                "abs_path": abs_path,
                "exists": exists,
                "row_count": row_count,
            }
        )
    return catalog


def load_builtin_question_banks(
    bank_keys: List[str],
    *,
    strip_labels: bool = False,
) -> pd.DataFrame:
    """Load and concatenate one or more built-in question banks into a DataFrame."""
    if not bank_keys:
        raise ValueError("Select at least one built-in question bank to load.")

    by_key = {entry["key"]: entry for entry in list_builtin_question_banks()}
    frames: List[pd.DataFrame] = []
    for key in bank_keys:
        if key not in by_key:
            raise ValueError(f"Unknown built-in question bank key: {key!r}")
        info = by_key[key]
        if not info["exists"]:
            raise FileNotFoundError(
                f"Built-in question bank file missing: {info['abs_path']}"
            )
        frames.append(read_questions_file(info["abs_path"]))

    combined = pd.concat(frames, ignore_index=True)
    if strip_labels:
        for col in ("topic", "difficulty", "bloom_level"):
            if col in combined.columns:
                combined = combined.drop(columns=[col])
    return combined
