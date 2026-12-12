"""Phase 1 tests: Data ingestion, SHA-256 deduplication, embedding cache, and similarity."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List
from unittest.mock import MagicMock

import numpy as np
import pandas as pd
import pytest

from config.settings import PROJECT_ROOT, SIMILARITY_THRESHOLD
from src.data_processing import ingest_file
from src.database import (
    get_all_questions,
    get_question_by_id,
    get_session,
    get_similarity_pairs,
    init_db,
    reset_engine_cache,
)
from src.embeddings import EmbeddingManager
from src.similarity import (
    detect_and_store_duplicates,
    find_similar_pairs,
    get_flagged_pairs_with_text,
    mark_question_as_duplicate,
    update_pair_status,
)

SAMPLE_CSV = PROJECT_ROOT / "data" / "raw" / "sample_questions.csv"


@pytest.fixture()
def temp_db_url(tmp_path: Path):
    """Isolated temporary SQLite database URL for each test."""
    db_file = tmp_path / "test_question_bank.db"
    url = f"sqlite:///{db_file.as_posix()}"
    init_db(url)
    yield url
    reset_engine_cache()


@pytest.fixture()
def temp_cache_path(tmp_path: Path) -> Path:
    """Isolated temporary .npz embeddings cache path."""
    return tmp_path / "test_embeddings_cache.npz"


# ---------------------------------------------------------------------------
# (a) CSV / Excel Ingestion & SHA-256 Deduplication
# ---------------------------------------------------------------------------


def test_csv_ingestion_deduplication_and_reupload(
    tmp_path: Path, temp_db_url: str
) -> None:
    """CSV ingestion normalizes whitespace, skips file & DB exact duplicates, and maps aliases."""
    csv_path = tmp_path / "questions.csv"
    df = pd.DataFrame(
        [
            {
                "question_text": "What is a stack?",
                "question_type": "Short Answer",
                "answer": "A LIFO data structure.",
            },
            {
                "question_text": "  WHAT   is   a   stack?  ",
                "question_type": "Short Answer",
                "answer": "Duplicate with different casing/spacing.",
            },
            {
                "question_text": "Explain binary search.",
                "question_type": "Short Answer",
                "answer": "Divides a sorted array in half repeatedly.",
            },
            {
                "question_text": "   ",
                "question_type": "Short Answer",
                "answer": "",
            },
        ]
    )
    df.to_csv(csv_path, index=False)

    first_summary = ingest_file(csv_path, database_url=temp_db_url)
    assert first_summary.total_rows == 4
    assert first_summary.newly_added == 2
    assert first_summary.exact_duplicates_skipped == 1
    assert first_summary.already_in_db_skipped == 0
    assert first_summary.empty_rows_skipped == 1
    assert len(first_summary.added_question_ids) == 2

    with get_session(temp_db_url) as session:
        stored = get_all_questions(session)
        assert len(stored) == 2
        assert stored[0].answer_key == "A LIFO data structure."
        assert stored[0].usage_count == 0
        assert stored[0].topic is None

    # Re-uploading the exact same file should add 0 new questions
    second_summary = ingest_file(csv_path, database_url=temp_db_url)
    assert second_summary.total_rows == 4
    assert second_summary.newly_added == 0
    assert second_summary.exact_duplicates_skipped == 1
    assert second_summary.already_in_db_skipped == 2
    assert second_summary.empty_rows_skipped == 1

    with get_session(temp_db_url) as session:
        assert len(get_all_questions(session)) == 2


def test_xlsx_ingestion_and_validation(tmp_path: Path, temp_db_url: str) -> None:
    """Excel (.xlsx) files ingest cleanly and missing question_text raises ValueError."""
    xlsx_path = tmp_path / "questions.xlsx"
    pd.DataFrame(
        {
            "Question_Text": ["What is recursion?", "What is memoization?"],
            "usage_count": [2, None],
        }
    ).to_excel(xlsx_path, index=False)

    summary = ingest_file(xlsx_path, database_url=temp_db_url)
    assert summary.newly_added == 2
    assert summary.total_rows == 2

    bad_csv = tmp_path / "missing_col.csv"
    pd.DataFrame({"prompt": ["Hello world"]}).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="question_text"):
        ingest_file(bad_csv, database_url=temp_db_url)


# ---------------------------------------------------------------------------
# (b) Embedding Caching (Cached IDs Are Not Recomputed)
# ---------------------------------------------------------------------------


def test_embedding_cache_avoids_recomputation(temp_cache_path: Path) -> None:
    """EmbeddingManager encodes ONLY uncached question IDs and merges into .npz cache."""
    encoded_batches: List[List[str]] = []

    def fake_encode(texts, **_kwargs):
        batch = list(texts)
        encoded_batches.append(batch)
        # Deterministic 4-D embeddings keyed by text content
        vecs = []
        for t in batch:
            seed = sum(ord(ch) for ch in t)
            v = np.array(
                [seed % 7 + 1, seed % 11 + 1, seed % 13 + 1, seed % 17 + 1],
                dtype=np.float32,
            )
            vecs.append(v / np.linalg.norm(v))
        return np.vstack(vecs)

    fake_model = MagicMock()
    fake_model.encode.side_effect = fake_encode

    manager = EmbeddingManager(cache_path=temp_cache_path)
    manager._model = fake_model

    initial_questions = [
        (10, "What is a Python list?"),
        (20, "Explain hash collisions."),
        (30, "Define ACID properties."),
    ]
    ids_1, emb_1 = manager.get_or_compute_embeddings(initial_questions)
    assert ids_1.tolist() == [10, 20, 30]
    assert emb_1.shape == (3, 4)
    assert len(encoded_batches) == 1
    assert len(encoded_batches[0]) == 3
    assert temp_cache_path.exists()

    # Second call with a fresh manager instance & identical IDs must not call encode at all
    manager_reloaded = EmbeddingManager(cache_path=temp_cache_path)
    manager_reloaded._model = fake_model
    ids_2, emb_2 = manager_reloaded.get_or_compute_embeddings(initial_questions)
    assert ids_2.tolist() == [10, 20, 30]
    assert np.allclose(emb_1, emb_2)
    assert len(encoded_batches) == 1  # Zero recomputation

    # Third call with 2 cached IDs (reordered) + 1 brand-new ID must encode ONLY the new ID
    mixed_questions = [
        (30, "Define ACID properties."),
        (40, "What is a deadlock?"),
        (10, "What is a Python list?"),
    ]
    ids_3, emb_3 = manager_reloaded.get_or_compute_embeddings(mixed_questions)
    assert ids_3.tolist() == [30, 40, 10]
    assert emb_3.shape == (3, 4)
    assert len(encoded_batches) == 2
    assert encoded_batches[1] == ["What is a deadlock?"]
    assert np.allclose(emb_3[0], emb_1[2])
    assert np.allclose(emb_3[2], emb_1[0])

    # Confirm all 4 IDs are persisted in the .npz file
    with np.load(temp_cache_path) as data:
        assert sorted(data["ids"].tolist()) == [10, 20, 30, 40]
        assert data["embeddings"].shape == (4, 4)


# ---------------------------------------------------------------------------
# (c) End-to-End Semantic Similarity on sample_questions.csv
# ---------------------------------------------------------------------------


def test_end_to_end_similarity_on_sample_questions(
    temp_db_url: str, temp_cache_path: Path
) -> None:
    """Paraphrased duplicate pairs in sample_questions.csv are flagged; unrelated pairs are not."""
    summary = ingest_file(SAMPLE_CSV, database_url=temp_db_url)
    assert summary.total_rows == 70
    assert summary.newly_added == 70
    assert summary.exact_duplicates_skipped == 0

    with get_session(temp_db_url) as session:
        questions = get_all_questions(session)
        assert len(questions) == 70
        id_by_text: Dict[str, int] = {q.question_text: q.id for q in questions}
        q_items = [(q.id, q.question_text) for q in questions]

    manager = EmbeddingManager(cache_path=temp_cache_path)
    ids, embeddings = manager.get_or_compute_embeddings(q_items)
    assert len(ids) == 70
    assert embeddings.shape[0] == 70

    # Verify pure upper-triangle canonical detection at default threshold (0.82)
    raw_pairs = find_similar_pairs(ids, embeddings, threshold=SIMILARITY_THRESHOLD)
    assert len(raw_pairs) >= 6  # High-confidence paraphrased pairs >= 0.82
    for a_id, b_id, score in raw_pairs:
        assert a_id < b_id
        assert score >= SIMILARITY_THRESHOLD

    # Store pairs and confirm idempotency on re-run
    stored_first = detect_and_store_duplicates(
        ids, embeddings, threshold=SIMILARITY_THRESHOLD, database_url=temp_db_url
    )
    stored_second = detect_and_store_duplicates(
        ids, embeddings, threshold=SIMILARITY_THRESHOLD, database_url=temp_db_url
    )
    assert len(stored_first) == len(raw_pairs)
    assert len(stored_second) == len(raw_pairs)

    with get_session(temp_db_url) as session:
        all_db_pairs = get_similarity_pairs(session)
        assert len(all_db_pairs) == len(raw_pairs)

    flagged_default_set = {(p.question_a_id, p.question_b_id) for p in stored_first}

    # Verify high-confidence paraphrased pairs ARE flagged at default SIMILARITY_THRESHOLD (0.82)
    high_confidence_pairs = [
        (
            "Explain how a decorator works in Python and give a common use case for decorators.",
            "Describe the mechanism behind Python decorators and mention a typical practical scenario where they are used.",
        ),
        (
            "What is the worst-case time complexity of binary search on a sorted array of n elements, and why?",
            "State the worst-case Big-O time complexity of binary search on a sorted list of size n and justify your answer.",
        ),
        (
            "Compare the worst-case time complexity and memory usage of merge sort and quicksort.",
            "Contrast merge sort and quicksort in terms of their worst-case runtime performance and space complexity.",
        ),
        (
            "What is polymorphism in object-oriented programming, and how is it achieved in Python?",
            "Explain the concept of polymorphism in OOP and describe how Python supports it.",
        ),
        (
            "Explain the difference between an INNER JOIN and a LEFT JOIN in SQL.",
            "How does a SQL LEFT JOIN behave differently from an INNER JOIN when matching rows between two tables?",
        ),
        (
            "List and briefly explain the four necessary Coffman conditions required for a deadlock to occur in an operating system.",
            "Name and summarize the four Coffman conditions that must all hold simultaneously for a system deadlock to happen.",
        ),
    ]
    for text_a, text_b in high_confidence_pairs:
        pair_key = tuple(sorted((id_by_text[text_a], id_by_text[text_b])))
        assert pair_key in flagged_default_set, (
            f"Expected high-confidence duplicate pair not flagged at {SIMILARITY_THRESHOLD}: "
            f"{text_a!r} <-> {text_b!r}"
        )

    # Verify all 10 deliberate paraphrase pairs are captured at a 0.75 threshold with zero false positives
    relaxed_pairs = find_similar_pairs(ids, embeddings, threshold=0.75)
    relaxed_set = {(a_id, b_id) for a_id, b_id, _ in relaxed_pairs}
    all_ten_paraphrase_pairs = high_confidence_pairs + [
        (
            "What is the main difference between a Python list and a Python tuple in terms of mutability?",
            "How do lists and tuples differ in Python regarding whether their elements can be modified?",
        ),
        (
            "Compare a stack and a queue data structure, specifically focusing on their insertion and removal order.",
            "What distinguishes a stack from a queue in terms of how elements are added and removed?",
        ),
        (
            "Explain two standard techniques for resolving hash collisions in a hash table.",
            "Describe two common methods used to handle hash collisions in a hash map.",
        ),
        (
            "What is the primary difference between a process and a thread in an operating system regarding memory sharing?",
            "How do threads and processes differ in an operating system with respect to their memory address space?",
        ),
    ]
    assert len(relaxed_set) == 10
    for text_a, text_b in all_ten_paraphrase_pairs:
        pair_key = tuple(sorted((id_by_text[text_a], id_by_text[text_b])))
        assert pair_key in relaxed_set, (
            f"Expected paraphrase pair not flagged at 0.75: {text_a!r} <-> {text_b!r}"
        )

    # Check clearly unrelated pairs are NOT flagged at either threshold
    unrelated_pairs = [
        (
            "What is the main difference between a Python list and a Python tuple in terms of mutability?",
            "Explain how SQL injection attacks occur and how parameterized queries prevent them.",
        ),
        (
            "Explain how a decorator works in Python and give a common use case for decorators.",
            "List and briefly explain the four necessary Coffman conditions required for a deadlock to occur in an operating system.",
        ),
        (
            "What does the acronym ACID stand for in relational database transactions?",
            "What is the difference between symmetric-key encryption and asymmetric-key encryption?",
        ),
    ]
    for text_a, text_b in unrelated_pairs:
        pair_key = tuple(sorted((id_by_text[text_a], id_by_text[text_b])))
        assert pair_key not in flagged_default_set, f"Unrelated pair falsely flagged: {text_a!r} <-> {text_b!r}"
        assert pair_key not in relaxed_set, f"Unrelated pair falsely flagged at 0.75: {text_a!r} <-> {text_b!r}"

    # Verify helper functions: fetch with text, update status, mark duplicate
    detailed_pairs = get_flagged_pairs_with_text(database_url=temp_db_url)
    assert len(detailed_pairs) == len(raw_pairs)
    first_pair = detailed_pairs[0]
    assert first_pair["status"] == "pending"
    assert first_pair["question_a_text"]
    assert first_pair["question_b_text"]

    # Mark second pair as ignored
    second_pair = detailed_pairs[1]
    updated_ignored = update_pair_status(
        second_pair["pair_id"], "ignored", database_url=temp_db_url
    )
    assert updated_ignored is not None
    assert updated_ignored.status == "ignored"

    # Mark question_b of first pair as duplicate and resolve the pair
    marked = mark_question_as_duplicate(
        first_pair["question_b_id"],
        pair_id=first_pair["pair_id"],
        database_url=temp_db_url,
    )
    assert marked is not None
    assert marked.is_duplicate is True

    with get_session(temp_db_url) as session:
        refreshed_q = get_question_by_id(session, first_pair["question_b_id"])
        assert refreshed_q is not None and refreshed_q.is_duplicate is True

    resolved_pairs = get_flagged_pairs_with_text(
        database_url=temp_db_url, status="resolved"
    )
    assert any(p["pair_id"] == first_pair["pair_id"] for p in resolved_pairs)
