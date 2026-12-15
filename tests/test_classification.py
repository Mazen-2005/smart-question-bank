"""Phase 2 tests: Mocked Gemini batching, local ML classifier, clustering, gaps, and pipeline."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List, Tuple
from unittest.mock import MagicMock

import numpy as np
import pytest

from config.settings import PROJECT_ROOT
from src.clustering import detect_weakly_covered_topics, run_topic_clustering
from src.database import (
    create_question,
    get_all_questions,
    get_session,
    init_db,
    reset_engine_cache,
)
from src.difficulty_classifier import LocalDifficultyClassifier
from src.llm_classifier import (
    classify_batch,
    generate_bank_insights,
    generate_gap_questions,
)
from src.pipeline import QuestionBankPipeline
from src.schemas import BloomLevel, DifficultyLevel, QuestionType

SAMPLE_CSV = PROJECT_ROOT / "data" / "raw" / "sample_questions.csv"


@pytest.fixture()
def temp_db_url(tmp_path: Path):
    """Isolated temporary SQLite database URL."""
    db_file = tmp_path / "test_phase2.db"
    url = f"sqlite:///{db_file.as_posix()}"
    init_db(url)
    yield url
    reset_engine_cache()


def _extract_questions_from_prompt(contents: str) -> List[Dict[str, Any]]:
    """Helper to parse the JSON question list embedded in the classification prompt."""
    marker = "Questions to classify:\n"
    idx = contents.index(marker) + len(marker)
    return json.loads(contents[idx:])


def _infer_mock_topic(text: str) -> str:
    """Deterministic keyword-based topic labeler for offline mocked Gemini responses."""
    lower = text.lower()
    if any(k in lower for k in ("encryption", "salt", "sql injection", "rainbow table")):
        return "Cybersecurity & Cryptography"
    if any(k in lower for k in ("sql", "join", "acid", "normal form", "foreign key", "primary key", "b-tree", "phantom read", "database")):
        return "Databases & SQL"
    if any(k in lower for k in ("process", "thread", "deadlock", "coffman", "virtual memory", "cpu", "mutex", "semaphore", "thrashing", "race condition", "multitasking")):
        return "Operating Systems & Concurrency"
    if any(k in lower for k in ("polymorphism", "oop", "solid", "liskov", "composition", "classmethod", "abstract base", "mro", "singleton", "encapsulation", "strategy pattern", "double underscores")):
        return "Object-Oriented Programming"
    if any(k in lower for k in ("binary search", "merge sort", "quicksort", "dijkstra", "dynamic programming", "bfs", "dfs", "counting sort", "np ", "in np", "master theorem", "memoization")):
        return "Algorithms & Complexity"
    if any(k in lower for k in ("stack", "queue", "hash", "linked list", "binary search tree", "min-heap", "adjacency", "traversal", "trie", "avl", "lru")):
        return "Data Structures"
    return "Python Fundamentals"


def _make_mock_gemini_client() -> MagicMock:
    """Create a mocked google-genai Client returning valid BatchAnalysisResponse JSON."""
    client = MagicMock()

    def fake_generate_content(*, model: str, contents: str, config: Any = None):
        items = _extract_questions_from_prompt(contents)
        results = []
        for entry in items:
            q_id = entry["question_id"]
            text = entry["question_text"]
            lower = text.lower()
            if "design" in lower or "refactor" in lower or "evaluate" in lower:
                diff, bloom = DifficultyLevel.HARD.value, BloomLevel.CREATE.value
            elif "explain" in lower or "compare" in lower or "contrast" in lower:
                diff, bloom = DifficultyLevel.MEDIUM.value, BloomLevel.UNDERSTAND.value
            else:
                diff, bloom = DifficultyLevel.EASY.value, BloomLevel.REMEMBER.value

            q_type = entry.get("existing_question_type") or QuestionType.SHORT_ANSWER.value
            results.append(
                {
                    "question_id": q_id,
                    "topic": _infer_mock_topic(text),
                    "bloom_level": bloom,
                    "difficulty": diff,
                    "question_type": q_type,
                    "reasoning": "Mocked difficulty justification based on cognitive verb.",
                }
            )
        return SimpleNamespace(text=json.dumps({"results": results}), parsed=None)

    client.models.generate_content.side_effect = fake_generate_content
    return client


# ---------------------------------------------------------------------------
# (a) Batched LLM Classification, Retries, Allowed Topics, & FR-09 Helpers
# ---------------------------------------------------------------------------


def test_llm_classify_batch_chunking_and_parsing() -> None:
    """classify_batch splits inputs by batch_size and parses structured JSON cleanly."""
    mock_client = _make_mock_gemini_client()
    questions = [
        (1, "What is a Python list?"),
        (2, "Explain INNER JOIN in SQL."),
        (3, "Design an LRU cache."),
        (4, "Compare a stack and a queue."),
        (5, "What is a deadlock?"),
    ]

    results = classify_batch(questions, batch_size=2, client=mock_client)
    assert len(results) == 5
    # 5 items with batch_size=2 => 3 API calls (2 + 2 + 1)
    assert mock_client.models.generate_content.call_count == 3
    assert [r.question_id for r in results] == [1, 2, 3, 4, 5]
    assert results[2].difficulty == DifficultyLevel.HARD
    assert results[1].topic == "Databases & SQL"


def test_llm_classify_batch_retries_and_graceful_failure() -> None:
    """Transient API failures retry with exponential backoff; persistent failure degrades gracefully."""
    client = MagicMock()
    valid_payload = json.dumps(
        {
            "results": [
                {
                    "question_id": 101,
                    "topic": "Python Fundamentals",
                    "bloom_level": "Remember",
                    "difficulty": "Easy",
                    "question_type": "Short Answer",
                    "reasoning": "Basic recall question.",
                }
            ]
        }
    )
    client.models.generate_content.side_effect = [
        RuntimeError("429 RESOURCE_EXHAUSTED"),
        RuntimeError("503 UNAVAILABLE"),
        SimpleNamespace(text=valid_payload, parsed=None),
    ]

    recorded_delays: List[float] = []
    results = classify_batch(
        [(101, "What is a tuple?")],
        client=client,
        max_retries=3,
        base_delay=1.0,
        sleep_fn=recorded_delays.append,
    )
    assert len(results) == 1
    assert results[0].question_id == 101
    assert recorded_delays == [1.0, 2.0]

    # Persistent outage should return [] instead of crashing when raise_on_error=False
    failing_client = MagicMock()
    failing_client.models.generate_content.side_effect = RuntimeError("Network down")
    captured_errors: List[str] = []
    empty_results = classify_batch(
        [(102, "Explain recursion.")],
        client=failing_client,
        max_retries=2,
        base_delay=0.5,
        sleep_fn=lambda _: None,
        errors=captured_errors,
    )
    assert empty_results == []
    assert len(captured_errors) == 1
    assert "Network down" in captured_errors[0]

    # Non-retryable 403 CONSUMER_SUSPENDED should fail fast (1 call, 0 retries) and surface clear error
    suspended_client = MagicMock()
    suspended_client.models.generate_content.side_effect = RuntimeError(
        "403 PERMISSION_DENIED: Consumer 'projects/123' has been suspended (CONSUMER_SUSPENDED)"
    )
    suspended_errors: List[str] = []
    suspended_res = classify_batch(
        [(201, "Q1"), (202, "Q2"), (203, "Q3")],
        batch_size=1,
        client=suspended_client,
        max_retries=3,
        sleep_fn=lambda _: None,
        errors=suspended_errors,
    )
    assert suspended_res == []
    assert suspended_client.models.generate_content.call_count == 1  # Fail-fast & abort remaining batches
    assert len(suspended_errors) == 1
    assert "CONSUMER_SUSPENDED" in suspended_errors[0]


def test_llm_classify_batch_enforces_allowed_topics() -> None:
    """Providing allowed_topics dynamically constrains the schema and rejects out-of-syllabus topics."""
    allowed = ["Python Fundamentals", "Databases & SQL"]

    # Valid topic response succeeds and receives an Enum-constrained response_schema
    valid_client = MagicMock()
    valid_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "results": [
                    {
                        "question_id": 1,
                        "topic": "Databases & SQL",
                        "bloom_level": "Understand",
                        "difficulty": "Medium",
                        "question_type": "Short Answer",
                        "reasoning": "Compares SQL join semantics.",
                    }
                ]
            }
        ),
        parsed=None,
    )
    res = classify_batch(
        [(1, "Compare INNER JOIN and LEFT JOIN.")],
        allowed_topics=allowed,
        client=valid_client,
    )
    assert len(res) == 1
    assert res[0].topic in allowed
    called_config = valid_client.models.generate_content.call_args.kwargs["config"]
    schema_json = called_config.response_schema.model_json_schema()
    assert "Databases & SQL" in json.dumps(schema_json)
    assert "Python Fundamentals" in json.dumps(schema_json)

    # Out-of-syllabus topic is rejected by Pydantic Enum validation
    invalid_client = MagicMock()
    invalid_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(
            {
                "results": [
                    {
                        "question_id": 1,
                        "topic": "Quantum Mechanics",
                        "bloom_level": "Understand",
                        "difficulty": "Hard",
                        "question_type": "Short Answer",
                        "reasoning": "Off-syllabus topic.",
                    }
                ]
            }
        ),
        parsed=None,
    )
    rejected = classify_batch(
        [(1, "Explain superposition.")],
        allowed_topics=allowed,
        client=invalid_client,
        max_retries=1,
        sleep_fn=lambda _: None,
    )
    assert rejected == []


def test_llm_insights_and_gap_questions_helpers() -> None:
    """FR-09 helpers work with mocked Gemini responses and fall back cleanly when offline."""
    summary = {
        "total_questions": 70,
        "total_topics": 7,
        "potential_duplicates": 6,
        "average_usage": 2.1,
    }
    weak = [{"topic": "Cybersecurity & Cryptography", "count": 3, "share": 0.043}]

    # Mocked success for insights
    ok_client = MagicMock()
    ok_client.models.generate_content.return_value = SimpleNamespace(
        text="- Add more Cybersecurity questions.\n- Review 6 pending duplicates."
    )
    insights = generate_bank_insights(summary, weak, client=ok_client)
    assert "Cybersecurity" in insights

    # Offline fallback for insights when API fails
    fail_client = MagicMock()
    fail_client.models.generate_content.side_effect = RuntimeError("Quota exceeded")
    fallback = generate_bank_insights(
        summary, weak, client=fail_client, max_retries=1, sleep_fn=lambda _: None
    )
    assert "Offline Fallback" in fallback
    assert "Cybersecurity & Cryptography" in fallback

    # Mocked gap question drafting
    gap_client = MagicMock()
    gap_payload = {
        "questions": [
            {
                "question_text": "Explain how TLS certificates prevent man-in-the-middle attacks.",
                "question_type": "Short Answer",
                "difficulty": "Medium",
                "bloom_level": "Understand",
                "topic": "Cybersecurity & Cryptography",
                "answer_key": "Certificates bind public keys to verified identities signed by a trusted CA.",
            },
            {
                "question_text": "True or False: SHA-256 is a reversible encryption algorithm.",
                "question_type": "True/False",
                "difficulty": "Easy",
                "bloom_level": "Remember",
                "topic": "Cybersecurity & Cryptography",
                "answer_key": "False. SHA-256 is a one-way cryptographic hash function.",
            },
            {
                "question_text": "Design a secure password storage pipeline for a web application.",
                "question_type": "Essay",
                "difficulty": "Hard",
                "bloom_level": "Create",
                "topic": "Cybersecurity & Cryptography",
                "answer_key": "Use per-user random salts with a memory-hard KDF such as Argon2id.",
            },
        ]
    }
    gap_client.models.generate_content.return_value = SimpleNamespace(
        text=json.dumps(gap_payload), parsed=None
    )
    drafted = generate_gap_questions(
        "Cybersecurity & Cryptography", count=3, client=gap_client
    )
    assert len(drafted) == 3
    assert all(q["topic"] == "Cybersecurity & Cryptography" for q in drafted)


# ---------------------------------------------------------------------------
# (b) Local Scikit-learn Difficulty Classifier & Confidence Routing (>= 0.75)
# ---------------------------------------------------------------------------


def test_local_difficulty_classifier_training_persistence_and_routing(
    tmp_path: Path,
) -> None:
    """LocalDifficultyClassifier trains, saves to .joblib, reloads, and enforces >= 0.75 confidence."""
    model_path = tmp_path / "difficulty_classifier.joblib"
    rng = np.random.default_rng(42)

    easy_texts = [
        "Define a Python tuple.",
        "List the built-in immutable types in Python.",
        "What is a primary key in SQL?",
        "True or False: A stack uses LIFO ordering.",
        "Name the keyword used to define a Python function.",
        "State the output of len([1, 2, 3]).",
    ]
    medium_texts = [
        "Explain the difference between a list and a tuple.",
        "Compare INNER JOIN and LEFT JOIN in SQL.",
        "Describe how separate chaining resolves hash collisions.",
        "Summarize the role of virtual memory in operating systems.",
        "Contrast BFS and DFS traversal strategies.",
        "Explain how Python decorators modify functions.",
    ]
    hard_texts = [
        "Design a distributed LRU cache and evaluate its trade-offs.",
        "Architect a fault-tolerant job scheduler and justify your locking strategy.",
        "Evaluate memoization versus tabulation and critique space complexity.",
        "Refactor a monolithic notification service using the Strategy pattern.",
        "Design a custom thread-safe priority queue and analyze worst-case contention.",
        "Propose a deadlock-free resource allocation protocol and defend its correctness.",
    ]

    texts = easy_texts + medium_texts + hard_texts
    labels = ["Easy"] * 6 + ["Medium"] * 6 + ["Hard"] * 6

    # Well-separated 8-D synthetic embeddings per difficulty cluster
    easy_emb = np.tile([3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], (6, 1)) + rng.normal(0, 0.05, (6, 8))
    med_emb = np.tile([0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], (6, 1)) + rng.normal(0, 0.05, (6, 8))
    hard_emb = np.tile([0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0], (6, 1)) + rng.normal(0, 0.05, (6, 8))
    embeddings = np.vstack([easy_emb, med_emb, hard_emb]).astype(np.float32)

    clf = LocalDifficultyClassifier(model_path=model_path, confidence_threshold=0.75)
    train_info = clf.train(texts, embeddings, labels)
    assert train_info["trained"] is True
    assert train_info["train_accuracy"] >= 0.95
    assert model_path.exists()

    # Reload into a brand-new instance from the persisted .joblib file
    reloaded = LocalDifficultyClassifier(model_path=model_path, confidence_threshold=0.75)
    assert reloaded.load() is True
    assert reloaded.is_trained is True

    # Test high-confidence predictions + an ambiguous boundary sample
    probe_texts = [
        "Define a Python dictionary and list its basic operations.",
        "Design and architect a scalable microservice and evaluate its bottlenecks.",
        "General computer science statement with neutral phrasing.",
    ]
    probe_emb = np.array(
        [
            [3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # Clearly Easy
            [0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # Clearly Hard
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0],  # Ambiguous centroid
        ],
        dtype=np.float32,
    )
    preds = reloaded.predict_with_confidence(probe_texts, probe_emb)
    assert preds[0][0] == "Easy" and preds[0][1] >= 0.75
    assert preds[1][0] == "Hard" and preds[1][1] >= 0.75
    assert preds[2][0] is None and preds[2][1] < 0.75  # Routed back to Gemini


# ---------------------------------------------------------------------------
# (c) PCA + K-Means Clustering & Weak-Topic Gap Detection
# ---------------------------------------------------------------------------


def test_clustering_and_weak_topic_gap_detection(temp_db_url: str) -> None:
    """run_topic_clustering selects optimal K, persists cluster_id, and gap detector flags weak topics."""
    rng = np.random.default_rng(7)
    centers = [
        np.array([5.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 5.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32),
        np.array([0.0, 0.0, 5.0, 0.0, 0.0, 0.0], dtype=np.float32),
    ]

    q_ids: List[int] = []
    embs: List[np.ndarray] = []
    with get_session(temp_db_url) as session:
        for c_idx, center in enumerate(centers):
            for i in range(6):
                q = create_question(
                    session,
                    f"Cluster {c_idx} question number {i}?",
                    topic=f"Topic {c_idx}",
                )
                q_ids.append(q.id)
                embs.append(center + rng.normal(0, 0.1, size=center.shape).astype(np.float32))

        cluster_info = run_topic_clustering(
            q_ids, np.vstack(embs), db_session=session, min_k=2, max_k=6
        )

    assert cluster_info["optimal_k"] == 3
    assert cluster_info["silhouette_score"] is not None
    assert cluster_info["silhouette_score"] > 0.7
    assert len(cluster_info["cluster_assignments"]) == 18

    with get_session(temp_db_url) as session:
        stored = get_all_questions(session)
        assert all(q.cluster_id is not None for q in stored)
        assert len({q.cluster_id for q in stored}) == 3

    # Weak-topic gap detection test
    topic_samples = (
        [{"topic": "Python Fundamentals"}] * 12
        + [{"topic": "Data Structures"}] * 12
        + [{"topic": "Algorithms & Complexity"}] * 12
        + [{"topic": "Object-Oriented Programming"}] * 11
        + [{"topic": "Databases & SQL"}] * 10
        + [{"topic": "Operating Systems & Concurrency"}] * 10
        + [{"topic": "Cybersecurity & Cryptography"}] * 3
    )
    weak = detect_weakly_covered_topics(topic_samples)
    assert len(weak) == 1
    assert weak[0]["topic"] == "Cybersecurity & Cryptography"
    assert weak[0]["count"] == 3
    assert weak[0]["share"] < 0.10
    assert len(weak[0]["reasons"]) == 2  # Both < 10% share and > 1 SD below mean


# ---------------------------------------------------------------------------
# (d) End-to-End QuestionBankPipeline on sample_questions.csv (Mocked Gemini)
# ---------------------------------------------------------------------------


def test_pipeline_end_to_end_on_sample_questions(
    tmp_path: Path, temp_db_url: str
) -> None:
    """QuestionBankPipeline executes Stages 1-5 on sample_questions.csv with mocked Gemini."""
    cache_path = tmp_path / "pipeline_embeddings.npz"
    model_path = tmp_path / "pipeline_classifier.joblib"
    mock_client = _make_mock_gemini_client()

    progress_events: List[Tuple[str, float]] = []

    pipeline = QuestionBankPipeline(
        database_url=temp_db_url,
        cache_path=cache_path,
        classifier_model_path=model_path,
        gemini_client=mock_client,
    )
    result = pipeline.run(
        SAMPLE_CSV,
        use_llm=True,
        progress_callback=lambda step, pct: progress_events.append((step, pct)),
    )

    assert result.ingestion.total_rows == 70
    assert result.ingestion.newly_added == 70
    assert result.total_active_questions == 70
    assert result.similarity_pairs_flagged == 6
    # Unique questions only sent to Gemini (64 = 70 - 6 pending duplicate twins)
    assert result.classified_via_llm == 64
    assert result.propagated_to_similar == 6
    assert result.clustering["optimal_k"] >= 2
    assert result.clustering["silhouette_score"] is not None

    # Weakly covered topic (Cybersecurity & Cryptography, 3/70 = 4.3%) must be detected
    weak_names = [entry["topic"] for entry in result.weak_topics]
    assert "Cybersecurity & Cryptography" in weak_names

    # Progress callback tracked monotonically through completion
    assert len(progress_events) >= 5
    assert progress_events[-1][1] == 1.0
    pcts = [p for _, p in progress_events]
    assert pcts == sorted(pcts)

    # Confirm SQLite records have topic, difficulty, bloom_level, and cluster_id populated
    with get_session(temp_db_url) as session:
        stored = get_all_questions(session)
        assert len(stored) == 70
        for q in stored:
            assert q.topic is not None and q.topic.strip() != ""
            assert q.difficulty in {"Easy", "Medium", "Hard"}
            assert q.bloom_level in {b.value for b in BloomLevel}
            assert q.cluster_id is not None

    # Offline mode (use_llm=False) re-run must not invoke Gemini at all
    prev_calls = mock_client.models.generate_content.call_count
    offline_result = pipeline.run_on_existing(use_llm=False)
    assert mock_client.models.generate_content.call_count == prev_calls
    assert offline_result.total_active_questions == 70


def test_offline_fallback_classifier_and_api_outage_recovery(
    tmp_path: Path, temp_db_url: str
) -> None:
    """Offline Bloom's Taxonomy Fallback categorizes 100% of questions when offline or when Gemini fails."""
    from src.difficulty_classifier import OfflineFallbackClassifier

    # 1. Simulate presentation-day API failure (403 CONSUMER_SUSPENDED) with use_llm=True
    broken_client = MagicMock()
    broken_client.models.generate_content.side_effect = RuntimeError(
        "403 PERMISSION_DENIED: Consumer 'projects/123' has been suspended (CONSUMER_SUSPENDED)"
    )

    pipeline = QuestionBankPipeline(
        database_url=temp_db_url,
        cache_path=tmp_path / "fallback_emb.npz",
        classifier_model_path=tmp_path / "fallback_clf.joblib",
        gemini_client=broken_client,
    )
    res = pipeline.run(SAMPLE_CSV, use_llm=True)

    assert res.classified_via_llm == 0
    assert len(res.llm_errors) == 1
    assert res.classified_via_fallback == 64
    assert res.propagated_to_similar == 6
    assert res.topics_discovered == 7
    assert any(w["topic"] == "Cybersecurity & Cryptography" for w in res.weak_topics)

    with get_session(temp_db_url) as session:
        all_qs = get_all_questions(session)
        assert len(all_qs) == 70
        for q in all_qs:
            assert q.topic and q.topic.strip()
            assert q.difficulty in {"Easy", "Medium", "Hard"}
            assert q.bloom_level in {b.value for b in BloomLevel}
            assert q.question_type in {qt.value for qt in QuestionType}
            assert q.cluster_id is not None

    # 2. Verify allowed_topics constraint & AI/DS domain detection in OfflineFallbackClassifier
    fb = OfflineFallbackClassifier()
    ai_items = fb.classify_questions(
        [
            (1, "Design a Retrieval-Augmented Generation (RAG) pipeline with LoRA fine-tuning."),
            (2, "True or False: Non-Maximum Suppression removes overlapping YOLO bounding boxes."),
            (3, "Explain how Apriori prunes infrequent candidate itemsets."),
        ]
    )
    assert ai_items[0].topic == "Generative AI"
    assert ai_items[0].bloom_level == BloomLevel.CREATE
    assert ai_items[0].difficulty == DifficultyLevel.HARD
    assert ai_items[1].topic == "Computer Vision"
    assert ai_items[1].question_type == QuestionType.TRUE_FALSE
    assert ai_items[2].topic == "Data Mining"

    constrained = fb.classify_questions(
        [(10, "Compare Ridge and Lasso penalties.")],
        allowed_topics=["Supervised Regression", "Deep Neural Nets"],
    )
    assert constrained[0].topic in {"Supervised Regression", "Deep Neural Nets"}

    # 3. Verify offline gap-question drafting fallback when API fails
    offline_drafts = generate_gap_questions(
        "Generative AI",
        count=3,
        client=broken_client,
        max_retries=1,
        sleep_fn=lambda _: None,
    )
    assert len(offline_drafts) == 3
    assert all(d["topic"] == "Generative AI" for d in offline_drafts)


def test_builtin_2000_question_banks_catalog_and_schema(temp_db_url: str) -> None:
    """Verify all 7 categorized AI/DS banks (~2,040 Qs) exist, conform to schemas, and ingest cleanly."""
    from src.data_processing import (
        ingest_dataframe,
        list_builtin_question_banks,
        load_builtin_question_banks,
    )
    from src.database import clear_database, compute_text_hash

    catalog = list_builtin_question_banks()
    ai_banks = [b for b in catalog if b["key"] != "cs_python_sample"]
    assert len(ai_banks) == 7
    assert all(b["exists"] for b in ai_banks)

    expected_domains = {
        "Machine Learning",
        "Deep Learning",
        "Data Analysis",
        "Data Mining",
        "Natural Language Processing",
        "Computer Vision",
        "Generative AI",
    }
    assert {b["domain"] for b in ai_banks} == expected_domains

    combined_df = load_builtin_question_banks([b["key"] for b in ai_banks])
    assert len(combined_df) >= 2000
    assert combined_df[["question_text", "question_type", "topic", "difficulty", "bloom_level", "answer_key"]].isna().sum().sum() == 0
    assert set(combined_df["difficulty"].unique()) == {"Easy", "Medium", "Hard"}
    assert set(combined_df["question_type"].unique()).issubset({qt.value for qt in QuestionType})
    assert set(combined_df["bloom_level"].unique()).issubset({bl.value for bl in BloomLevel})
    assert combined_df["question_text"].map(compute_text_hash).nunique() == len(combined_df)

    # Verify clean ingestion of a subset + clear_database reset
    sample_slice = combined_df.head(50)
    summary = ingest_dataframe(sample_slice, database_url=temp_db_url)
    assert summary.newly_added == 50

    cleared = clear_database(database_url=temp_db_url)
    assert cleared["questions_deleted"] == 50
    with get_session(temp_db_url) as session:
        assert len(get_all_questions(session)) == 0

