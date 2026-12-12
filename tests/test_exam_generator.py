"""Phase 3 tests: Analytics engine, PuLP ILP exam generator, swap/approval, and DOCX/PDF export."""

from __future__ import annotations

import io
from collections import Counter
from pathlib import Path
from typing import Dict, List

import pytest
from docx import Document

from src.analytics import (
    get_difficulty_distribution,
    get_full_analytics_summary,
    get_kpis,
    get_question_type_distribution,
    get_questions_dataframe,
    get_topic_difficulty_matrix,
    get_topic_distribution,
    get_usage_frequency_stats,
    update_verified_questions,
)
from src.database import (
    Exam,
    ExamQuestion,
    Question,
    create_question,
    create_similarity_pair,
    get_all_exams,
    get_session,
    init_db,
    reset_engine_cache,
)
from src.exam_generator import SmartExamGenerator, compute_difficulty_targets
from src.exporter import export_to_docx, export_to_pdf, sanitize_pdf_text
from src.schemas import DifficultyLevel, ExamConstraints, QuestionType


@pytest.fixture()
def temp_db_url(tmp_path: Path):
    """Isolated temporary SQLite database URL for Phase 3 tests."""
    db_file = tmp_path / "test_phase3.db"
    url = f"sqlite:///{db_file.as_posix()}"
    init_db(url)
    yield url
    reset_engine_cache()


def _seed_balanced_bank(database_url: str) -> Dict[str, List[int]]:
    """Seed a controlled 24-question bank across 3 topics, 3 difficulties, and 4 types."""
    specs = [
        # Python (10 questions)
        ("Define a Python list.", "MCQ", "Python", "Easy", "Remember", 0, True),
        ("What is a Python tuple?", "True/False", "Python", "Easy", "Remember", 2, False),
        ("Explain Python slicing.", "Short Answer", "Python", "Easy", "Understand", 5, False),
        ("Explain Python decorators.", "Short Answer", "Python", "Medium", "Understand", 1, True),
        ("Compare shallow and deep copy.", "Short Answer", "Python", "Medium", "Understand", 4, False),
        ("Which keyword yields lazily?", "MCQ", "Python", "Medium", "Apply", 0, False),
        ("True or False: GIL allows parallel threads.", "True/False", "Python", "Medium", "Understand", 3, False),
        ("Trace list comprehension behavior.", "Short Answer", "Python", "Medium", "Apply", 2, False),
        ("Design a Fibonacci iterator class.", "Essay", "Python", "Hard", "Create", 0, True),
        ("Evaluate CPython memory management.", "Essay", "Python", "Hard", "Evaluate", 6, False),
        # Databases (10 questions)
        ("What does ACID stand for?", "Short Answer", "Databases", "Easy", "Remember", 1, True),
        ("True or False: Primary keys allow NULL.", "True/False", "Databases", "Easy", "Remember", 0, False),
        ("Which SQL clause filters groups?", "MCQ", "Databases", "Easy", "Remember", 3, False),
        ("Compare INNER JOIN and LEFT JOIN.", "Short Answer", "Databases", "Medium", "Understand", 0, False),
        ("Explain foreign key cascades.", "Short Answer", "Databases", "Medium", "Understand", 2, False),
        ("Which anomaly is a Phantom Read?", "MCQ", "Databases", "Medium", "Analyze", 1, False),
        ("True or False: Indexes speed up reads.", "True/False", "Databases", "Medium", "Understand", 4, False),
        ("Compare B-Tree and Hash indexes.", "Short Answer", "Databases", "Medium", "Analyze", 0, True),
        ("Explain 1NF, 2NF, and 3NF normalization.", "Essay", "Databases", "Hard", "Evaluate", 1, False),
        ("Design a sharded relational schema.", "Essay", "Databases", "Hard", "Create", 5, False),
        # Security (2 questions — intentionally underrepresented < 10%)
        ("Compare symmetric and asymmetric encryption.", "Short Answer", "Security", "Medium", "Understand", 0, False),
        ("Explain how parameterized queries stop SQLi.", "MCQ", "Security", "Hard", "Analyze", 2, False),
    ]

    ids_by_topic: Dict[str, List[int]] = {}
    with get_session(database_url) as session:
        for text, q_type, topic, diff, bloom, usage, verified in specs:
            q = create_question(
                session,
                text,
                question_type=q_type,
                answer_key=f"Model answer for: {text}",
                topic=topic,
                difficulty=diff,
                bloom_level=bloom,
                usage_count=usage,
                is_verified=verified,
            )
            ids_by_topic.setdefault(topic, []).append(q.id)

        # Also add 1 marked duplicate that must be excluded from candidate pool & KPIs
        create_question(
            session,
            "Duplicate excluded question.",
            question_type="MCQ",
            answer_key="Duplicate",
            topic="Python",
            difficulty="Easy",
            bloom_level="Remember",
            usage_count=0,
            is_duplicate=True,
        )
    return ids_by_topic


# ---------------------------------------------------------------------------
# Scenario 1: Exact Ratio Fulfillment & Question Types
# ---------------------------------------------------------------------------


def test_exact_ratio_fulfillment_and_question_types(temp_db_url: str) -> None:
    """ILP solver fulfills total count, Largest Remainder difficulty ratios, types, and topic coverage."""
    # Largest Remainder rounding sanity check
    targets_7 = compute_difficulty_targets(
        7,
        {
            DifficultyLevel.EASY: 0.3,
            DifficultyLevel.MEDIUM: 0.5,
            DifficultyLevel.HARD: 0.2,
        },
    )
    assert sum(targets_7.values()) == 7
    assert targets_7 == {"Easy": 2, "Medium": 4, "Hard": 1}

    _seed_balanced_bank(temp_db_url)
    generator = SmartExamGenerator(database_url=temp_db_url)

    constraints = ExamConstraints(
        total_questions=10,
        topics=["Python", "Databases"],
        difficulty_ratios={
            DifficultyLevel.EASY: 0.3,
            DifficultyLevel.MEDIUM: 0.5,
            DifficultyLevel.HARD: 0.2,
        },
        question_types={
            QuestionType.MCQ: 2,
            QuestionType.TRUE_FALSE: 2,
            QuestionType.SHORT_ANSWER: 4,
            QuestionType.ESSAY: 2,
        },
        similarity_exclusion_threshold=0.80,
    )

    result = generator.generate_exam(constraints)
    assert result.feasible is True
    assert len(result.selected_questions) == 10
    assert len(set(result.selected_ids)) == 10

    diff_counts = Counter(q.difficulty for q in result.selected_questions)
    type_counts = Counter(q.question_type for q in result.selected_questions)
    topic_counts = Counter(q.topic for q in result.selected_questions)

    assert diff_counts == {"Easy": 3, "Medium": 5, "Hard": 2}
    assert type_counts == {
        "MCQ": 2,
        "True/False": 2,
        "Short Answer": 4,
        "Essay": 2,
    }
    assert set(topic_counts.keys()) == {"Python", "Databases"}
    assert all(not q.is_duplicate for q in result.selected_questions)


# ---------------------------------------------------------------------------
# Scenario 2: Semantic Mutual Exclusion (x_i + x_j <= 1)
# ---------------------------------------------------------------------------


def test_semantic_mutual_exclusion(temp_db_url: str) -> None:
    """Two questions with similarity >= threshold are NEVER selected together."""
    with get_session(temp_db_url) as session:
        q1 = create_question(
            session,
            "What is the difference between a list and a tuple?",
            question_type="Short Answer",
            topic="Python",
            difficulty="Easy",
            usage_count=0,
        )
        q2 = create_question(
            session,
            "How do Python lists and tuples differ in mutability?",
            question_type="Short Answer",
            topic="Python",
            difficulty="Easy",
            usage_count=0,
        )
        q3 = create_question(
            session,
            "What is a Python dictionary comprehension?",
            question_type="Short Answer",
            topic="Python",
            difficulty="Easy",
            usage_count=10,
        )
        pair = create_similarity_pair(
            session, q1.id, q2.id, similarity_score=0.91, status="pending"
        )
        q1_id, q2_id, q3_id, pair_id = q1.id, q2.id, q3.id, pair.id

    generator = SmartExamGenerator(database_url=temp_db_url)
    constraints = ExamConstraints(
        total_questions=2,
        difficulty_ratios={DifficultyLevel.EASY: 1.0},
        similarity_exclusion_threshold=0.80,
    )

    result = generator.generate_exam(constraints)
    assert result.feasible is True
    selected_set = set(result.selected_ids)
    # q1 and q2 MUST NOT both be picked even though both have usage_count=0
    assert not ({q1_id, q2_id}.issubset(selected_set))
    assert q3_id in selected_set
    assert result.total_usage_score == 10

    # If the pair is explicitly ignored, both q1 and q2 become eligible together
    with get_session(temp_db_url) as session:
        from src.database import update_similarity_pair_status

        update_similarity_pair_status(session, pair_id, "ignored")

    result_after_ignore = generator.generate_exam(constraints)
    assert result_after_ignore.feasible is True
    assert set(result_after_ignore.selected_ids) == {q1_id, q2_id}
    assert result_after_ignore.total_usage_score == 0


# ---------------------------------------------------------------------------
# Scenario 3: Freshness Optimization (Minimize sum(usage_count * x_i))
# ---------------------------------------------------------------------------


def test_freshness_optimization_prefers_lowest_usage(temp_db_url: str) -> None:
    """Solver consistently picks the questions with the lowest usage_count."""
    usages = [8, 5, 0, 12, 1, 3]
    id_to_usage: Dict[int, int] = {}
    with get_session(temp_db_url) as session:
        for idx, u in enumerate(usages):
            q = create_question(
                session,
                f"Medium algorithms question #{idx}?",
                question_type="Short Answer",
                topic="Algorithms",
                difficulty="Medium",
                usage_count=u,
            )
            id_to_usage[q.id] = u

    generator = SmartExamGenerator(database_url=temp_db_url)
    constraints = ExamConstraints(
        total_questions=3,
        difficulty_ratios={DifficultyLevel.MEDIUM: 1.0},
    )

    result = generator.generate_exam(constraints)
    assert result.feasible is True
    picked_usages = sorted(id_to_usage[qid] for qid in result.selected_ids)
    assert picked_usages == [0, 1, 3]
    assert result.total_usage_score == 4


# ---------------------------------------------------------------------------
# Scenario 4: Infeasibility Diagnostics & Closest Feasible Suggestion
# ---------------------------------------------------------------------------


def test_infeasibility_diagnostics_and_feasible_suggestion(temp_db_url: str) -> None:
    """Impossible constraints return structured deficit report and a provably feasible suggestion."""
    _seed_balanced_bank(temp_db_url)  # Has 5 Hard active questions total (2 Python, 2 DB, 1 Security)
    generator = SmartExamGenerator(database_url=temp_db_url)

    impossible_constraints = ExamConstraints(
        total_questions=10,
        topics=["Python", "Databases"],  # Only 4 Hard questions in these 2 topics
        difficulty_ratios={DifficultyLevel.HARD: 1.0},
    )

    result = generator.generate_exam(impossible_constraints)
    assert result.feasible is False
    assert result.diagnostics is not None

    deficits = result.diagnostics["deficits"]
    hard_deficits = [d for d in deficits if d["constraint"] == "difficulty" and d["key"] == "Hard"]
    assert len(hard_deficits) == 1
    assert hard_deficits[0]["requested"] == 10
    assert hard_deficits[0]["available"] == 4
    assert hard_deficits[0]["deficit"] == 6
    assert any("Requested 10 Hard questions, only 4 available" in m for m in result.diagnostics["messages"])

    # Suggested constraints must actually solve as feasible when re-submitted
    suggested = result.diagnostics["suggested_constraints"]
    assert suggested is not None
    suggested_constraints = ExamConstraints(
        total_questions=suggested["total_questions"],
        topics=suggested["topics"],
        difficulty_ratios={
            DifficultyLevel(k): v for k, v in suggested["difficulty_ratios"].items()
        },
        similarity_exclusion_threshold=suggested["similarity_exclusion_threshold"],
    )
    retry_result = generator.generate_exam(suggested_constraints)
    assert retry_result.feasible is True
    assert len(retry_result.selected_ids) == suggested["total_questions"]


# ---------------------------------------------------------------------------
# Scenario 5: Question Swap & Atomic Exam Approval
# ---------------------------------------------------------------------------


def test_swap_question_and_approve_exam(temp_db_url: str) -> None:
    """swap_question avoids similar candidates and picks lowest usage; approve_exam increments usage_count."""
    with get_session(temp_db_url) as session:
        q_keep = create_question(
            session,
            "Explain merge sort time complexity.",
            question_type="Short Answer",
            topic="Algorithms",
            difficulty="Medium",
            usage_count=0,
        )
        q_replace = create_question(
            session,
            "Explain quicksort pivot selection.",
            question_type="Short Answer",
            topic="Algorithms",
            difficulty="Medium",
            usage_count=1,
        )
        q_similar_blocked = create_question(
            session,
            "State the time complexity of merge sort.",
            question_type="Short Answer",
            topic="Algorithms",
            difficulty="Medium",
            usage_count=0,
        )
        q_best_alt = create_question(
            session,
            "Compare BFS and DFS graph traversal.",
            question_type="Short Answer",
            topic="Algorithms",
            difficulty="Medium",
            usage_count=2,
        )
        q_higher_usage_alt = create_question(
            session,
            "Explain Dijkstra's greedy relaxation step.",
            question_type="Short Answer",
            topic="Algorithms",
            difficulty="Medium",
            usage_count=7,
        )
        # Link q_similar_blocked with q_keep so swap MUST skip q_similar_blocked
        create_similarity_pair(
            session, q_keep.id, q_similar_blocked.id, similarity_score=0.89, status="pending"
        )
        keep_id, replace_id, best_alt_id, high_usage_id = (
            q_keep.id,
            q_replace.id,
            q_best_alt.id,
            q_higher_usage_alt.id,
        )

    generator = SmartExamGenerator(database_url=temp_db_url)
    constraints = ExamConstraints(
        total_questions=2,
        topics=["Algorithms"],
        difficulty_ratios={DifficultyLevel.MEDIUM: 1.0},
        similarity_exclusion_threshold=0.80,
    )

    replacement = generator.swap_question(
        current_exam_ids=[keep_id, replace_id],
        question_id_to_replace=replace_id,
        constraints=constraints,
    )
    assert replacement is not None
    assert replacement.id == best_alt_id  # Skipped similar q_similar_blocked and beat high_usage

    # Approve the finalized exam [keep_id, best_alt_id]
    with get_session(temp_db_url) as session:
        exam_id = generator.approve_exam(
            title="Algorithms Midterm",
            question_ids=[keep_id, best_alt_id],
            constraints=constraints,
            session=session,
        )
        assert exam_id > 0

    with get_session(temp_db_url) as session:
        exams = get_all_exams(session)
        assert len(exams) == 1
        assert exams[0].title == "Algorithms Midterm"
        assert exams[0].total_questions == 2
        assert len(exams[0].exam_questions) == 2

        # Usage incremented +1 ONLY for selected questions
        assert session.get(Question, keep_id).usage_count == 1
        assert session.get(Question, best_alt_id).usage_count == 3
        assert session.get(Question, replace_id).usage_count == 1
        assert session.get(Question, high_usage_id).usage_count == 7


# ---------------------------------------------------------------------------
# Scenario 6: Analytics Engine & DOCX/PDF Exporters
# ---------------------------------------------------------------------------


def test_analytics_and_exporters(temp_db_url: str, tmp_path: Path) -> None:
    """analytics.py computes accurate KPIs/matrices and exporter.py generates valid DOCX & PDF bytes."""
    ids_by_topic = _seed_balanced_bank(temp_db_url)

    with get_session(temp_db_url) as session:
        create_similarity_pair(
            session,
            ids_by_topic["Python"][0],
            ids_by_topic["Python"][1],
            similarity_score=0.87,
            status="pending",
        )

        kpis = get_kpis(session)
        assert kpis["total_questions"] == 22  # Excludes the 1 marked duplicate
        assert kpis["total_topics"] == 3
        assert kpis["potential_duplicates"] == 1
        assert kpis["verified_questions"] == 5

        diff_df = get_difficulty_distribution(session)
        diff_map = dict(zip(diff_df["difficulty"], diff_df["count"]))
        assert diff_map == {"Easy": 6, "Medium": 11, "Hard": 5}

        topic_df = get_topic_distribution(session)
        weak_rows = topic_df[topic_df["is_weak"]]
        assert "Security" in weak_rows["topic"].tolist()

        matrix = get_topic_difficulty_matrix(session)
        assert list(matrix.columns[:3]) == ["Easy", "Medium", "Hard"]
        assert int(matrix.loc["Python", "Medium"]) == 5
        assert int(matrix.loc["Security", "Easy"]) == 0

        type_df = get_question_type_distribution(session)
        assert int(type_df["count"].sum()) == 22

        usage_stats = get_usage_frequency_stats(session, top_n=3)
        assert usage_stats["max_usage"] == 6
        assert usage_stats["never_used_count"] == 7
        assert len(usage_stats["most_used_questions"]) == 3

        full_summary = get_full_analytics_summary(session)
        assert full_summary["total_questions"] == 22
        assert any(w["topic"] == "Security" for w in full_summary["weak_topics"])

    # Verify DataFrame & manual edit helper
    df = get_questions_dataframe(database_url=temp_db_url)
    assert len(df) == 22
    edited_count = update_verified_questions(
        [{"id": ids_by_topic["Security"][0], "difficulty": "Hard"}],
        database_url=temp_db_url,
    )
    assert edited_count == 1

    # Verify DOCX and PDF exports (including Unicode punctuation safety)
    sample_questions = [
        {
            "question_text": "Compare “list” and ‘tuple’ — when is O(n) ≤ O(n log n)?",
            "question_type": "Short Answer",
            "answer_key": "Lists are mutable; tuples are immutable → safe as dict keys.",
            "topic": "Python",
            "difficulty": "Easy",
            "bloom_level": "Understand",
        },
        {
            "question_text": "Design a fault-tolerant cache… justify eviction policy.",
            "question_type": "Essay",
            "answer_key": "Combine a hash map with a doubly linked list for O(1) LRU.",
            "topic": "Data Structures",
            "difficulty": "Hard",
            "bloom_level": "Create",
        },
    ]

    assert "->" in sanitize_pdf_text("A → B ≤ C")

    docx_student = export_to_docx("CS101 Exam", sample_questions, include_answers=False)
    docx_key = export_to_docx("CS101 Exam", sample_questions, include_answers=True)
    assert isinstance(docx_student, bytes) and len(docx_student) > 1000
    assert isinstance(docx_key, bytes) and len(docx_key) > len(docx_student)

    # Parse generated DOCX bytes to verify Student Copy omits answers & Answer Key includes them
    student_doc_text = "\n".join(p.text for p in Document(io.BytesIO(docx_student)).paragraphs)
    key_doc_text = "\n".join(p.text for p in Document(io.BytesIO(docx_key)).paragraphs)
    assert "Student Copy" in student_doc_text
    assert "Answer Key:" not in student_doc_text
    assert "Instructor Answer Key" in key_doc_text
    assert "Answer Key:" in key_doc_text
    assert "Bloom Level: Create" in key_doc_text

    pdf_student = export_to_pdf(
        "CS101 Exam — Fall",
        sample_questions,
        include_answers=False,
        output_path=tmp_path / "student.pdf",
    )
    pdf_key = export_to_pdf(
        "CS101 Exam — Fall",
        sample_questions,
        include_answers=True,
        output_path=tmp_path / "key.pdf",
    )
    assert isinstance(pdf_student, bytes) and pdf_student.startswith(b"%PDF-")
    assert isinstance(pdf_key, bytes) and pdf_key.startswith(b"%PDF-")
    assert (tmp_path / "student.pdf").exists()
    assert (tmp_path / "key.pdf").exists()


def test_ui_support_helpers(temp_db_url: str) -> None:
    """Verify UI-facing helpers added in src/ work cleanly without SQL inside app/."""
    from src.analytics import get_approved_exams_summary
    from src.exam_generator import question_to_dict
    from src.llm_classifier import is_gemini_configured
    from src.pipeline import insert_generated_questions

    assert is_gemini_configured("") is False
    assert is_gemini_configured("your_gemini_api_key_here") is False
    assert is_gemini_configured("AIza-fake-test-key") is True

    drafts = [
        {
            "question_text": "What is TLS certificate pinning?",
            "question_type": "Short Answer",
            "difficulty": "Medium",
            "bloom_level": "Understand",
            "topic": "Cybersecurity",
            "answer_key": "Associating a host with its expected X.509 certificate or public key.",
        },
        {
            "question_text": "  what is tls certificate pinning?  ",
            "question_type": "Short Answer",
            "difficulty": "Medium",
            "bloom_level": "Understand",
            "topic": "Cybersecurity",
            "answer_key": "Duplicate draft.",
        },
    ]
    res = insert_generated_questions(drafts, database_url=temp_db_url)
    assert res["added_count"] == 1
    assert res["skipped_duplicates"] == 1

    with get_session(temp_db_url) as session:
        q = session.get(Question, res["added_ids"][0])
        assert q is not None
        as_dict = question_to_dict(q)
        assert as_dict["topic"] == "Cybersecurity"
        assert as_dict["is_verified"] is True

    generator = SmartExamGenerator(database_url=temp_db_url)
    generator.approve_exam(
        title="Security Quiz",
        question_ids=res["added_ids"],
        constraints={"total_questions": 1},
    )
    history = get_approved_exams_summary(database_url=temp_db_url)
    assert len(history) == 1
    assert history[0]["title"] == "Security Quiz"

