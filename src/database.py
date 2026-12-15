"""Database layer using SQLAlchemy for the Smart Question Bank Analysis Application."""

from __future__ import annotations

import hashlib
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional, Sequence

from sqlalchemy import (
    Boolean,
    DateTime,
    Engine,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    UniqueConstraint,
    create_engine,
    delete,
    event,
    func,
    select,
)
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    Session,
    mapped_column,
    relationship,
    sessionmaker,
)

from config.settings import DATABASE_URL, PROJECT_ROOT


class Base(DeclarativeBase):
    """Base class for all SQLAlchemy ORM models."""


class Question(Base):
    """Central repository of questions and their analytical metadata."""

    __tablename__ = "questions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    text_hash: Mapped[str] = mapped_column(
        String(64), unique=True, nullable=False, index=True
    )
    question_text: Mapped[str] = mapped_column(Text, nullable=False)
    question_type: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    answer_key: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    topic: Mapped[Optional[str]] = mapped_column(String(150), nullable=True, index=True)
    difficulty: Mapped[Optional[str]] = mapped_column(
        String(20), nullable=True, index=True
    )
    bloom_level: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    cluster_id: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    usage_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    is_duplicate: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    is_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )

    exam_links: Mapped[List["ExamQuestion"]] = relationship(
        back_populates="question", cascade="all, delete-orphan"
    )

    def __repr__(self) -> str:
        preview = (
            self.question_text[:40] + "..."
            if len(self.question_text) > 40
            else self.question_text
        )
        return f"<Question(id={self.id}, topic={self.topic!r}, text={preview!r})>"


class SimilarityPair(Base):
    """Flagged semantically similar question pairs for review and ILP exclusion."""

    __tablename__ = "similarity_pairs"
    __table_args__ = (
        UniqueConstraint("question_a_id", "question_b_id", name="uq_similarity_pair"),
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    question_a_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("questions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    question_b_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("questions.id", ondelete="CASCADE"), nullable=False, index=True
    )
    similarity_score: Mapped[float] = mapped_column(Float, nullable=False)
    status: Mapped[str] = mapped_column(
        String(20), nullable=False, default="pending"
    )  # pending | resolved | ignored

    question_a: Mapped[Question] = relationship(foreign_keys=[question_a_id])
    question_b: Mapped[Question] = relationship(foreign_keys=[question_b_id])

    def __repr__(self) -> str:
        return (
            f"<SimilarityPair(id={self.id}, a={self.question_a_id}, "
            f"b={self.question_b_id}, score={self.similarity_score:.3f}, "
            f"status={self.status!r})>"
        )


class Exam(Base):
    """Audit log of finalized and approved exams."""

    __tablename__ = "exams"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(255), nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=lambda: datetime.now(timezone.utc),
    )
    total_questions: Mapped[int] = mapped_column(Integer, nullable=False)
    config_json: Mapped[str] = mapped_column(Text, nullable=False)

    exam_questions: Mapped[List["ExamQuestion"]] = relationship(
        back_populates="exam",
        cascade="all, delete-orphan",
        order_by="ExamQuestion.order_index",
    )

    def __repr__(self) -> str:
        return f"<Exam(id={self.id}, title={self.title!r}, total={self.total_questions})>"


class ExamQuestion(Base):
    """Many-to-many ordered association between exams and questions."""

    __tablename__ = "exam_questions"

    exam_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("exams.id", ondelete="CASCADE"), primary_key=True
    )
    question_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("questions.id", ondelete="CASCADE"), primary_key=True
    )
    order_index: Mapped[int] = mapped_column(Integer, nullable=False)

    exam: Mapped[Exam] = relationship(back_populates="exam_questions")
    question: Mapped[Question] = relationship(back_populates="exam_links")

    def __repr__(self) -> str:
        return (
            f"<ExamQuestion(exam_id={self.exam_id}, question_id={self.question_id}, "
            f"order_index={self.order_index})>"
        )


# ---------------------------------------------------------------------------
# Hashing Utility
# ---------------------------------------------------------------------------


def compute_text_hash(text: str) -> str:
    """Compute a deterministic SHA-256 hash of lowercased, whitespace-normalized text."""
    normalized = " ".join(text.strip().lower().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Engine & Session Management
# ---------------------------------------------------------------------------

_ENGINE_CACHE: Dict[str, Engine] = {}
_SESSION_FACTORY_CACHE: Dict[str, sessionmaker[Session]] = {}


def _resolve_database_url(database_url: Optional[str] = None) -> str:
    """Resolve relative SQLite URLs against PROJECT_ROOT and ensure parent dirs exist."""
    url = database_url or DATABASE_URL
    if url.startswith("sqlite:///") and url != "sqlite:///:memory:":
        raw_path = url[len("sqlite:///") :]
        db_path = Path(raw_path)
        if not db_path.is_absolute():
            db_path = (PROJECT_ROOT / db_path).resolve()
        db_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{db_path.as_posix()}"
    return url


def _enable_sqlite_foreign_keys(dbapi_connection: Any, _connection_record: Any) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.close()


def get_engine(database_url: Optional[str] = None) -> Engine:
    """Return a cached SQLAlchemy engine for the given (or default) database URL."""
    resolved_url = _resolve_database_url(database_url)
    if resolved_url not in _ENGINE_CACHE:
        connect_args = (
            {"check_same_thread": False} if resolved_url.startswith("sqlite:") else {}
        )
        engine = create_engine(resolved_url, connect_args=connect_args, future=True)
        if resolved_url.startswith("sqlite:"):
            event.listen(engine, "connect", _enable_sqlite_foreign_keys)
        _ENGINE_CACHE[resolved_url] = engine
    return _ENGINE_CACHE[resolved_url]


def get_session_factory(database_url: Optional[str] = None) -> sessionmaker[Session]:
    """Return a cached sessionmaker bound to the resolved engine."""
    resolved_url = _resolve_database_url(database_url)
    if resolved_url not in _SESSION_FACTORY_CACHE:
        engine = get_engine(resolved_url)
        _SESSION_FACTORY_CACHE[resolved_url] = sessionmaker(
            bind=engine, autoflush=False, expire_on_commit=False
        )
    return _SESSION_FACTORY_CACHE[resolved_url]


def reset_engine_cache() -> None:
    """Dispose and clear cached engines and session factories (useful in tests)."""
    for engine in _ENGINE_CACHE.values():
        engine.dispose()
    _ENGINE_CACHE.clear()
    _SESSION_FACTORY_CACHE.clear()


def init_db(database_url: Optional[str] = None) -> Engine:
    """Initialize all database tables if they do not already exist."""
    engine = get_engine(database_url)
    Base.metadata.create_all(bind=engine)
    return engine


@contextmanager
def get_session(database_url: Optional[str] = None) -> Generator[Session, None, None]:
    """Provide a transactional SQLAlchemy session context manager."""
    factory = get_session_factory(database_url)
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Basic CRUD Helpers
# ---------------------------------------------------------------------------


def create_question(
    session: Session,
    question_text: str,
    *,
    question_type: Optional[str] = None,
    answer_key: Optional[str] = None,
    topic: Optional[str] = None,
    difficulty: Optional[str] = None,
    bloom_level: Optional[str] = None,
    cluster_id: Optional[int] = None,
    usage_count: int = 0,
    is_duplicate: bool = False,
    is_verified: bool = False,
) -> Question:
    """Insert a new question row with its computed SHA-256 text_hash."""
    question = Question(
        text_hash=compute_text_hash(question_text),
        question_text=question_text.strip(),
        question_type=question_type,
        answer_key=answer_key,
        topic=topic,
        difficulty=difficulty,
        bloom_level=bloom_level,
        cluster_id=cluster_id,
        usage_count=usage_count,
        is_duplicate=is_duplicate,
        is_verified=is_verified,
    )
    session.add(question)
    session.flush()
    return question


def get_question_by_id(session: Session, question_id: int) -> Optional[Question]:
    """Retrieve a single question by primary key."""
    return session.get(Question, question_id)


def get_question_by_hash(session: Session, text_hash: str) -> Optional[Question]:
    """Retrieve a single question by its normalized SHA-256 text hash."""
    stmt = select(Question).where(Question.text_hash == text_hash)
    return session.execute(stmt).scalar_one_or_none()


def get_all_questions(
    session: Session, *, include_duplicates: bool = True
) -> List[Question]:
    """Return all questions ordered by ID, optionally excluding flagged duplicates."""
    stmt = select(Question).order_by(Question.id)
    if not include_duplicates:
        stmt = stmt.where(Question.is_duplicate.is_(False))
    return list(session.execute(stmt).scalars().all())


def update_question(
    session: Session, question_id: int, **fields: Any
) -> Optional[Question]:
    """Update allowed fields on a question by ID."""
    question = session.get(Question, question_id)
    if question is None:
        return None
    for key, value in fields.items():
        if hasattr(question, key):
            setattr(question, key, value)
    if "question_text" in fields and fields["question_text"] is not None:
        question.text_hash = compute_text_hash(fields["question_text"])
    session.flush()
    return question


def delete_question(session: Session, question_id: int) -> bool:
    """Delete a question by ID. Returns True if a row was deleted."""
    question = session.get(Question, question_id)
    if question is None:
        return False
    session.delete(question)
    session.flush()
    return True


def create_similarity_pair(
    session: Session,
    question_a_id: int,
    question_b_id: int,
    similarity_score: float,
    status: str = "pending",
) -> SimilarityPair:
    """Create or update a canonicalized similarity pair (a_id < b_id)."""
    a_id, b_id = sorted((question_a_id, question_b_id))
    stmt = select(SimilarityPair).where(
        SimilarityPair.question_a_id == a_id,
        SimilarityPair.question_b_id == b_id,
    )
    existing = session.execute(stmt).scalar_one_or_none()
    if existing is not None:
        existing.similarity_score = similarity_score
        session.flush()
        return existing

    pair = SimilarityPair(
        question_a_id=a_id,
        question_b_id=b_id,
        similarity_score=similarity_score,
        status=status,
    )
    session.add(pair)
    session.flush()
    return pair


def get_similarity_pairs(
    session: Session,
    *,
    status: Optional[str] = None,
    min_score: Optional[float] = None,
) -> List[SimilarityPair]:
    """Return similarity pairs filtered by optional status and minimum score."""
    stmt = select(SimilarityPair).order_by(SimilarityPair.similarity_score.desc())
    if status is not None:
        stmt = stmt.where(SimilarityPair.status == status)
    if min_score is not None:
        stmt = stmt.where(SimilarityPair.similarity_score >= min_score)
    return list(session.execute(stmt).scalars().all())


def update_similarity_pair_status(
    session: Session, pair_id: int, status: str
) -> Optional[SimilarityPair]:
    """Update the review status ('pending', 'resolved', 'ignored') of a pair."""
    valid_statuses = {"pending", "resolved", "ignored"}
    if status not in valid_statuses:
        raise ValueError(f"Invalid status {status!r}; expected one of {valid_statuses}")
    pair = session.get(SimilarityPair, pair_id)
    if pair is None:
        return None
    pair.status = status
    session.flush()
    return pair


def create_exam(
    session: Session,
    title: str,
    question_ids: Sequence[int],
    config: Dict[str, Any] | str,
) -> Exam:
    """Persist an approved exam and its ordered exam_questions entries."""
    config_str = config if isinstance(config, str) else json.dumps(config)
    exam = Exam(
        title=title,
        total_questions=len(question_ids),
        config_json=config_str,
    )
    session.add(exam)
    session.flush()

    for idx, q_id in enumerate(question_ids):
        session.add(ExamQuestion(exam_id=exam.id, question_id=q_id, order_index=idx))
    session.flush()
    return exam


def get_all_exams(session: Session) -> List[Exam]:
    """Return all recorded exams ordered from newest to oldest."""
    stmt = select(Exam).order_by(Exam.created_at.desc(), Exam.id.desc())
    return list(session.execute(stmt).scalars().all())


def clear_database(database_url: Optional[str] = None) -> Dict[str, int]:
    """Delete all exams, similarity pairs, and questions cleanly for demo resets."""
    init_db(database_url)
    with get_session(database_url) as session:
        n_exam_q = int(
            session.execute(select(func.count()).select_from(ExamQuestion)).scalar_one()
        )
        n_exams = int(
            session.execute(select(func.count()).select_from(Exam)).scalar_one()
        )
        n_pairs = int(
            session.execute(
                select(func.count()).select_from(SimilarityPair)
            ).scalar_one()
        )
        n_questions = int(
            session.execute(select(func.count()).select_from(Question)).scalar_one()
        )
        session.execute(delete(ExamQuestion))
        session.execute(delete(Exam))
        session.execute(delete(SimilarityPair))
        session.execute(delete(Question))
        session.flush()

    return {
        "questions_deleted": n_questions,
        "similarity_pairs_deleted": n_pairs,
        "exams_deleted": n_exams,
        "exam_questions_deleted": n_exam_q,
    }
