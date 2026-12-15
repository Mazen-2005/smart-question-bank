"""Gemini Flash batched structured classification, bank insights, and gap question generation."""

from __future__ import annotations

import json
import logging
import time
from enum import Enum
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Type, Union

from pydantic import BaseModel, Field, create_model

from config.settings import BATCH_SIZE, GEMINI_MODEL, get_gemini_api_key
from src.schemas import (
    BatchAnalysisResponse,
    BloomLevel,
    DifficultyLevel,
    QuestionAnalysisItem,
    QuestionType,
)

logger = logging.getLogger(__name__)


class GeneratedQuestionItem(BaseModel):
    """Structured schema for AI-drafted questions targeting weak syllabus topics."""

    question_text: str = Field(description="Clear, well-formed academic question")
    question_type: QuestionType
    difficulty: DifficultyLevel
    bloom_level: BloomLevel
    topic: str = Field(description="Target syllabus topic")
    answer_key: str = Field(description="Concise and accurate model answer")


class GeneratedQuestionsResponse(BaseModel):
    """Batch container for generated gap-filling questions."""

    questions: List[GeneratedQuestionItem]


def _is_valid_api_key(api_key: Optional[str]) -> bool:
    """Return True if an API key appears configured (non-empty and non-placeholder)."""
    if not api_key:
        return False
    cleaned = api_key.strip()
    return bool(cleaned) and cleaned.lower() != "your_gemini_api_key_here"


def is_gemini_configured(api_key: Optional[str] = None) -> bool:
    """Return True if a usable GEMINI_API_KEY is configured."""
    key = api_key if api_key is not None else get_gemini_api_key()
    return _is_valid_api_key(key)


def get_genai_client(api_key: Optional[str] = None) -> Any:
    """Instantiate the official `google-genai` client using the configured API key."""
    key = api_key if api_key is not None else get_gemini_api_key()
    if not _is_valid_api_key(key):
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Set a valid Google AI Studio key in your .env file."
        )
    from google import genai

    return genai.Client(api_key=key)


def _normalize_question_inputs(
    questions: Sequence[Any],
) -> List[Tuple[int, str, Optional[str]]]:
    """Normalize tuples, dicts, or ORM Question objects into (id, text, question_type)."""
    normalized: List[Tuple[int, str, Optional[str]]] = []
    for item in questions:
        if isinstance(item, tuple):
            if len(item) == 2:
                normalized.append((int(item[0]), str(item[1]), None))
            elif len(item) >= 3:
                normalized.append(
                    (int(item[0]), str(item[1]), str(item[2]) if item[2] else None)
                )
            else:
                raise ValueError(f"Unsupported tuple shape for question input: {item!r}")
        elif isinstance(item, dict):
            normalized.append(
                (
                    int(item["id"]),
                    str(item["question_text"]),
                    item.get("question_type"),
                )
            )
        else:
            normalized.append(
                (
                    int(getattr(item, "id")),
                    str(getattr(item, "question_text")),
                    getattr(item, "question_type", None),
                )
            )
    return normalized


def _build_constrained_schema(
    allowed_topics: Sequence[str],
) -> Tuple[Type[BaseModel], List[str]]:
    """Dynamically construct a Pydantic response schema restricting `topic` to an Enum."""
    clean_topics: List[str] = []
    seen_lower: set[str] = set()
    for raw in allowed_topics:
        topic = " ".join(str(raw).strip().split())
        if topic and topic.lower() not in seen_lower:
            clean_topics.append(topic)
            seen_lower.add(topic.lower())

    if not clean_topics:
        return BatchAnalysisResponse, []

    topic_enum = Enum(
        "AllowedSyllabusTopic",
        {f"TOPIC_{idx}": topic for idx, topic in enumerate(clean_topics)},
        type=str,
    )
    constrained_item = create_model(
        "ConstrainedQuestionAnalysisItem",
        question_id=(int, ...),
        topic=(topic_enum, Field(description="Must be one of the allowed syllabus topics")),
        bloom_level=(BloomLevel, ...),
        difficulty=(DifficultyLevel, ...),
        question_type=(QuestionType, ...),
        reasoning=(str, Field(description="Brief 1-sentence justification for difficulty")),
    )
    constrained_batch = create_model(
        "ConstrainedBatchAnalysisResponse",
        results=(List[constrained_item], ...),
    )
    return constrained_batch, clean_topics


def _build_classification_prompt(
    batch: Sequence[Tuple[int, str, Optional[str]]],
    allowed_topics: Sequence[str],
) -> str:
    """Build a concise, deterministic classification prompt for a batch of questions."""
    lines = [
        "You are an expert academic assessment specialist.",
        "Analyze each question below and return a structured JSON object matching the schema.",
        "Rules:",
        "- Keep `question_id` identical to the input ID.",
        "- Assign a concise academic `topic` name.",
        "- Assign `bloom_level` from Bloom's Taxonomy: Remember, Understand, Apply, Analyze, Evaluate, Create.",
        "- Assign `difficulty` as Easy, Medium, or Hard based on cognitive demand and depth.",
        "- Assign `question_type` as MCQ, True/False, Essay, or Short Answer (respect any provided hint if accurate).",
        "- Provide a brief 1-sentence `reasoning` justifying the difficulty rating.",
    ]
    if allowed_topics:
        topics_list = ", ".join(f'"{t}"' for t in allowed_topics)
        lines.append(
            f"- STRICT SYLLABUS CONSTRAINT: `topic` MUST be selected exclusively from: [{topics_list}]."
        )

    lines.append("\nQuestions to classify:")
    payload = [
        {
            "question_id": q_id,
            "question_text": text,
            **({"existing_question_type": q_type} if q_type else {}),
        }
        for q_id, text, q_type in batch
    ]
    lines.append(json.dumps(payload, ensure_ascii=False, indent=2))
    return "\n".join(lines)


_NON_RETRYABLE_ERROR_MARKERS = (
    "401",
    "403",
    "PERMISSION_DENIED",
    "UNAUTHENTICATED",
    "API_KEY_INVALID",
    "CONSUMER_SUSPENDED",
    "SERVICE_DISABLED",
)


def _is_non_retryable_error(exc: Exception) -> bool:
    """Return True for permanent auth/permission/project-suspension errors."""
    msg = str(exc).upper()
    return any(marker in msg for marker in _NON_RETRYABLE_ERROR_MARKERS)


def _format_api_error(exc: Exception) -> str:
    """Produce a concise, actionable error message for UI surfacing."""
    raw = str(exc)
    upper = raw.upper()
    if "CONSUMER_SUSPENDED" in upper:
        return (
            "Gemini API rejected the key (403 CONSUMER_SUSPENDED): the associated Google Cloud "
            "project is suspended. Generate a new Google AI Studio key (AIza...) at "
            "https://aistudio.google.com/apikey and update GEMINI_API_KEY in .env."
        )
    if "API_KEY_INVALID" in upper or "UNAUTHENTICATED" in upper or "401" in upper:
        return (
            "Gemini API authentication failed (invalid API key). Verify GEMINI_API_KEY in .env."
        )
    if "PERMISSION_DENIED" in upper or "403" in upper:
        return f"Gemini API permission denied (403): {raw[:240]}"
    if "429" in upper or "RESOURCE_EXHAUSTED" in upper:
        return f"Gemini API rate limit / quota exceeded (429): {raw[:240]}"
    return f"{type(exc).__name__}: {raw[:300]}"


def _call_with_retry(
    fn: Callable[[], Any],
    *,
    max_retries: int = 3,
    base_delay: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> Any:
    """Execute an API callable with exponential backoff on transient failures."""
    last_exc: Optional[Exception] = None
    attempts = max(1, int(max_retries))
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if _is_non_retryable_error(exc):
                logger.error("Non-retryable Gemini API error: %s", exc)
                raise
            if attempt < attempts - 1:
                delay = base_delay * (2**attempt)
                logger.warning(
                    "Gemini API call failed (attempt %d/%d): %s. Retrying in %.2fs...",
                    attempt + 1,
                    attempts,
                    exc,
                    delay,
                )
                sleep_fn(delay)
    assert last_exc is not None
    raise last_exc


def _parse_batch_response(
    response: Any,
    schema_cls: Type[BaseModel],
    allowed_topics: Sequence[str],
) -> List[QuestionAnalysisItem]:
    """Parse and validate a Gemini structured JSON response into QuestionAnalysisItem list."""
    parsed_obj = getattr(response, "parsed", None)
    if parsed_obj is not None:
        if isinstance(parsed_obj, BaseModel):
            raw_dict = parsed_obj.model_dump(mode="json")
        elif isinstance(parsed_obj, dict):
            raw_dict = parsed_obj
        else:
            raw_dict = json.loads(str(parsed_obj))
        validated = schema_cls.model_validate(raw_dict)
    else:
        raw_text = getattr(response, "text", None)
        if not raw_text:
            raise ValueError("Empty response received from Gemini API.")
        validated = schema_cls.model_validate_json(raw_text)

    normalized_batch = BatchAnalysisResponse.model_validate(
        validated.model_dump(mode="json")
    )

    if allowed_topics:
        canonical_map = {t.lower(): t for t in allowed_topics}
        for item in normalized_batch.results:
            key = item.topic.strip().lower()
            if key not in canonical_map:
                raise ValueError(
                    f"Returned topic {item.topic!r} is not in allowed_topics: {list(allowed_topics)}"
                )
            item.topic = canonical_map[key]

    return list(normalized_batch.results)


def classify_batch(
    questions: Sequence[Any],
    allowed_topics: Optional[Sequence[str]] = None,
    *,
    batch_size: Optional[int] = None,
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    client: Optional[Any] = None,
    max_retries: int = 3,
    base_delay: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    raise_on_error: bool = False,
    errors: Optional[List[str]] = None,
) -> List[QuestionAnalysisItem]:
    """Classify questions in batches via Gemini Flash Structured JSON Output.

    Args:
        questions: Sequence of `(question_id, question_text)`, dicts, or ORM `Question`s.
        allowed_topics: Optional syllabus topic list constraining predicted `topic` values.
        batch_size: Override for `config.settings.BATCH_SIZE` (default 30).
        model_name: Override for `config.settings.GEMINI_MODEL`.
        api_key: Optional API key override (defaults to `GEMINI_API_KEY` from `.env`).
        client: Optional pre-initialized `google.genai.Client` (useful for mocking in tests).
        max_retries: Maximum retry attempts per batch on transient errors.
        base_delay: Initial backoff delay in seconds (doubles on each retry).
        sleep_fn: Injectable sleep function for offline unit testing.
        raise_on_error: If False (default), logs errors and returns partial results gracefully.
        errors: Optional list populated with human-readable error strings if any batch fails.

    Returns:
        List of validated `QuestionAnalysisItem` objects.
    """
    normalized = _normalize_question_inputs(questions)
    if not normalized:
        return []

    effective_batch_size = max(1, int(batch_size or BATCH_SIZE))
    effective_model = model_name or GEMINI_MODEL

    try:
        genai_client = client if client is not None else get_genai_client(api_key=api_key)
    except Exception as exc:  # noqa: BLE001
        msg = _format_api_error(exc)
        logger.warning("Gemini client unavailable: %s", msg)
        if errors is not None:
            errors.append(msg)
        if raise_on_error:
            raise
        return []

    from google.genai import types

    schema_cls, clean_topics = _build_constrained_schema(allowed_topics or [])
    all_results: List[QuestionAnalysisItem] = []

    for start in range(0, len(normalized), effective_batch_size):
        chunk = normalized[start : start + effective_batch_size]
        prompt = _build_classification_prompt(chunk, clean_topics)
        config = types.GenerateContentConfig(
            response_mime_type="application/json",
            response_schema=schema_cls,
            temperature=0.1,
        )

        def _invoke() -> List[QuestionAnalysisItem]:
            response = genai_client.models.generate_content(
                model=effective_model,
                contents=prompt,
                config=config,
            )
            return _parse_batch_response(response, schema_cls, clean_topics)

        try:
            chunk_results = _call_with_retry(
                _invoke,
                max_retries=max_retries,
                base_delay=base_delay,
                sleep_fn=sleep_fn,
            )
            all_results.extend(chunk_results)
        except Exception as exc:  # noqa: BLE001
            msg = _format_api_error(exc)
            logger.error(
                "Failed to classify batch [%d:%d]: %s",
                start,
                start + len(chunk),
                msg,
            )
            if errors is not None:
                errors.append(f"Batch [{start + 1}-{start + len(chunk)}]: {msg}")
            if raise_on_error:
                raise
            # Abort remaining batches immediately on auth/permission failures
            if _is_non_retryable_error(exc):
                break

    return all_results


def _build_offline_insights_fallback(
    analytics_summary: Dict[str, Any],
    weak_topics: Sequence[Dict[str, Any]],
) -> str:
    """Generate a deterministic local executive summary when Gemini API is unavailable."""
    total = analytics_summary.get("total_questions", 0)
    topics = analytics_summary.get("total_topics", 0)
    duplicates = analytics_summary.get("potential_duplicates", 0)
    avg_usage = analytics_summary.get("average_usage", 0.0)

    lines = [
        "### Question Bank Executive Summary (Offline Fallback)",
        f"- **Bank Size:** {total} questions across {topics} topics (average usage: {avg_usage:.2f}).",
        f"- **Duplicate Hygiene:** {duplicates} potential duplicate pairs currently flagged.",
    ]
    if weak_topics:
        weak_names = ", ".join(
            f"{w['topic']} ({w['count']} Qs, {w['share']*100:.1f}%)" for w in weak_topics
        )
        lines.append(f"- **Underrepresented Topics:** {weak_names}.")
        lines.append(
            "- **Recommendation:** Prioritize authoring new questions for the weakly covered topics above and review pending duplicate pairs."
        )
    else:
        lines.append("- **Coverage Balance:** No severely underrepresented topics detected.")
    return "\n".join(lines)


def generate_bank_insights(
    analytics_summary: Dict[str, Any],
    weak_topics: Sequence[Dict[str, Any]],
    *,
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    client: Optional[Any] = None,
    max_retries: int = 3,
    base_delay: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
) -> str:
    """Generate an executive summary and recommendations via Gemini Flash (FR-09)."""
    effective_model = model_name or GEMINI_MODEL

    try:
        genai_client = client if client is not None else get_genai_client(api_key=api_key)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Using offline insights fallback: %s", exc)
        return _build_offline_insights_fallback(analytics_summary, weak_topics)

    prompt = (
        "You are an academic curriculum advisor reviewing a university question bank.\n"
        "Write a concise, actionable executive summary in Markdown (3-5 bullet points) "
        "highlighting strengths, imbalances (difficulty, topic coverage, reuse), and "
        "concrete next steps for the instructor.\n\n"
        f"Analytics Summary:\n{json.dumps(analytics_summary, indent=2, default=str)}\n\n"
        f"Weakly Covered Topics:\n{json.dumps(list(weak_topics), indent=2, default=str)}"
    )

    try:
        response = _call_with_retry(
            lambda: genai_client.models.generate_content(
                model=effective_model,
                contents=prompt,
            ),
            max_retries=max_retries,
            base_delay=base_delay,
            sleep_fn=sleep_fn,
        )
        text = getattr(response, "text", None)
        if text and text.strip():
            return text.strip()
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to generate AI insights via Gemini: %s", exc)

    return _build_offline_insights_fallback(analytics_summary, weak_topics)


def _build_offline_gap_questions_fallback(
    topic: str,
    count: int,
    difficulty: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Draft Bloom-stratified candidate questions offline when Gemini API is unavailable."""
    clean_topic = topic.strip() or "Core Curriculum Topic"
    templates = [
        {
            "question_text": (
                f"Define the core principles of {clean_topic} and state one primary "
                f"assumption or prerequisite required for applying it."
            ),
            "question_type": QuestionType.SHORT_ANSWER.value,
            "difficulty": difficulty or DifficultyLevel.EASY.value,
            "bloom_level": BloomLevel.REMEMBER.value,
            "topic": clean_topic,
            "answer_key": (
                f"Identifies the foundational definition of {clean_topic}, its key terminology, "
                f"and one required operating assumption."
            ),
        },
        {
            "question_text": (
                f"Compare two standard approaches within {clean_topic}, highlighting "
                f"their computational complexity and practical trade-offs."
            ),
            "question_type": QuestionType.SHORT_ANSWER.value,
            "difficulty": difficulty or DifficultyLevel.MEDIUM.value,
            "bloom_level": BloomLevel.UNDERSTAND.value,
            "topic": clean_topic,
            "answer_key": (
                f"Contrasts two established methods in {clean_topic} across accuracy, "
                f"scalability, and resource trade-offs."
            ),
        },
        {
            "question_text": (
                f"Design an end-to-end production workflow incorporating {clean_topic}, "
                f"and evaluate how to diagnose and mitigate its main failure modes."
            ),
            "question_type": QuestionType.ESSAY.value,
            "difficulty": difficulty or DifficultyLevel.HARD.value,
            "bloom_level": BloomLevel.CREATE.value,
            "topic": clean_topic,
            "answer_key": (
                f"Presents a modular architecture applying {clean_topic}, specifies validation "
                f"metrics, and details concrete safeguards against edge-case failures."
            ),
        },
        {
            "question_text": (
                f"Analyze a scenario where a standard {clean_topic} implementation underperforms "
                f"on real-world data, and identify two diagnostic checks to isolate the root cause."
            ),
            "question_type": QuestionType.SHORT_ANSWER.value,
            "difficulty": difficulty or DifficultyLevel.MEDIUM.value,
            "bloom_level": BloomLevel.ANALYZE.value,
            "topic": clean_topic,
            "answer_key": (
                f"Pinpoints data/distribution mismatch or hyperparameter misconfiguration in "
                f"{clean_topic} and proposes two targeted diagnostic checks."
            ),
        },
        {
            "question_text": (
                f"Evaluate the suitability of {clean_topic} under strict latency and memory "
                f"constraints, and justify when a simpler baseline is preferable."
            ),
            "question_type": QuestionType.ESSAY.value,
            "difficulty": difficulty or DifficultyLevel.HARD.value,
            "bloom_level": BloomLevel.EVALUATE.value,
            "topic": clean_topic,
            "answer_key": (
                f"Weighs predictive/analytical gains of {clean_topic} against latency, memory, "
                f"and maintainability costs, defining clear decision criteria."
            ),
        },
    ]
    return templates[: max(1, min(len(templates), int(count)))]


def generate_gap_questions(
    topic: str,
    count: int = 3,
    *,
    difficulty: Optional[str] = None,
    existing_examples: Optional[Sequence[str]] = None,
    model_name: Optional[str] = None,
    api_key: Optional[str] = None,
    client: Optional[Any] = None,
    max_retries: int = 3,
    base_delay: float = 1.0,
    sleep_fn: Callable[[float], None] = time.sleep,
    allow_offline_fallback: bool = True,
) -> List[Dict[str, Any]]:
    """Draft new candidate questions targeting a weakly covered topic (FR-09)."""
    num_questions = max(1, min(10, int(count)))
    effective_model = model_name or GEMINI_MODEL

    try:
        genai_client = client if client is not None else get_genai_client(api_key=api_key)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Using offline gap-question fallback: %s", exc)
        return (
            _build_offline_gap_questions_fallback(topic, num_questions, difficulty)
            if allow_offline_fallback
            else []
        )

    from google.genai import types

    prompt_parts = [
        f"Draft {num_questions} distinct, high-quality academic exam questions for the topic: '{topic}'.",
        "Include a mix of question types (MCQ, True/False, Short Answer, Essay) and accurate answer keys.",
    ]
    if difficulty:
        prompt_parts.append(f"Target difficulty level: {difficulty}.")
    if existing_examples:
        prompt_parts.append(
            "Avoid duplicating these existing questions:\n"
            + "\n".join(f"- {ex}" for ex in existing_examples[:10])
        )

    prompt = "\n".join(prompt_parts)
    config = types.GenerateContentConfig(
        response_mime_type="application/json",
        response_schema=GeneratedQuestionsResponse,
        temperature=0.4,
    )

    def _invoke() -> List[Dict[str, Any]]:
        response = genai_client.models.generate_content(
            model=effective_model,
            contents=prompt,
            config=config,
        )
        parsed = getattr(response, "parsed", None)
        if parsed is not None:
            raw_dict = (
                parsed.model_dump(mode="json")
                if isinstance(parsed, BaseModel)
                else parsed
            )
            validated = GeneratedQuestionsResponse.model_validate(raw_dict)
        else:
            raw_text = getattr(response, "text", None)
            if not raw_text:
                raise ValueError("Empty response received from Gemini API.")
            validated = GeneratedQuestionsResponse.model_validate_json(raw_text)
        return [item.model_dump(mode="json") for item in validated.questions]

    try:
        return _call_with_retry(
            _invoke,
            max_retries=max_retries,
            base_delay=base_delay,
            sleep_fn=sleep_fn,
        )
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to generate gap questions for topic %r: %s", topic, exc)
        return (
            _build_offline_gap_questions_fallback(topic, num_questions, difficulty)
            if allow_offline_fallback
            else []
        )
