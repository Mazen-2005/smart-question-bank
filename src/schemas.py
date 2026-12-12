"""Pydantic v2 data contracts for LLM structured outputs and exam constraints."""

from enum import Enum
from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class DifficultyLevel(str, Enum):
    EASY = "Easy"
    MEDIUM = "Medium"
    HARD = "Hard"


class BloomLevel(str, Enum):
    REMEMBER = "Remember"
    UNDERSTAND = "Understand"
    APPLY = "Apply"
    ANALYZE = "Analyze"
    EVALUATE = "Evaluate"
    CREATE = "Create"


class QuestionType(str, Enum):
    MCQ = "MCQ"
    TRUE_FALSE = "True/False"
    ESSAY = "Essay"
    SHORT_ANSWER = "Short Answer"


class QuestionAnalysisItem(BaseModel):
    question_id: int
    topic: str = Field(description="Concise syllabus topic name")
    bloom_level: BloomLevel
    difficulty: DifficultyLevel
    question_type: QuestionType
    reasoning: str = Field(description="Brief 1-sentence justification for difficulty")


class BatchAnalysisResponse(BaseModel):
    results: List[QuestionAnalysisItem]


class ExamConstraints(BaseModel):
    total_questions: int = Field(gt=0)
    topics: Optional[List[str]] = None
    difficulty_ratios: Dict[DifficultyLevel, float]  # e.g., {"Easy": 0.3, "Medium": 0.5, "Hard": 0.2}
    question_types: Optional[Dict[QuestionType, int]] = None
    similarity_exclusion_threshold: float = 0.80
    max_usage_count: Optional[int] = None
