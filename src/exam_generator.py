"""Constraint-based Smart Exam Generator powered by Integer Linear Programming (PuLP)."""

from __future__ import annotations

import json
import math
from collections import Counter
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Set, Tuple, Union

import pulp
from sqlalchemy import select
from sqlalchemy.orm import Session

from src.database import (
    Question,
    SimilarityPair,
    create_exam,
    get_all_questions,
    get_session,
    init_db,
)
from src.schemas import DifficultyLevel, ExamConstraints, QuestionType

DIFFICULTY_TIEBREAK_ORDER = [
    DifficultyLevel.EASY.value,
    DifficultyLevel.MEDIUM.value,
    DifficultyLevel.HARD.value,
]


def question_to_dict(question: Question) -> Dict[str, Any]:
    """Convert a Question ORM instance to a plain dict safe for Streamlit session_state."""
    return {
        "id": int(question.id),
        "question_text": question.question_text,
        "question_type": question.question_type or "",
        "answer_key": question.answer_key or "",
        "topic": question.topic or "Unclassified",
        "difficulty": question.difficulty or "Unclassified",
        "bloom_level": question.bloom_level or "",
        "usage_count": int(question.usage_count),
        "is_verified": bool(question.is_verified),
    }


@dataclass
class ExamGenerationResult:
    """Structured result returned by `SmartExamGenerator.generate_exam()`."""

    feasible: bool
    selected_questions: List[Question] = field(default_factory=list)
    selected_ids: List[int] = field(default_factory=list)
    total_usage_score: int = 0
    difficulty_targets: Dict[str, int] = field(default_factory=dict)
    balance_summary: Dict[str, Any] = field(default_factory=dict)
    diagnostics: Optional[Dict[str, Any]] = None
    warnings: List[str] = field(default_factory=list)


def compute_difficulty_targets(
    total_questions: int,
    difficulty_ratios: Mapping[Union[DifficultyLevel, str], float],
) -> Dict[str, int]:
    """Convert difficulty ratios to exact integer targets using the Largest Remainder Method.

    Guarantees `sum(targets.values()) == total_questions`.
    """
    if total_questions <= 0:
        raise ValueError("total_questions must be positive.")
    if not difficulty_ratios:
        raise ValueError("difficulty_ratios must not be empty.")

    normalized_ratios: Dict[str, float] = {}
    for key, value in difficulty_ratios.items():
        label = key.value if isinstance(key, DifficultyLevel) else str(key)
        val = float(value)
        if val < 0:
            raise ValueError(f"Difficulty ratio for {label!r} cannot be negative.")
        normalized_ratios[label] = val

    ratio_sum = sum(normalized_ratios.values())
    if ratio_sum <= 0:
        raise ValueError("Sum of difficulty_ratios must be greater than 0.")

    exact_counts: Dict[str, float] = {
        label: (val / ratio_sum) * total_questions
        for label, val in normalized_ratios.items()
    }
    floors: Dict[str, int] = {
        label: int(math.floor(val)) for label, val in exact_counts.items()
    }
    remainders: Dict[str, float] = {
        label: exact_counts[label] - floors[label] for label in exact_counts
    }

    leftover = total_questions - sum(floors.values())
    order_index = {lbl: idx for idx, lbl in enumerate(DIFFICULTY_TIEBREAK_ORDER)}
    ranked_labels = sorted(
        remainders.keys(),
        key=lambda lbl: (-remainders[lbl], order_index.get(lbl, 99), lbl),
    )

    targets = dict(floors)
    for idx in range(leftover):
        targets[ranked_labels[idx % len(ranked_labels)]] += 1

    return targets


class SmartExamGenerator:
    """ILP-based exam optimizer enforcing balance, mutual exclusion, and question freshness."""

    def __init__(self, database_url: Optional[str] = None) -> None:
        self.database_url = database_url

    def _session_scope(self, session: Optional[Session]):
        if session is not None:
            return nullcontext(session)
        init_db(self.database_url)
        return get_session(self.database_url)

    def _get_candidates(
        self, constraints: ExamConstraints, session: Session
    ) -> List[Question]:
        """Filter active, non-duplicate questions matching topic and max_usage_count filters."""
        active = get_all_questions(session, include_duplicates=False)

        allowed_topics_lower: Optional[Set[str]] = None
        if constraints.topics:
            allowed_topics_lower = {
                t.strip().lower() for t in constraints.topics if t and t.strip()
            }

        candidates: List[Question] = []
        for q in active:
            if allowed_topics_lower is not None:
                q_topic = q.topic.strip().lower() if q.topic else ""
                if q_topic not in allowed_topics_lower:
                    continue
            if (
                constraints.max_usage_count is not None
                and q.usage_count > constraints.max_usage_count
            ):
                continue
            candidates.append(q)
        return candidates

    def _get_exclusion_pairs(
        self,
        candidate_ids: Set[int],
        threshold: float,
        session: Session,
    ) -> List[Tuple[int, int]]:
        """Fetch active similarity pairs >= threshold whose both endpoints are in candidate_ids."""
        if len(candidate_ids) < 2:
            return []
        stmt = select(SimilarityPair).where(
            SimilarityPair.similarity_score >= float(threshold),
            SimilarityPair.status != "ignored",
        )
        rows = session.execute(stmt).scalars().all()
        return [
            (p.question_a_id, p.question_b_id)
            for p in rows
            if p.question_a_id in candidate_ids and p.question_b_id in candidate_ids
        ]

    @staticmethod
    def _create_variable(
        prob: pulp.LpProblem,
        name: str,
        *,
        low_bound: Optional[float] = None,
        up_bound: Optional[float] = None,
        cat: str = pulp.LpContinuous,
    ) -> pulp.LpVariable:
        """Create an LP variable cleanly across PuLP 2.x, 3.x, and 4.x."""
        if hasattr(prob, "add_variable"):
            return prob.add_variable(name, lowBound=low_bound, upBound=up_bound, cat=cat)
        return pulp.LpVariable(name, lowBound=low_bound, upBound=up_bound, cat=cat)

    @staticmethod
    def _solve_ilp(
        candidates: Sequence[Question],
        constraints: ExamConstraints,
        difficulty_targets: Dict[str, int],
        exclusion_pairs: Sequence[Tuple[int, int]],
        *,
        require_each_topic: bool = False,
    ) -> Tuple[str, List[Question]]:
        """Build and solve the PuLP binary integer linear program using CBC."""
        prob = pulp.LpProblem("SmartExamSelection", pulp.LpMinimize)
        x = {
            q.id: SmartExamGenerator._create_variable(
                prob, f"x_{q.id}", low_bound=0, up_bound=1, cat=pulp.LpBinary
            )
            for q in candidates
        }

        # Objective: minimize total usage_count to prefer fresh questions
        prob += (
            pulp.lpSum(int(q.usage_count) * x[q.id] for q in candidates),
            "MinimizeTotalUsage",
        )

        # 1. Exact total question count
        prob += (
            pulp.lpSum(x[q.id] for q in candidates) == constraints.total_questions,
            "TotalQuestions",
        )

        # 2. Exact difficulty counts (enforce every canonical DifficultyLevel)
        all_diff_levels = set(DIFFICULTY_TIEBREAK_ORDER) | set(difficulty_targets.keys())
        for diff_label in sorted(all_diff_levels):
            target = int(difficulty_targets.get(diff_label, 0))
            prob += (
                pulp.lpSum(
                    x[q.id] for q in candidates if (q.difficulty or "") == diff_label
                )
                == target,
                f"Difficulty_{diff_label}",
            )

        # 3. Exact question type counts (optional)
        if constraints.question_types:
            for q_type, req_count in constraints.question_types.items():
                type_label = (
                    q_type.value if isinstance(q_type, QuestionType) else str(q_type)
                )
                safe_name = type_label.replace("/", "_").replace(" ", "_")
                prob += (
                    pulp.lpSum(
                        x[q.id]
                        for q in candidates
                        if (q.question_type or "") == type_label
                    )
                    == int(req_count),
                    f"QuestionType_{safe_name}",
                )

        # 4. Topic coverage (minimum 1 per requested topic when feasible)
        if require_each_topic and constraints.topics:
            unique_topics = list(
                dict.fromkeys(t.strip() for t in constraints.topics if t and t.strip())
            )
            for idx, topic in enumerate(unique_topics):
                topic_lower = topic.lower()
                prob += (
                    pulp.lpSum(
                        x[q.id]
                        for q in candidates
                        if (q.topic or "").strip().lower() == topic_lower
                    )
                    >= 1,
                    f"TopicCoverage_{idx}",
                )

        # 5. Semantic mutual exclusion constraints: x_i + x_j <= 1
        for idx, (a_id, b_id) in enumerate(exclusion_pairs):
            prob += (x[a_id] + x[b_id] <= 1, f"MutualExclusion_{idx}_{a_id}_{b_id}")

        solver = pulp.PULP_CBC_CMD(msg=False)
        prob.solve(solver)
        status = pulp.LpStatus[prob.status]

        if status != "Optimal":
            return status, []

        selected = [
            q for q in candidates if (pulp.value(x[q.id]) or 0.0) >= 0.5
        ]
        # Deterministic ordering: topic -> difficulty order -> id
        diff_rank = {lbl: i for i, lbl in enumerate(DIFFICULTY_TIEBREAK_ORDER)}
        selected.sort(
            key=lambda q: (
                (q.topic or "").lower(),
                diff_rank.get(q.difficulty or "", 99),
                q.id,
            )
        )
        return status, selected

    @staticmethod
    def _build_balance_summary(selected: Sequence[Question]) -> Dict[str, Any]:
        return {
            "total": len(selected),
            "by_difficulty": dict(
                Counter(q.difficulty or "Unclassified" for q in selected)
            ),
            "by_topic": dict(Counter(q.topic or "Unclassified" for q in selected)),
            "by_question_type": dict(
                Counter(q.question_type or "Unclassified" for q in selected)
            ),
            "total_usage": sum(int(q.usage_count) for q in selected),
            "average_usage": round(
                sum(int(q.usage_count) for q in selected) / len(selected), 2
            )
            if selected
            else 0.0,
        }

    def generate_exam(
        self,
        constraints: ExamConstraints,
        session: Optional[Session] = None,
        *,
        enforce_topic_coverage: bool = True,
    ) -> ExamGenerationResult:
        """Solve for an optimal balanced exam, or return structured infeasibility diagnostics."""
        difficulty_targets = compute_difficulty_targets(
            constraints.total_questions, constraints.difficulty_ratios
        )

        with self._session_scope(session) as db:
            candidates = self._get_candidates(constraints, db)
            candidate_ids = {q.id for q in candidates}
            exclusion_pairs = self._get_exclusion_pairs(
                candidate_ids, constraints.similarity_exclusion_threshold, db
            )

        if not candidates:
            diagnostics = self.diagnose_infeasibility(
                constraints, candidates, exclusion_pairs=exclusion_pairs
            )
            return ExamGenerationResult(
                feasible=False,
                difficulty_targets=difficulty_targets,
                diagnostics=diagnostics,
            )

        warnings: List[str] = []
        should_try_topic_coverage = False
        if enforce_topic_coverage and constraints.topics:
            unique_topics = list(
                dict.fromkeys(t.strip() for t in constraints.topics if t and t.strip())
            )
            if len(unique_topics) >= 2 and constraints.total_questions >= len(
                unique_topics
            ):
                available_topics = {
                    (q.topic or "").strip().lower() for q in candidates
                }
                if all(t.lower() in available_topics for t in unique_topics):
                    should_try_topic_coverage = True

        status = "Not Solved"
        selected: List[Question] = []

        if should_try_topic_coverage:
            status, selected = self._solve_ilp(
                candidates,
                constraints,
                difficulty_targets,
                exclusion_pairs,
                require_each_topic=True,
            )
            if status != "Optimal":
                warnings.append(
                    "Could not guarantee >= 1 question per selected topic while satisfying "
                    "exact difficulty/type constraints; relaxed minimum topic representation."
                )

        if status != "Optimal":
            status, selected = self._solve_ilp(
                candidates,
                constraints,
                difficulty_targets,
                exclusion_pairs,
                require_each_topic=False,
            )

        if status == "Optimal":
            return ExamGenerationResult(
                feasible=True,
                selected_questions=selected,
                selected_ids=[q.id for q in selected],
                total_usage_score=sum(int(q.usage_count) for q in selected),
                difficulty_targets=difficulty_targets,
                balance_summary=self._build_balance_summary(selected),
                diagnostics=None,
                warnings=warnings,
            )

        diagnostics = self.diagnose_infeasibility(
            constraints, candidates, exclusion_pairs=exclusion_pairs
        )
        return ExamGenerationResult(
            feasible=False,
            difficulty_targets=difficulty_targets,
            diagnostics=diagnostics,
            warnings=warnings,
        )

    def _compute_closest_feasible_suggestion(
        self,
        constraints: ExamConstraints,
        candidates: Sequence[Question],
        difficulty_targets: Dict[str, int],
        exclusion_pairs: Sequence[Tuple[int, int]],
    ) -> Optional[Dict[str, Any]]:
        """Solve a relaxed ILP to find the closest provably feasible exam configuration."""
        if not candidates:
            return None

        prob = pulp.LpProblem("ClosestFeasibleExam", pulp.LpMaximize)
        x = {
            q.id: self._create_variable(
                prob, f"s_{q.id}", low_bound=0, up_bound=1, cat=pulp.LpBinary
            )
            for q in candidates
        }

        # Cap total selected at requested total_questions
        prob += (
            pulp.lpSum(x[q.id] for q in candidates) <= constraints.total_questions,
            "MaxTotal",
        )

        # Enforce mutual exclusion so the suggested config is truly feasible
        for idx, (a_id, b_id) in enumerate(exclusion_pairs):
            prob += (x[a_id] + x[b_id] <= 1, f"SuggestExclusion_{idx}")

        # Track shortfall from requested difficulty targets and type targets
        diff_shortfalls = {}
        for diff_label, target in difficulty_targets.items():
            shortfall = self._create_variable(prob, f"short_diff_{diff_label}", low_bound=0)
            overshoot = self._create_variable(prob, f"over_diff_{diff_label}", low_bound=0)
            selected_diff = pulp.lpSum(
                x[q.id] for q in candidates if (q.difficulty or "") == diff_label
            )
            prob += (
                selected_diff + shortfall - overshoot == target,
                f"SoftDiff_{diff_label}",
            )
            diff_shortfalls[diff_label] = (shortfall, overshoot)

        type_penalties = []
        if constraints.question_types:
            for q_type, req_count in constraints.question_types.items():
                type_label = (
                    q_type.value if isinstance(q_type, QuestionType) else str(q_type)
                )
                safe_name = type_label.replace("/", "_").replace(" ", "_")
                t_short = self._create_variable(prob, f"short_type_{safe_name}", low_bound=0)
                t_over = self._create_variable(prob, f"over_type_{safe_name}", low_bound=0)
                selected_type = pulp.lpSum(
                    x[q.id]
                    for q in candidates
                    if (q.question_type or "") == type_label
                )
                prob += (
                    selected_type + t_short - t_over == int(req_count),
                    f"SoftType_{safe_name}",
                )
                type_penalties.append(t_short + t_over)

        # Maximize total questions selected while staying as close as possible to target ratios
        total_selected = pulp.lpSum(x[q.id] for q in candidates)
        diff_dev = pulp.lpSum(s + o for s, o in diff_shortfalls.values())
        type_dev = pulp.lpSum(type_penalties) if type_penalties else 0
        prob += (
            100.0 * total_selected - 10.0 * diff_dev - 5.0 * type_dev,
            "MaximizeClosestFeasible",
        )

        prob.solve(pulp.PULP_CBC_CMD(msg=False))
        if pulp.LpStatus[prob.status] != "Optimal":
            return None

        picked = [q for q in candidates if (pulp.value(x[q.id]) or 0.0) >= 0.5]
        if not picked:
            return None

        suggested_total = len(picked)
        diff_counts = Counter(q.difficulty for q in picked if q.difficulty)
        # Ensure ratios only contain valid DifficultyLevel keys summing to 1.0
        suggested_diff_counts = {
            lvl: int(diff_counts.get(lvl, 0))
            for lvl in DIFFICULTY_TIEBREAK_ORDER
            if diff_counts.get(lvl, 0) > 0
        }
        if not suggested_diff_counts:
            return None

        # Recompute total based on valid difficulty-labeled items
        suggested_total = sum(suggested_diff_counts.values())
        suggested_ratios = {
            lvl: round(cnt / suggested_total, 4)
            for lvl, cnt in suggested_diff_counts.items()
        }

        suggested_types: Optional[Dict[str, int]] = None
        if constraints.question_types:
            picked_types = Counter(
                q.question_type
                for q in picked
                if q.difficulty in suggested_diff_counts and q.question_type
            )
            suggested_types = {
                t: int(c) for t, c in picked_types.items() if c > 0
            }

        return {
            "total_questions": suggested_total,
            "topics": list(constraints.topics) if constraints.topics else None,
            "difficulty_counts": suggested_diff_counts,
            "difficulty_ratios": suggested_ratios,
            "question_types": suggested_types,
            "similarity_exclusion_threshold": constraints.similarity_exclusion_threshold,
            "max_usage_count": constraints.max_usage_count,
        }

    def diagnose_infeasibility(
        self,
        constraints: ExamConstraints,
        candidates: Sequence[Question],
        *,
        exclusion_pairs: Optional[Sequence[Tuple[int, int]]] = None,
    ) -> Dict[str, Any]:
        """Return exact per-constraint deficit analysis and the closest feasible suggestion."""
        difficulty_targets = compute_difficulty_targets(
            constraints.total_questions, constraints.difficulty_ratios
        )
        pairs = list(exclusion_pairs or [])

        diff_avail = Counter(q.difficulty or "Unclassified" for q in candidates)
        type_avail = Counter(q.question_type or "Unclassified" for q in candidates)
        topic_avail = Counter(q.topic or "Unclassified" for q in candidates)

        deficits: List[Dict[str, Any]] = []
        messages: List[str] = []

        # 1. Total candidate count deficit
        if len(candidates) < constraints.total_questions:
            shortfall = constraints.total_questions - len(candidates)
            msg = (
                f"Requested {constraints.total_questions} total questions, "
                f"only {len(candidates)} eligible questions available."
            )
            deficits.append(
                {
                    "constraint": "total_questions",
                    "key": "total",
                    "requested": constraints.total_questions,
                    "available": len(candidates),
                    "deficit": shortfall,
                    "message": msg,
                }
            )
            messages.append(msg)

        # 2. Per-difficulty deficits
        for diff_label, target in difficulty_targets.items():
            avail = int(diff_avail.get(diff_label, 0))
            if avail < target:
                shortfall = target - avail
                msg = (
                    f"Requested {target} {diff_label} questions, "
                    f"only {avail} available."
                )
                deficits.append(
                    {
                        "constraint": "difficulty",
                        "key": diff_label,
                        "requested": target,
                        "available": avail,
                        "deficit": shortfall,
                        "message": msg,
                    }
                )
                messages.append(msg)

        # 3. Per-question-type deficits & sum mismatch
        if constraints.question_types:
            total_typed_req = sum(int(v) for v in constraints.question_types.values())
            if total_typed_req > constraints.total_questions:
                msg = (
                    f"Requested question types sum to {total_typed_req}, which exceeds "
                    f"total_questions ({constraints.total_questions})."
                )
                deficits.append(
                    {
                        "constraint": "question_types_sum",
                        "key": "sum",
                        "requested": total_typed_req,
                        "available": constraints.total_questions,
                        "deficit": total_typed_req - constraints.total_questions,
                        "message": msg,
                    }
                )
                messages.append(msg)

            for q_type, req_count in constraints.question_types.items():
                type_label = (
                    q_type.value if isinstance(q_type, QuestionType) else str(q_type)
                )
                avail = int(type_avail.get(type_label, 0))
                if avail < int(req_count):
                    shortfall = int(req_count) - avail
                    msg = (
                        f"Requested {int(req_count)} {type_label} questions, "
                        f"only {avail} available."
                    )
                    deficits.append(
                        {
                            "constraint": "question_type",
                            "key": type_label,
                            "requested": int(req_count),
                            "available": avail,
                            "deficit": shortfall,
                            "message": msg,
                        }
                    )
                    messages.append(msg)

        # 4. Requested topics with zero candidates
        if constraints.topics:
            avail_topics_lower = {t.lower(): c for t, c in topic_avail.items()}
            for req_topic in constraints.topics:
                if avail_topics_lower.get(req_topic.strip().lower(), 0) == 0:
                    msg = f"No eligible questions available for requested topic '{req_topic}'."
                    deficits.append(
                        {
                            "constraint": "topic",
                            "key": req_topic,
                            "requested": 1,
                            "available": 0,
                            "deficit": 1,
                            "message": msg,
                        }
                    )
                    messages.append(msg)

        # 5. Combined / similarity mutual exclusion conflict when marginal counts look ok
        if not deficits:
            msg = (
                "No simultaneous combination satisfies all difficulty, question type, and "
                f"similarity mutual-exclusion constraints ({len(pairs)} active exclusion pairs "
                f"at threshold {constraints.similarity_exclusion_threshold:.2f})."
            )
            deficits.append(
                {
                    "constraint": "combined_conflict",
                    "key": "mutual_exclusion_or_intersection",
                    "requested": constraints.total_questions,
                    "available": len(candidates),
                    "deficit": 0,
                    "message": msg,
                }
            )
            messages.append(msg)

        suggested = self._compute_closest_feasible_suggestion(
            constraints, candidates, difficulty_targets, pairs
        )

        return {
            "feasible": False,
            "deficits": deficits,
            "messages": messages,
            "available_pool": {
                "total_candidates": len(candidates),
                "by_difficulty": dict(diff_avail),
                "by_question_type": dict(type_avail),
                "by_topic": dict(topic_avail),
                "active_exclusion_pairs": len(pairs),
            },
            "suggested_constraints": suggested,
        }

    def swap_question(
        self,
        current_exam_ids: Sequence[int],
        question_id_to_replace: int,
        constraints: Optional[ExamConstraints] = None,
        session: Optional[Session] = None,
    ) -> Optional[Question]:
        """Find the best replacement matching difficulty (and topic when possible) with lowest usage."""
        current_set = {int(qid) for qid in current_exam_ids}
        remaining_set = current_set - {int(question_id_to_replace)}
        threshold = (
            constraints.similarity_exclusion_threshold
            if constraints is not None
            else 0.80
        )

        with self._session_scope(session) as db:
            target_q = db.get(Question, int(question_id_to_replace))
            if target_q is None:
                return None

            active = get_all_questions(db, include_duplicates=False)

            # Find all question IDs blocked by similarity with remaining exam questions
            stmt = select(SimilarityPair).where(
                SimilarityPair.similarity_score >= float(threshold),
                SimilarityPair.status != "ignored",
            )
            pairs = db.execute(stmt).scalars().all()
            blocked_ids: Set[int] = set()
            for pair in pairs:
                if pair.question_a_id in remaining_set:
                    blocked_ids.add(pair.question_b_id)
                if pair.question_b_id in remaining_set:
                    blocked_ids.add(pair.question_a_id)

            allowed_topics_lower: Optional[Set[str]] = None
            if constraints is not None and constraints.topics:
                allowed_topics_lower = {
                    t.strip().lower() for t in constraints.topics if t and t.strip()
                }
            strict_type_match = bool(
                constraints is not None and constraints.question_types
            )

            eligible: List[Question] = []
            for q in active:
                if q.id in current_set or q.id in blocked_ids:
                    continue
                if q.difficulty != target_q.difficulty:
                    continue
                if strict_type_match and q.question_type != target_q.question_type:
                    continue
                if allowed_topics_lower is not None:
                    q_topic = (q.topic or "").strip().lower()
                    if q_topic not in allowed_topics_lower:
                        continue
                if (
                    constraints is not None
                    and constraints.max_usage_count is not None
                    and q.usage_count > constraints.max_usage_count
                ):
                    continue
                eligible.append(q)

            if not eligible:
                return None

            eligible.sort(
                key=lambda q: (
                    0 if (q.topic or "") == (target_q.topic or "") else 1,
                    0
                    if (q.question_type or "") == (target_q.question_type or "")
                    else 1,
                    int(q.usage_count),
                    q.id,
                )
            )
            return eligible[0]

    def approve_exam(
        self,
        title: str,
        question_ids: Sequence[int],
        constraints: Union[ExamConstraints, Dict[str, Any], str],
        session: Optional[Session] = None,
    ) -> int:
        """Atomically persist an approved Exam, link ExamQuestions, and increment usage_count += 1."""
        if not question_ids:
            raise ValueError("Cannot approve an exam with no questions.")

        if isinstance(constraints, ExamConstraints):
            config_payload: Union[Dict[str, Any], str] = constraints.model_dump(
                mode="json"
            )
        elif isinstance(constraints, dict):
            config_payload = json.dumps(constraints, default=str)
        else:
            config_payload = str(constraints)

        with self._session_scope(session) as db:
            exam = create_exam(
                db,
                title=title.strip() or "Untitled Exam",
                question_ids=[int(qid) for qid in question_ids],
                config=config_payload,
            )
            for q_id in question_ids:
                question = db.get(Question, int(q_id))
                if question is not None:
                    question.usage_count = int(question.usage_count) + 1
            db.flush()
            return int(exam.id)
