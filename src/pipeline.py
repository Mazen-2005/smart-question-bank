"""Main 5-stage analysis pipeline orchestrating ingestion, embeddings, similarity, classification, and clustering."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Callable, Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from config.settings import SIMILARITY_THRESHOLD
from src.clustering import detect_weakly_covered_topics, run_topic_clustering
from src.data_processing import IngestionSummary, ingest_dataframe, ingest_file
from src.database import (
    Question,
    compute_text_hash,
    create_question,
    get_all_questions,
    get_question_by_hash,
    get_session,
    get_similarity_pairs,
    init_db,
)
from src.difficulty_classifier import (
    LocalDifficultyClassifier,
    OfflineFallbackClassifier,
)
from src.embeddings import EmbeddingManager
from src.llm_classifier import classify_batch
from src.similarity import detect_and_store_duplicates

logger = logging.getLogger(__name__)

ProgressCallback = Callable[[str, float], None]


@dataclass
class PipelineResult:
    """Structured summary of an end-to-end Stages 1-5 pipeline execution."""

    ingestion: IngestionSummary = field(default_factory=IngestionSummary)
    total_active_questions: int = 0
    similarity_pairs_flagged: int = 0
    classified_locally: int = 0
    classified_via_llm: int = 0
    classified_via_fallback: int = 0
    propagated_to_similar: int = 0
    topics_discovered: int = 0
    clustering: Dict[str, Any] = field(default_factory=dict)
    weak_topics: List[Dict[str, Any]] = field(default_factory=list)
    llm_errors: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ingestion": self.ingestion.to_dict(),
            "total_active_questions": self.total_active_questions,
            "similarity_pairs_flagged": self.similarity_pairs_flagged,
            "classified_locally": self.classified_locally,
            "classified_via_llm": self.classified_via_llm,
            "classified_via_fallback": self.classified_via_fallback,
            "propagated_to_similar": self.propagated_to_similar,
            "topics_discovered": self.topics_discovered,
            "clustering": {
                "optimal_k": self.clustering.get("optimal_k", 0),
                "silhouette_score": self.clustering.get("silhouette_score"),
                "cluster_sizes": self.clustering.get("cluster_sizes", {}),
            },
            "weak_topics": list(self.weak_topics),
            "llm_errors": list(self.llm_errors),
        }


class QuestionBankPipeline:
    """Orchestrates Stages 1-5 of the Smart Question Bank Analysis pipeline."""

    def __init__(
        self,
        *,
        database_url: Optional[str] = None,
        cache_path: Optional[Union[str, Path]] = None,
        classifier_model_path: Optional[Union[str, Path]] = None,
        similarity_threshold: Optional[float] = None,
        embedding_manager: Optional[EmbeddingManager] = None,
        difficulty_classifier: Optional[LocalDifficultyClassifier] = None,
        gemini_client: Optional[Any] = None,
    ) -> None:
        self.database_url = database_url
        self.similarity_threshold = (
            SIMILARITY_THRESHOLD
            if similarity_threshold is None
            else float(similarity_threshold)
        )
        self.embedding_manager = embedding_manager or EmbeddingManager(
            cache_path=cache_path
        )
        self.difficulty_classifier = difficulty_classifier or LocalDifficultyClassifier(
            model_path=classifier_model_path
        )
        self.offline_fallback = OfflineFallbackClassifier()
        self.gemini_client = gemini_client

    @staticmethod
    def _notify(
        callback: Optional[ProgressCallback], step_name: str, progress: float
    ) -> None:
        if callback is not None:
            callback(step_name, max(0.0, min(1.0, float(progress))))

    def run(
        self,
        file_source: Union[str, Path, BinaryIO, Any],
        *,
        filename: Optional[str] = None,
        allowed_topics: Optional[Sequence[str]] = None,
        use_llm: bool = True,
        enable_offline_fallback: bool = True,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> PipelineResult:
        """Execute Stages 1-5 starting from an uploaded CSV/Excel file or DataFrame."""
        import pandas as pd

        init_db(self.database_url)
        self._notify(progress_callback, "Stage 1: Ingesting & hashing questions", 0.05)

        if isinstance(file_source, pd.DataFrame):
            ingestion_summary = ingest_dataframe(
                file_source, database_url=self.database_url
            )
        else:
            ingestion_summary = ingest_file(
                file_source, database_url=self.database_url, filename=filename
            )

        self._notify(progress_callback, "Stage 1 complete", 0.20)
        return self._run_post_ingestion_stages(
            ingestion_summary=ingestion_summary,
            allowed_topics=allowed_topics,
            use_llm=use_llm,
            enable_offline_fallback=enable_offline_fallback,
            progress_callback=progress_callback,
        )

    def run_on_existing(
        self,
        *,
        allowed_topics: Optional[Sequence[str]] = None,
        use_llm: bool = True,
        enable_offline_fallback: bool = True,
        progress_callback: Optional[ProgressCallback] = None,
    ) -> PipelineResult:
        """Execute Stages 2-5 on questions already persisted in the database."""
        init_db(self.database_url)
        return self._run_post_ingestion_stages(
            ingestion_summary=IngestionSummary(),
            allowed_topics=allowed_topics,
            use_llm=use_llm,
            enable_offline_fallback=enable_offline_fallback,
            progress_callback=progress_callback,
        )

    def _run_post_ingestion_stages(
        self,
        *,
        ingestion_summary: IngestionSummary,
        allowed_topics: Optional[Sequence[str]],
        use_llm: bool,
        enable_offline_fallback: bool = True,
        progress_callback: Optional[ProgressCallback],
    ) -> PipelineResult:
        result = PipelineResult(ingestion=ingestion_summary)

        # Fetch all active (non-duplicate) questions
        with get_session(self.database_url) as session:
            active_questions = get_all_questions(session, include_duplicates=False)

        result.total_active_questions = len(active_questions)
        if not active_questions:
            self._notify(progress_callback, "No active questions to process", 1.0)
            return result

        # ------------------------------------------------------------------
        # Stage 2: Semantic Embeddings
        # ------------------------------------------------------------------
        self._notify(progress_callback, "Stage 2: Computing semantic embeddings", 0.30)
        q_items = [(q.id, q.question_text) for q in active_questions]
        ids, embeddings = self.embedding_manager.get_or_compute_embeddings(q_items)
        emb_by_id: Dict[int, np.ndarray] = {
            int(q_id): embeddings[idx] for idx, q_id in enumerate(ids.tolist())
        }
        self._notify(progress_callback, "Stage 2 complete", 0.45)

        # ------------------------------------------------------------------
        # Stage 3: Similarity Detection & Deduplication
        # ------------------------------------------------------------------
        self._notify(
            progress_callback, "Stage 3: Detecting semantic duplicates", 0.50
        )
        flagged_pairs = detect_and_store_duplicates(
            ids,
            embeddings,
            threshold=self.similarity_threshold,
            database_url=self.database_url,
        )
        result.similarity_pairs_flagged = len(flagged_pairs)

        # Map pending secondary duplicates (b_id -> canonical a_id) to skip redundant LLM calls
        with get_session(self.database_url) as session:
            pending_pairs = get_similarity_pairs(session, status="pending")

        secondary_to_primary: Dict[int, int] = {}
        for pair in pending_pairs:
            # Canonical ordering guarantees question_a_id < question_b_id
            if pair.question_b_id not in secondary_to_primary:
                secondary_to_primary[pair.question_b_id] = pair.question_a_id

        self._notify(progress_callback, "Stage 3 complete", 0.60)

        # ------------------------------------------------------------------
        # Stage 4: Hybrid Classification (Local ML -> Gemini Flash Batched)
        # ------------------------------------------------------------------
        self._notify(
            progress_callback, "Stage 4: Running hybrid classification", 0.65
        )
        locally_classified_ids: set[int] = set()

        def _is_blank(val: Optional[str]) -> bool:
            return val is None or str(val).strip() == ""

        # 4a. Attempt local difficulty prediction if classifier is trained or loadable
        if self.difficulty_classifier.is_trained or self.difficulty_classifier.load():
            need_difficulty = [
                q
                for q in active_questions
                if not q.is_verified
                and _is_blank(q.difficulty)
                and q.id not in secondary_to_primary
            ]
            if need_difficulty:
                local_texts = [q.question_text for q in need_difficulty]
                local_embs = np.vstack([emb_by_id[q.id] for q in need_difficulty])
                local_preds = self.difficulty_classifier.predict_with_confidence(
                    local_texts, local_embs
                )

                with get_session(self.database_url) as session:
                    for q_obj, (pred_diff, _conf) in zip(need_difficulty, local_preds):
                        if pred_diff is not None:
                            db_q = session.get(Question, q_obj.id)
                            if db_q is not None and not db_q.is_verified:
                                db_q.difficulty = pred_diff
                                locally_classified_ids.add(q_obj.id)
                result.classified_locally = len(locally_classified_ids)

        # Refresh active questions after local predictions
        with get_session(self.database_url) as session:
            active_questions = get_all_questions(session, include_duplicates=False)

        # 4b. Send remaining unique unclassified questions to Gemini Flash in batches
        if use_llm:
            to_classify_llm = [
                q
                for q in active_questions
                if not q.is_verified
                and q.id not in secondary_to_primary
                and (
                    _is_blank(q.topic)
                    or _is_blank(q.difficulty)
                    or _is_blank(q.bloom_level)
                )
            ]
            if to_classify_llm:
                llm_results = classify_batch(
                    to_classify_llm,
                    allowed_topics=allowed_topics,
                    client=self.gemini_client,
                    errors=result.llm_errors,
                )
                with get_session(self.database_url) as session:
                    for item in llm_results:
                        db_q = session.get(Question, item.question_id)
                        if db_q is None or db_q.is_verified:
                            continue
                        if _is_blank(db_q.topic):
                            db_q.topic = item.topic
                        if _is_blank(db_q.difficulty):
                            db_q.difficulty = item.difficulty.value
                        if _is_blank(db_q.bloom_level):
                            db_q.bloom_level = item.bloom_level.value
                        if _is_blank(db_q.question_type):
                            db_q.question_type = item.question_type.value
                result.classified_via_llm = len(llm_results)

        # 4c. Offline Bloom's Taxonomy Fallback (ensures 100% categorization offline or on API outage)
        if enable_offline_fallback:
            with get_session(self.database_url) as session:
                active_questions = get_all_questions(session, include_duplicates=False)

            to_classify_fallback = [
                q
                for q in active_questions
                if not q.is_verified
                and q.id not in secondary_to_primary
                and (
                    _is_blank(q.topic)
                    or _is_blank(q.difficulty)
                    or _is_blank(q.bloom_level)
                    or _is_blank(q.question_type)
                )
            ]
            if to_classify_fallback:
                fallback_items = self.offline_fallback.classify_questions(
                    to_classify_fallback,
                    allowed_topics=allowed_topics,
                    emb_by_id=emb_by_id,
                    embedding_manager=self.embedding_manager,
                )
                with get_session(self.database_url) as session:
                    for item in fallback_items:
                        db_q = session.get(Question, item.question_id)
                        if db_q is None or db_q.is_verified:
                            continue
                        if _is_blank(db_q.topic):
                            db_q.topic = item.topic
                        if _is_blank(db_q.difficulty):
                            db_q.difficulty = item.difficulty.value
                        if _is_blank(db_q.bloom_level):
                            db_q.bloom_level = item.bloom_level.value
                        if _is_blank(db_q.question_type):
                            db_q.question_type = item.question_type.value
                result.classified_via_fallback = len(fallback_items)

        # 4d. Propagate canonical question metadata to pending semantic twins (0 extra API tokens)
        if secondary_to_primary:
            propagated = 0
            with get_session(self.database_url) as session:
                for sec_id, prim_id in secondary_to_primary.items():
                    sec_q = session.get(Question, sec_id)
                    prim_q = session.get(Question, prim_id)
                    if sec_q is None or prim_q is None or sec_q.is_verified:
                        continue
                    changed = False
                    if _is_blank(sec_q.topic) and not _is_blank(prim_q.topic):
                        sec_q.topic = prim_q.topic
                        changed = True
                    if _is_blank(sec_q.difficulty) and not _is_blank(prim_q.difficulty):
                        sec_q.difficulty = prim_q.difficulty
                        changed = True
                    if _is_blank(sec_q.bloom_level) and not _is_blank(prim_q.bloom_level):
                        sec_q.bloom_level = prim_q.bloom_level
                        changed = True
                    if _is_blank(sec_q.question_type) and not _is_blank(prim_q.question_type):
                        sec_q.question_type = prim_q.question_type
                        changed = True
                    if changed:
                        propagated += 1
            result.propagated_to_similar = propagated

        self._notify(progress_callback, "Stage 4 complete", 0.85)

        # ------------------------------------------------------------------
        # Stage 5: Clustering & Weak-Topic Gap Detection
        # ------------------------------------------------------------------
        self._notify(
            progress_callback, "Stage 5: Clustering topics & detecting gaps", 0.90
        )
        with get_session(self.database_url) as session:
            result.clustering = run_topic_clustering(
                ids, embeddings, db_session=session
            )
            final_questions = get_all_questions(session, include_duplicates=False)

        result.topics_discovered = len(
            {q.topic.strip() for q in final_questions if not _is_blank(q.topic)}
        )
        result.weak_topics = detect_weakly_covered_topics(final_questions)
        self._notify(progress_callback, "Pipeline complete", 1.0)
        return result


def insert_generated_questions(
    draft_questions: Sequence[Dict[str, Any]],
    *,
    database_url: Optional[str] = None,
) -> Dict[str, Any]:
    """Persist instructor-approved AI-drafted gap questions with SHA-256 deduplication."""
    init_db(database_url)
    added_ids: List[int] = []
    skipped_duplicates = 0

    with get_session(database_url) as session:
        for item in draft_questions:
            raw_text = " ".join(str(item.get("question_text") or "").strip().split())
            if not raw_text:
                continue
            text_hash = compute_text_hash(raw_text)
            if get_question_by_hash(session, text_hash) is not None:
                skipped_duplicates += 1
                continue
            created = create_question(
                session,
                raw_text,
                question_type=item.get("question_type"),
                answer_key=item.get("answer_key"),
                topic=item.get("topic"),
                difficulty=item.get("difficulty"),
                bloom_level=item.get("bloom_level"),
                usage_count=0,
                is_verified=True,
            )
            added_ids.append(created.id)

    return {
        "added_count": len(added_ids),
        "skipped_duplicates": skipped_duplicates,
        "added_ids": added_ids,
    }
