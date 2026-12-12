"""Local Scikit-learn difficulty classifier combining embeddings and spaCy Bloom verb features."""

from __future__ import annotations

import logging
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from config.settings import (
    LOCAL_CLASSIFIER_CONFIDENCE_THRESHOLD,
    LOCAL_CLASSIFIER_PATH,
    PROJECT_ROOT,
)
from src.schemas import DifficultyLevel

logger = logging.getLogger(__name__)

VALID_DIFFICULTIES = {level.value for level in DifficultyLevel}

# Bloom's Taxonomy action verbs ordered from lower-order (1) to higher-order (6) cognition
BLOOM_VERB_LEXICON: Dict[str, Tuple[str, ...]] = {
    "Remember": (
        "define",
        "list",
        "state",
        "name",
        "identify",
        "recall",
        "recognize",
        "match",
        "label",
        "select",
        "specify",
        "what",
        "which",
        "true",
        "false",
    ),
    "Understand": (
        "explain",
        "summarize",
        "compare",
        "contrast",
        "distinguish",
        "classify",
        "interpret",
        "paraphrase",
        "discuss",
        "illustrate",
        "describe",
        "differ",
        "difference",
    ),
    "Apply": (
        "implement",
        "solve",
        "write",
        "compute",
        "calculate",
        "trace",
        "apply",
        "demonstrate",
        "use",
        "execute",
        "construct",
        "show",
        "output",
    ),
    "Analyze": (
        "analyze",
        "analyse",
        "debug",
        "differentiate",
        "examine",
        "investigate",
        "categorize",
        "deduce",
        "dissect",
        "infer",
        "diagnose",
        "complexity",
    ),
    "Evaluate": (
        "evaluate",
        "justify",
        "critique",
        "assess",
        "defend",
        "judge",
        "argue",
        "prioritize",
        "recommend",
        "weigh",
        "trade-off",
        "suitability",
        "preferable",
    ),
    "Create": (
        "design",
        "architect",
        "refactor",
        "formulate",
        "build",
        "synthesize",
        "devise",
        "propose",
        "invent",
        "develop",
        "compose",
    ),
}

BLOOM_LEVEL_ORDER: Tuple[str, ...] = (
    "Remember",
    "Understand",
    "Apply",
    "Analyze",
    "Evaluate",
    "Create",
)

_BLOOM_PATTERNS: Dict[str, List[re.Pattern[str]]] = {
    level: [re.compile(rf"\b{re.escape(verb)}\b", re.IGNORECASE) for verb in verbs]
    for level, verbs in BLOOM_VERB_LEXICON.items()
}


def _resolve_model_path(model_path: Optional[Union[str, Path]] = None) -> Path:
    raw = Path(model_path) if model_path is not None else Path(LOCAL_CLASSIFIER_PATH)
    if not raw.is_absolute():
        return (PROJECT_ROOT / raw).resolve()
    return raw


class LocalDifficultyClassifier:
    """Teacher-Student local difficulty classifier with confidence-thresholded fallback."""

    def __init__(
        self,
        model_path: Optional[Union[str, Path]] = None,
        confidence_threshold: Optional[float] = None,
    ) -> None:
        self.model_path = _resolve_model_path(model_path)
        self.confidence_threshold = (
            float(LOCAL_CLASSIFIER_CONFIDENCE_THRESHOLD)
            if confidence_threshold is None
            else float(confidence_threshold)
        )
        self._pipeline: Optional[Pipeline] = None
        self._embedding_dim: Optional[int] = None
        self._nlp: Any = None
        self._spacy_has_lemmatizer: bool = False

    @property
    def is_trained(self) -> bool:
        """Return True if a trained scikit-learn pipeline is loaded in memory."""
        return self._pipeline is not None

    def _get_nlp(self) -> Any:
        """Lazily load spaCy (`en_core_web_sm` if installed, else `spacy.blank('en')`)."""
        if self._nlp is None:
            import spacy

            try:
                self._nlp = spacy.load("en_core_web_sm", disable=["ner", "parser"])
                self._spacy_has_lemmatizer = True
            except OSError:
                logger.info(
                    "spaCy model 'en_core_web_sm' not found; falling back to spacy.blank('en') + regex."
                )
                self._nlp = spacy.blank("en")
                self._spacy_has_lemmatizer = False
        return self._nlp

    def extract_bloom_features(self, texts: Sequence[str]) -> np.ndarray:
        """Extract Bloom's taxonomy action verb and structural linguistic features via spaCy + regex."""
        if not texts:
            return np.empty((0, len(BLOOM_LEVEL_ORDER) * 2 + 4), dtype=np.float32)

        nlp = self._get_nlp()
        rows: List[List[float]] = []

        for text in texts:
            doc = nlp(str(text))
            lower_text = str(text).lower()

            # Collect lemmatized or lowercased alpha tokens for verb matching
            tokens_set = set()
            word_count = 0
            for tok in doc:
                if not tok.is_space and not tok.is_punct:
                    word_count += 1
                    tokens_set.add(tok.text.lower())
                    if self._spacy_has_lemmatizer and tok.lemma_:
                        tokens_set.add(tok.lemma_.lower())

            level_counts: List[float] = []
            level_flags: List[float] = []
            weighted_sum = 0.0
            total_hits = 0.0

            for idx, level in enumerate(BLOOM_LEVEL_ORDER, start=1):
                verbs = BLOOM_VERB_LEXICON[level]
                token_hits = sum(1 for v in verbs if v in tokens_set)
                regex_hits = sum(
                    len(pattern.findall(lower_text)) for pattern in _BLOOM_PATTERNS[level]
                )
                hits = float(max(token_hits, regex_hits))
                level_counts.append(hits)
                level_flags.append(1.0 if hits > 0 else 0.0)
                weighted_sum += hits * idx
                total_hits += hits

            avg_bloom_level = (weighted_sum / total_hits) if total_hits > 0 else 0.0
            has_code = 1.0 if ("`" in lower_text or "()" in lower_text) else 0.0
            is_true_false = 1.0 if "true or false" in lower_text else 0.0

            features = (
                level_counts
                + level_flags
                + [
                    avg_bloom_level / 6.0,
                    min(word_count, 100) / 100.0,
                    has_code,
                    is_true_false,
                ]
            )
            rows.append(features)

        return np.asarray(rows, dtype=np.float32)

    def build_features(
        self, texts: Sequence[str], embeddings: np.ndarray
    ) -> np.ndarray:
        """Concatenate dense question embeddings with spaCy Bloom linguistic features."""
        emb = np.asarray(embeddings, dtype=np.float32)
        if emb.ndim == 1:
            emb = emb.reshape(1, -1)
        if len(texts) != emb.shape[0]:
            raise ValueError(
                f"Mismatch between {len(texts)} texts and {emb.shape[0]} embeddings."
            )
        bloom_feats = self.extract_bloom_features(texts)
        return np.hstack([emb, bloom_feats]).astype(np.float32, copy=False)

    def train(
        self,
        texts: Sequence[str],
        embeddings: np.ndarray,
        labels: Sequence[str],
        *,
        min_samples_per_class: int = 2,
        save: bool = True,
    ) -> Dict[str, Any]:
        """Train LogisticRegression on embeddings + Bloom features and persist to .joblib."""
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length.")

        emb = np.asarray(embeddings, dtype=np.float32)
        if emb.ndim == 1 and len(texts) == 1:
            emb = emb.reshape(1, -1)

        valid_indices: List[int] = []
        clean_labels: List[str] = []
        for idx, raw_label in enumerate(labels):
            if raw_label is None:
                continue
            label_str = str(raw_label).strip()
            if label_str in VALID_DIFFICULTIES:
                valid_indices.append(idx)
                clean_labels.append(label_str)

        counts = Counter(clean_labels)
        eligible_classes = [
            cls for cls, cnt in counts.items() if cnt >= min_samples_per_class
        ]
        if len(eligible_classes) < 2:
            return {
                "trained": False,
                "reason": (
                    f"Insufficient labeled samples across classes (need >= 2 classes with "
                    f">= {min_samples_per_class} samples each; found {dict(counts)})."
                ),
                "class_counts": dict(counts),
            }

        # Keep only samples belonging to classes that satisfy min_samples_per_class
        kept_indices = [
            idx
            for idx, lbl in zip(valid_indices, clean_labels)
            if lbl in eligible_classes
        ]
        kept_texts = [texts[i] for i in kept_indices]
        kept_emb = emb[kept_indices]
        kept_labels = [str(labels[i]).strip() for i in kept_indices]

        X = self.build_features(kept_texts, kept_emb)
        y = np.asarray(kept_labels)

        pipeline = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "classifier",
                    LogisticRegression(
                        max_iter=1000,
                        class_weight="balanced",
                        random_state=42,
                    ),
                ),
            ]
        )
        pipeline.fit(X, y)

        self._pipeline = pipeline
        self._embedding_dim = int(kept_emb.shape[1])

        if save:
            self.save()

        train_acc = float(pipeline.score(X, y))
        return {
            "trained": True,
            "n_samples": len(kept_labels),
            "classes": sorted(eligible_classes),
            "class_counts": {cls: counts[cls] for cls in sorted(eligible_classes)},
            "train_accuracy": train_acc,
            "model_path": str(self.model_path),
        }

    def save(self) -> Path:
        """Persist trained pipeline and metadata to disk using joblib."""
        if self._pipeline is None:
            raise RuntimeError("Cannot save LocalDifficultyClassifier before training.")
        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "pipeline": self._pipeline,
            "embedding_dim": self._embedding_dim,
            "confidence_threshold": self.confidence_threshold,
        }
        joblib.dump(payload, self.model_path)
        return self.model_path

    def load(self) -> bool:
        """Load a persisted classifier from disk if present."""
        if not self.model_path.exists():
            return False
        payload = joblib.load(self.model_path)
        self._pipeline = payload["pipeline"]
        self._embedding_dim = payload.get("embedding_dim")
        return True

    def predict_with_confidence(
        self,
        texts: Sequence[str],
        embeddings: np.ndarray,
    ) -> List[Tuple[Optional[str], float]]:
        """Predict difficulty locally when max probability >= confidence_threshold.

        Returns:
            List of `(predicted_difficulty_or_None, max_probability)` tuples.
            When confidence is below `self.confidence_threshold` or the model is
            untrained, returns `(None, max_probability)` to signal Gemini fallback.
        """
        if not texts:
            return []

        if self._pipeline is None and not self.load():
            return [(None, 0.0) for _ in texts]

        assert self._pipeline is not None
        emb = np.asarray(embeddings, dtype=np.float32)
        if emb.ndim == 1:
            emb = emb.reshape(1, -1)

        if self._embedding_dim is not None and emb.shape[1] != self._embedding_dim:
            logger.warning(
                "Embedding dimension mismatch (expected %d, got %d); falling back to LLM.",
                self._embedding_dim,
                emb.shape[1],
            )
            return [(None, 0.0) for _ in texts]

        X = self.build_features(texts, emb)
        proba_matrix = self._pipeline.predict_proba(X)
        classes = list(self._pipeline.classes_)

        predictions: List[Tuple[Optional[str], float]] = []
        for probs in proba_matrix:
            best_idx = int(np.argmax(probs))
            best_prob = float(probs[best_idx])
            if best_prob >= self.confidence_threshold:
                predictions.append((str(classes[best_idx]), best_prob))
            else:
                predictions.append((None, best_prob))
        return predictions


def train_local_classifier_from_db(
    database_url: Optional[str] = None,
    embedding_manager: Optional[Any] = None,
    *,
    verified_only: bool = True,
    model_path: Optional[Union[str, Path]] = None,
    min_samples_per_class: int = 2,
) -> Dict[str, Any]:
    """Train and persist LocalDifficultyClassifier from labeled questions in SQLite."""
    from src.database import get_all_questions, get_session
    from src.embeddings import EmbeddingManager

    with get_session(database_url) as session:
        all_questions = get_all_questions(session, include_duplicates=False)

    labeled = [
        q
        for q in all_questions
        if q.difficulty in VALID_DIFFICULTIES and (not verified_only or q.is_verified)
    ]

    if not labeled:
        return {"trained": False, "reason": "No labeled questions available in database."}

    manager = embedding_manager or EmbeddingManager()
    q_items = [(q.id, q.question_text) for q in labeled]
    _, embeddings = manager.get_or_compute_embeddings(q_items)

    clf = LocalDifficultyClassifier(model_path=model_path)
    return clf.train(
        texts=[q.question_text for q in labeled],
        embeddings=embeddings,
        labels=[q.difficulty for q in labeled],
        min_samples_per_class=min_samples_per_class,
        save=True,
    )
