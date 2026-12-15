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
from src.schemas import (
    BloomLevel,
    DifficultyLevel,
    QuestionAnalysisItem,
    QuestionType,
)

logger = logging.getLogger(__name__)

VALID_DIFFICULTIES = {level.value for level in DifficultyLevel}
VALID_QUESTION_TYPES = {qt.value for qt in QuestionType}
VALID_BLOOM_LEVELS = {bl.value for bl in BloomLevel}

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


# ---------------------------------------------------------------------------
# Offline Bloom's Taxonomy Fallback Classifier (Zero-Internet / Demo-Safe)
# ---------------------------------------------------------------------------

# Ordered domain & topic keyword rules (evaluated by weighted phrase hits)
OFFLINE_TOPIC_LEXICON: Dict[str, Tuple[str, ...]] = {
    "Generative AI": (
        "generative ai",
        "genai",
        "rag",
        "retrieval-augmented",
        "lora",
        "qlora",
        "peft",
        "rlhf",
        "dpo",
        "direct preference",
        "prompt engineering",
        "chain-of-thought",
        "in-context learning",
        "few-shot",
        "zero-shot",
        "diffusion",
        "ddpm",
        "latent diffusion",
        "hallucination",
        "kv-cache",
        "kv cache",
        "top-p",
        "nucleus sampling",
        "guardrail",
        "red-teaming",
        "vector database",
        "autoregressive llm",
        "large language model",
    ),
    "Computer Vision": (
        "computer vision",
        "convolutional",
        "cnn",
        "receptive field",
        "object detection",
        "yolo",
        "faster r-cnn",
        "anchor box",
        "non-maximum suppression",
        "nms",
        "iou",
        "intersection over union",
        "semantic segmentation",
        "instance segmentation",
        "panoptic",
        "u-net",
        "mask r-cnn",
        "sobel",
        "canny",
        "sift",
        "homography",
        "epipolar",
        "optical flow",
        "vision transformer",
        "vit",
        "bilinear interpolation",
        "feature pyramid",
    ),
    "Natural Language Processing": (
        "natural language processing",
        "nlp",
        "tokenization",
        "byte-pair encoding",
        "bpe",
        "wordpiece",
        "lemmatization",
        "stemming",
        "word2vec",
        "skip-gram",
        "cbow",
        "glove",
        "fasttext",
        "named entity recognition",
        "ner",
        "part-of-speech",
        "pos tagging",
        "tf-idf",
        "bm25",
        "bleu",
        "rouge",
        "perplexity",
        "bert",
        "masked language",
        "dependency parsing",
        "coreference",
        "seq2seq",
    ),
    "Deep Learning": (
        "deep learning",
        "neural network",
        "backpropagation",
        "vanishing gradient",
        "exploding gradient",
        "relu",
        "gelu",
        "leaky relu",
        "sigmoid",
        "softmax",
        "batch normalization",
        "layer normalization",
        "dropout",
        "xavier",
        "he initialization",
        "adamw",
        "adam optimizer",
        "rmsprop",
        "momentum",
        "lstm",
        "gru",
        "recurrent neural",
        "autoencoder",
        "contrastive learning",
        "knowledge distillation",
        "quantization",
        "neural pruning",
    ),
    "Data Mining": (
        "data mining",
        "apriori",
        "fp-growth",
        "frequent itemset",
        "association rule",
        "support and confidence",
        "lift metric",
        "dbscan",
        "agglomerative",
        "dendrogram",
        "hierarchical clustering",
        "isolation forest",
        "local outlier factor",
        "lof",
        "pagerank",
        "community detection",
        "betweenness centrality",
        "olap",
        "star schema",
        "snowflake schema",
        "data warehouse",
        "concept drift",
        "reservoir sampling",
        "minhash",
        "locality-sensitive hashing",
    ),
    "Data Analysis": (
        "data analysis",
        "exploratory data analysis",
        "interquartile range",
        "iqr",
        "skewness",
        "kurtosis",
        "p-value",
        "null hypothesis",
        "type i error",
        "type ii error",
        "statistical power",
        "confidence interval",
        "a/b test",
        "anova",
        "chi-square",
        "mann-whitney",
        "central limit theorem",
        "pandas",
        "groupby",
        "pivot table",
        "missing at random",
        "mcar",
        "heteroscedasticity",
        "multicollinearity",
        "variance inflation factor",
        "vif",
        "simpson's paradox",
        "seasonality",
        "autocorrelation",
        "arima",
    ),
    "Machine Learning": (
        "machine learning",
        "bias-variance",
        "overfitting",
        "underfitting",
        "cross-validation",
        "k-fold",
        "ridge regression",
        "lasso",
        "elastic net",
        "l1 regularization",
        "l2 regularization",
        "logistic regression",
        "random forest",
        "bagging",
        "gradient boosting",
        "xgboost",
        "adaboost",
        "decision tree",
        "gini impurity",
        "information gain",
        "support vector machine",
        "svm",
        "kernel trick",
        "rbf kernel",
        "k-nearest",
        "k-nn",
        "naive bayes",
        "roc-auc",
        "precision-recall",
        "f1-score",
        "principal component analysis",
        "pca",
        "silhouette score",
        "shap",
        "smote",
    ),
    "Cybersecurity & Cryptography": (
        "encryption",
        "symmetric-key",
        "asymmetric-key",
        "cryptographic",
        "salt",
        "rainbow table",
        "sql injection",
        "parameterized queries",
        "tls",
        "x.509",
        "certificate",
        "xss",
        "csrf",
    ),
    "Databases & SQL": (
        "sql",
        "inner join",
        "left join",
        "acid",
        "normal form",
        "1nf",
        "2nf",
        "3nf",
        "relational schema",
        "database column",
        "select queries",
        "foreign key",
        "primary key",
        "b-tree",
        "hash index",
        "phantom read",
        "dirty read",
        "relational database",
        "transaction isolation",
    ),
    "Operating Systems & Concurrency": (
        "operating system",
        "process and a thread",
        "threads and processes",
        "deadlock",
        "coffman",
        "virtual memory",
        "demand paging",
        "cpu scheduling",
        "convoy effect",
        "mutex",
        "semaphore",
        "thrashing",
        "race condition",
        "preemptive",
        "multitasking",
    ),
    "Object-Oriented Programming": (
        "polymorphism",
        "object-oriented",
        "oop",
        "solid",
        "liskov",
        "composition",
        "inheritance",
        "classmethod",
        "staticmethod",
        "abstract base class",
        "method resolution order",
        "mro",
        "singleton",
        "design pattern",
        "encapsulation",
        "@property",
        "property decorator",
        "strategy pattern",
        "name mangling",
        "double underscores",
    ),
    "Algorithms & Complexity": (
        "binary search",
        "merge sort",
        "quicksort",
        "dijkstra",
        "bellman-ford",
        "dynamic programming",
        "optimal substructure",
        "breadth-first search",
        "depth-first search",
        "bfs",
        "dfs",
        "counting sort",
        "sorting algorithm",
        "polynomial time",
        "in np",
        "master theorem",
        "recurrence relation",
        "memoization",
        "tabulation",
        "big-o",
        "time complexity",
    ),
    "Data Structures": (
        "stack",
        "queue",
        "lifo",
        "fifo",
        "hash collision",
        "hash table",
        "hash map",
        "singly linked list",
        "doubly linked list",
        "linked list",
        "binary search tree",
        "min-heap",
        "binary heap",
        "adjacency list",
        "adjacency matrix",
        "graph representation",
        "in-order",
        "traversal",
        "trie",
        "prefix tree",
        "avl",
        "red-black",
        "least recently used",
        "lru cache",
        "lru",
    ),
    "Python Fundamentals": (
        "python list",
        "python tuple",
        "lists and tuples",
        "decorator",
        "mutable argument",
        "generator function",
        "yield",
        "list comprehension",
        "global interpreter lock",
        "gil",
        "cpython",
        "shallow copy",
        "deep copy",
        "context manager",
        "with statement",
        "__enter__",
        "iterator class",
        "fibonacci",
        "membership testing",
        "dunder",
        "python",
    ),
}

_OFFLINE_TOPIC_PATTERNS: Dict[str, List[Tuple[re.Pattern[str], int]]] = {
    topic: [
        (
            re.compile(
                rf"(?<![a-z0-9]){re.escape(kw)}(?![a-z0-9])", re.IGNORECASE
            ),
            3 if (" " in kw or "-" in kw) else 1,
        )
        for kw in keywords
    ]
    for topic, keywords in OFFLINE_TOPIC_LEXICON.items()
}

_MCQ_PATTERN = re.compile(r"(\([A-Da-d]\)|\b[A-Da-d]\)\s)")


class OfflineFallbackClassifier:
    """Deterministic Bloom's Taxonomy & domain classifier guaranteeing 100% offline operation."""

    def __init__(self) -> None:
        self._feature_helper = LocalDifficultyClassifier()

    @staticmethod
    def infer_question_type(
        text: str, existing_type: Optional[str] = None
    ) -> QuestionType:
        """Preserve valid existing question_type or infer from prompt phrasing."""
        if existing_type and existing_type.strip() in VALID_QUESTION_TYPES:
            return QuestionType(existing_type.strip())

        cleaned = text.strip()
        lower = cleaned.lower()
        if lower.startswith("true or false") or "true or false:" in lower:
            return QuestionType.TRUE_FALSE
        if len(_MCQ_PATTERN.findall(cleaned)) >= 2:
            return QuestionType.MCQ

        word_count = len(cleaned.split())
        essay_cues = (
            "design ",
            "architect ",
            "propose ",
            "refactor ",
            "evaluate ",
            "critique ",
            "discuss in detail",
            "formulate ",
        )
        if any(lower.startswith(cue) for cue in essay_cues) or word_count >= 28:
            return QuestionType.ESSAY
        return QuestionType.SHORT_ANSWER

    def infer_bloom_level(
        self, text: str, question_type: Optional[str] = None
    ) -> BloomLevel:
        """Categorize cognitive tier using spaCy + Bloom's Taxonomy action verbs."""
        cleaned = text.strip()
        lower = cleaned.lower()
        first_clause = lower[:60]

        # Score each Bloom tier: regex verb hits + bonus for leading imperative verb
        best_level = "Remember"
        best_score = -1.0

        # Prioritize higher-order action verbs when explicitly present at the start
        tier_weights = {
            "Remember": 1.0,
            "Understand": 1.25,
            "Apply": 1.45,
            "Analyze": 1.65,
            "Evaluate": 1.85,
            "Create": 2.0,
        }

        for level in BLOOM_LEVEL_ORDER:
            hits = sum(
                len(pattern.findall(lower)) for pattern in _BLOOM_PATTERNS[level]
            )
            if hits == 0:
                continue
            leading_bonus = (
                1.5
                if any(
                    first_clause.startswith(v) or f" {v} " in f" {first_clause} "
                    for v in BLOOM_VERB_LEXICON[level]
                    if v not in {"what", "which", "true", "false"}
                )
                else 0.0
            )
            score = hits * tier_weights[level] + leading_bonus
            if score >= best_score:
                best_score = score
                best_level = level

        q_type = (question_type or "").strip()
        if best_score < 0:
            best_level = (
                "Remember"
                if q_type in {"True/False", "MCQ"}
                else "Understand"
            )
        elif q_type == "True/False" and best_level in {"Evaluate", "Create"}:
            best_level = "Understand"

        return BloomLevel(best_level)

    @staticmethod
    def infer_difficulty(
        text: str, bloom_level: str, question_type: str
    ) -> DifficultyLevel:
        """Map Bloom's Taxonomy cognitive level and format into Easy / Medium / Hard."""
        word_count = len(text.split())

        if bloom_level in {"Evaluate", "Create"} or question_type == "Essay":
            return DifficultyLevel.HARD
        if bloom_level == "Analyze":
            return (
                DifficultyLevel.HARD
                if word_count >= 22
                else DifficultyLevel.MEDIUM
            )
        if bloom_level in {"Understand", "Apply"}:
            if question_type in {"True/False", "MCQ"} and word_count <= 17:
                return DifficultyLevel.EASY
            return DifficultyLevel.MEDIUM
        # Remember tier
        if word_count >= 26 and question_type == "Short Answer":
            return DifficultyLevel.MEDIUM
        return DifficultyLevel.EASY

    @staticmethod
    def infer_topic(
        text: str,
        *,
        allowed_topics: Optional[Sequence[str]] = None,
        question_embedding: Optional[np.ndarray] = None,
        topic_embeddings: Optional[np.ndarray] = None,
    ) -> str:
        """Infer topic from syllabus constraints (semantic + lexical) or built-in domain lexicon."""
        lower = text.lower()

        if allowed_topics:
            clean_allowed = [t.strip() for t in allowed_topics if t and t.strip()]
            if clean_allowed:
                if (
                    question_embedding is not None
                    and topic_embeddings is not None
                    and topic_embeddings.shape[0] == len(clean_allowed)
                ):
                    q_vec = np.asarray(question_embedding, dtype=np.float32).reshape(-1)
                    q_norm = np.linalg.norm(q_vec) or 1.0
                    t_norms = np.linalg.norm(topic_embeddings, axis=1)
                    t_norms = np.where(t_norms == 0, 1.0, t_norms)
                    sims = (topic_embeddings @ q_vec) / (t_norms * q_norm)
                    return clean_allowed[int(np.argmax(sims))]

                # Lexical overlap fallback against allowed_topics
                best_topic = clean_allowed[0]
                best_hits = -1
                text_tokens = set(re.findall(r"[a-z0-9]+", lower))
                for candidate in clean_allowed:
                    cand_tokens = set(re.findall(r"[a-z0-9]+", candidate.lower()))
                    hits = len(text_tokens & cand_tokens) + (
                        3 if candidate.lower() in lower else 0
                    )
                    if hits > best_hits:
                        best_hits = hits
                        best_topic = candidate
                return best_topic

        best_topic = "General Computer Science & AI"
        best_score = 0
        for topic, compiled_list in _OFFLINE_TOPIC_PATTERNS.items():
            score = 0
            for pattern, weight in compiled_list:
                if pattern.search(lower):
                    score += weight
            if score > best_score:
                best_score = score
                best_topic = topic

        return best_topic

    def classify_questions(
        self,
        questions: Sequence[Any],
        *,
        allowed_topics: Optional[Sequence[str]] = None,
        emb_by_id: Optional[Dict[int, np.ndarray]] = None,
        embedding_manager: Optional[Any] = None,
    ) -> List[QuestionAnalysisItem]:
        """Classify a batch of questions 100% offline using Bloom's Taxonomy & domain rules."""
        if not questions:
            return []

        clean_allowed = (
            [t.strip() for t in allowed_topics if t and t.strip()]
            if allowed_topics
            else []
        )
        topic_embeddings: Optional[np.ndarray] = None
        if clean_allowed and embedding_manager is not None and emb_by_id:
            try:
                topic_embeddings = embedding_manager._encode_texts(
                    clean_allowed, normalize_embeddings=True
                )
            except Exception:  # noqa: BLE001
                topic_embeddings = None

        results: List[QuestionAnalysisItem] = []
        for item in questions:
            if isinstance(item, tuple):
                q_id = int(item[0])
                q_text = str(item[1])
                existing_type = str(item[2]) if len(item) >= 3 and item[2] else None
                existing_topic = None
                existing_diff = None
                existing_bloom = None
            elif isinstance(item, dict):
                q_id = int(item["id"])
                q_text = str(item["question_text"])
                existing_type = item.get("question_type")
                existing_topic = item.get("topic")
                existing_diff = item.get("difficulty")
                existing_bloom = item.get("bloom_level")
            else:
                q_id = int(getattr(item, "id"))
                q_text = str(getattr(item, "question_text"))
                existing_type = getattr(item, "question_type", None)
                existing_topic = getattr(item, "topic", None)
                existing_diff = getattr(item, "difficulty", None)
                existing_bloom = getattr(item, "bloom_level", None)

            q_type = self.infer_question_type(q_text, existing_type=existing_type)

            if existing_bloom and str(existing_bloom).strip() in VALID_BLOOM_LEVELS:
                bloom = BloomLevel(str(existing_bloom).strip())
            else:
                bloom = self.infer_bloom_level(q_text, question_type=q_type.value)

            if existing_diff and str(existing_diff).strip() in VALID_DIFFICULTIES:
                diff = DifficultyLevel(str(existing_diff).strip())
            else:
                diff = self.infer_difficulty(
                    q_text, bloom_level=bloom.value, question_type=q_type.value
                )

            if (
                existing_topic
                and str(existing_topic).strip()
                and (not clean_allowed or str(existing_topic).strip() in clean_allowed)
            ):
                topic = str(existing_topic).strip()
            else:
                q_emb = emb_by_id.get(q_id) if emb_by_id else None
                topic = self.infer_topic(
                    q_text,
                    allowed_topics=clean_allowed or None,
                    question_embedding=q_emb,
                    topic_embeddings=topic_embeddings,
                )

            results.append(
                QuestionAnalysisItem(
                    question_id=q_id,
                    topic=topic,
                    bloom_level=bloom,
                    difficulty=diff,
                    question_type=q_type,
                    reasoning=(
                        f"Offline Bloom's Taxonomy fallback mapped cognitive tier "
                        f"'{bloom.value}' and format '{q_type.value}' to '{diff.value}'."
                    ),
                )
            )
        return results
