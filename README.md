# Smart Question Bank Analysis Application

An intelligent academic question bank analytics and exam generation platform powered by a **Hybrid AI Architecture** combining **Natural Language Processing (NLP)**, **Local Machine Learning (ML)**, **Google Gemini Flash LLMs**, and **Integer Linear Programming (ILP)** optimization.

---

## Problem Statement & Overview

Educators maintaining large question banks face four recurring operational challenges:
1. **Hidden Semantic Duplicates:** Paraphrased questions accumulate across semesters and bypass simple text-matching deduplication.
2. **Unbalanced Syllabus Coverage:** Some syllabus topics become heavily over-represented while critical topics remain under-tested.
3. **Expensive & Inconsistent Labeling:** Manually tagging every question by topic, Bloom's Taxonomy level, and difficulty is slow, while sending every record to an LLM wastes API tokens.
4. **Manual Exam Assembly:** Constructing an exam that simultaneously meets exact difficulty ratios, question-type quotas, topic diversity, zero near-duplicate overlap, and minimal question reuse is a combinatorial optimization problem.

This application solves all four end-to-end through an 8-stage pipeline backed by SQLite, cached local embeddings, a Teacher–Student hybrid classifier, PuLP ILP optimization, and a multi-page Streamlit web interface.

---

## Hybrid AI Architecture (8-Stage Pipeline)

Semantic deduplication runs *before* LLM classification to eliminate redundant API calls, reduce token consumption, and minimize latency:

```text
[1. Data Ingestion & SHA-256 Hashing (CSV / Excel)]
                        │
                        ▼
[2. Semantic Embeddings (Sentence Transformers + .npz Cache)]
                        │
                        ▼
[3. Similarity Engine (Pairwise Cosine Similarity & Deduplication)]
                        │ (Unique Non-Duplicate Questions Only)
                        ▼
[4. Hybrid Classification (Local Scikit-learn ML >= 0.75 -> Gemini Flash Batched JSON -> Offline Bloom Fallback)]
                        │
                        ▼
[5. Clustering Engine (Dynamic PCA + K-Means -> Silhouette K & Topic Gaps)]
                        │
                        ▼
[6. Analytics Engine (KPIs, Distributions, Topic x Difficulty Heatmap, Usage Stats)]
                        │
                        ▼
[7. Smart Exam Generator (PuLP ILP Optimization + Mutual Exclusion + Usage Tracking)]
                        │
                        ▼
[8. AI Insights & Export (Gemini Executive Summary, Gap Drafting, PDF/DOCX Export)]
```

### Tech Stack

| Layer | Technology | Role |
| --- | --- | --- |
| **Core Language** | Python 3.10+ | Primary application & ML runtime |
| **LLM Engine** | Google Gemini Flash (`google-genai`) | Batched Pydantic Structured JSON classification, executive insights, gap question drafting |
| **Embeddings** | `sentence-transformers` (`all-MiniLM-L6-v2`) | Local dense semantic vectors persisted in `models/embeddings_cache.npz` |
| **NLP Features** | `spaCy` + Regex | Text normalization and Bloom's Taxonomy action-verb extraction |
| **Local ML & Clustering** | `scikit-learn` (`LogisticRegression`, `PCA`, `KMeans`) | Teacher–Student local difficulty classifier (`>= 0.75` routing) + topic clustering |
| **Optimization** | `PuLP` (CBC ILP Solver) | Optimal exam selection with hard constraints, mutual exclusion ($x_i + x_j \le 1$), and freshness minimization |
| **Data & Validation** | `pandas`, `pydantic` v2 | Tabular ingestion, strict LLM output contracts, and exam constraint validation |
| **Database** | `SQLite` via `SQLAlchemy` 2.0 | Persistent storage (`questions`, `similarity_pairs`, `exams`, `exam_questions`) |
| **Frontend & Charts** | `Streamlit` (Multi-page), `Plotly` | Interactive dashboard, duplicate review cards, exam builder, live swap & download |
| **Export** | `python-docx`, `fpdf2` | Print-ready Student Copy and Instructor Answer Key exports (`.docx` & `.pdf`) |
| **Testing** | `pytest` | Offline-safe unit & integration suite with mocked Gemini calls and isolated `tmp_path` DBs |

---

## Key Features

- **Cache-Aware Ingestion & Hashing:** Uploads `.csv` / `.xlsx` banks, normalizes whitespace, filters exact duplicates via deterministic SHA-256 hashes, and skips already-cached DB rows.
- **Semantic Duplicate Detection & Side-by-Side Review:** Detects paraphrased duplicates using `all-MiniLM-L6-v2` cosine similarity with a dynamic threshold slider, bank re-scan button, and one-click **Keep A / Keep B / Ignore** resolution.
- **Hybrid Teacher–Student + Offline Bloom Fallback Classification:** Combines local `LogisticRegression` (embeddings + `spaCy` Bloom verb features, routing locally when max probability $\ge 0.75$), batched Gemini Flash Structured JSON Output (supporting syllabus Enum constraints), and a deterministic **Offline Bloom's Taxonomy Fallback Classifier** (`OfflineFallbackClassifier`) so the pipeline categorizes 100% of questions even without internet or an active API key.
- **Built-in 2,040-Question AI & Data Science Library:** Ships with 7 categorized university question banks (`data/raw/question_banks/`) spanning **Machine Learning (300)**, **Deep Learning (300)**, **Data Analysis (285)**, **Data Mining (285)**, **NLP (290)**, **Computer Vision (285)**, and **Generative AI (295)** across 42 syllabus subtopics (plus the 70-question uncategorized CS/Python demo bank).
- **Topic Clustering & Gap Detection:** Runs dynamic PCA + K-Means guided by Silhouette Score and flags weakly covered syllabus topics (`< 10%` bank share or `> 1.0 SD` below mean count).
- **PuLP ILP Smart Exam Generator:**
  - Converts difficulty ratios to exact integer targets using the **Largest Remainder Method**.
  - Enforces exact difficulty counts, optional question-type quotas, topic coverage, and semantic mutual exclusion ($x_i + x_j \le 1$).
  - Minimizes $\sum (\text{usage\_count}_i \cdot x_i)$ to prioritize fresh questions.
  - **Infeasibility Diagnostics:** Never crashes on impossible constraints—returns exact per-constraint deficits and a 1-click **Apply Suggested Feasible Constraints** button.
  - **1-Click Swap & Atomic Approval:** Swaps individual questions for non-similar matching alternatives, logs approved exams, increments `usage_count += 1`, and exports **Student Copy** & **Answer Key** in both **PDF** and **DOCX**.
- **AI Insights & Gap Question Drafting (FR-09):** Generates an executive bank health report (with offline fallback) and drafts candidate questions targeting underrepresented topics for instructor review before insertion.

---

## Project Folder Structure

```text
Smart Question Bank Analysis Application/
├── app/
│   ├── streamlit_app.py                # Home, CSV/Excel upload, sample loader & pipeline runner
│   ├── ui_helpers.py                   # Shared sidebar status & layout helpers (zero SQL/ML/API)
│   └── pages/
│       ├── 1_Analytics_Dashboard.py    # KPIs, Plotly charts, manual verification & FR-09 AI tools
│       ├── 2_Duplicates_Review.py      # Dynamic threshold slider & side-by-side duplicate resolution
│       └── 3_Smart_Exam_Generator.py   # ILP constraint builder, swap, approval & PDF/DOCX export
├── config/
│   └── settings.py                     # Centralized .env settings (models, thresholds, DB URL)
├── data/
│   ├── raw/
│   │   ├── sample_questions.csv        # 70-question CS/Python uncategorized demo bank
│   │   └── question_banks/             # 7 categorized AI & Data Science banks (2,040 Qs total)
│   │       ├── machine_learning_bank.csv   # 300 Qs (6 subtopics)
│   │       ├── deep_learning_bank.csv      # 300 Qs (6 subtopics)
│   │       ├── data_analysis_bank.csv      # 285 Qs (6 subtopics)
│   │       ├── data_mining_bank.csv        # 285 Qs (6 subtopics)
│   │       ├── nlp_bank.csv                # 290 Qs (6 subtopics)
│   │       ├── computer_vision_bank.csv    # 285 Qs (6 subtopics)
│   │       └── genai_bank.csv              # 295 Qs (6 subtopics)
│   └── processed/                      # SQLite database (gitignored)
├── models/                             # Cached .npz embeddings & .joblib local classifier (gitignored)
├── notebooks/
│   ├── 01_data_exploration.ipynb       # Dataset EDA, length stats, usage & Bloom verb signals
│   ├── 02_embeddings_and_similarity_eval.ipynb  # TF-IDF vs. Sentence Transformers quantitative benchmark
│   └── 03_classification_and_clustering_eval.ipynb # Local ML CV, K-Means Silhouette & PuLP ILP timing
├── src/
│   ├── schemas.py                      # Pydantic v2 contracts (BatchAnalysisResponse, ExamConstraints)
│   ├── database.py                     # SQLAlchemy 2.0 ORM models, session manager, CRUD & SHA-256 hash
│   ├── data_processing.py              # CSV/Excel validation, normalization & cache-aware ingestion
│   ├── embeddings.py                   # Lazy-loaded EmbeddingManager with ID-indexed .npz cache
│   ├── similarity.py                   # Upper-triangle cosine similarity & duplicate pair management
│   ├── llm_classifier.py               # Batched google-genai classifier, retries & FR-09 helpers
│   ├── difficulty_classifier.py        # Local Scikit-learn + spaCy Bloom classifier (>= 0.75 routing)
│   ├── clustering.py                   # PCA + K-Means Silhouette selector & weak-topic gap detector
│   ├── pipeline.py                     # Unified Stages 1-5 QuestionBankPipeline orchestrator
│   ├── analytics.py                    # KPIs, distributions, Topic x Difficulty matrix & usage stats
│   ├── exam_generator.py               # PuLP ILP SmartExamGenerator, diagnostics, swap & approval
│   └── exporter.py                     # In-memory DOCX (python-docx) & PDF (fpdf2) exam exporters
├── tests/
│   ├── test_similarity.py              # Phase 1 ingestion, caching & semantic similarity tests
│   ├── test_classification.py          # Phase 2 mocked Gemini, local ML, clustering & pipeline tests
│   └── test_exam_generator.py          # Phase 3-4 ILP constraints, exclusion, swap, analytics & export tests
├── .env.example
├── pyproject.toml
├── requirements.txt
└── README.md
```

---

## Local Setup & Running Instructions

### 1. Create & Activate an Environment (Python 3.10+)
```bash
# Using venv
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS / Linux:
source .venv/bin/activate
```
*(Conda environments with Python 3.10+ are also fully supported.)*

### 2. Install Dependencies & Editable Package
```bash
pip install -r requirements.txt
pip install -e .
```

### 3. Configure Environment Variables (`.env`)
Copy `.env.example` to `.env` and set your Google AI Studio API key (`AIza...`):
```bash
cp .env.example .env
```
Edit `.env`:
```env
GEMINI_API_KEY=your_google_ai_studio_api_key_here
GEMINI_MODEL=gemini-2.5-flash
EMBEDDING_MODEL=all-MiniLM-L6-v2
DATABASE_URL=sqlite:///data/processed/question_bank.db
EMBEDDINGS_CACHE_PATH=models/embeddings_cache.npz
SIMILARITY_THRESHOLD=0.82
BATCH_SIZE=30
```
> **Offline Mode:** Every local feature (ingestion, embeddings, similarity review, local ML classifier, K-Means clustering, analytics, ILP exam generation, and PDF/DOCX export) runs fully offline even without a Gemini API key.

### 4. Launch the Streamlit Application
```bash
streamlit run app/streamlit_app.py
```

### 5. Run the Automated Test Suite (100% Offline-Safe)
```bash
pytest tests/ -v
```

---

## Empirical Evaluation Summary

All three evaluation notebooks in `notebooks/` execute **100% offline** on `data/raw/sample_questions.csv` (70 Computer Science & Python questions, 70 unique SHA-256 hashes, 10 deliberate paraphrased duplicate pairs, and 1 underrepresented topic).

### 1. Semantic Embeddings vs. TF-IDF (`notebooks/02_embeddings_and_similarity_eval.ipynb`)
Evaluated over all **2,415** unique question pairs (10 paraphrased duplicates vs. 2,405 distinct pairs):

| Method | Mean Sim (Paraphrases) | Mean Sim (Non-Duplicates) | Separation Margin (`MinPos - MaxNeg`) | ROC-AUC | PR-AUC | F1 @ `0.75` | Precision @ `0.82` |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **TF-IDF (1–2 grams)** | `0.2453` | `0.0099` | `-0.2831` | `0.9888` | `0.6338` | `0.0000` | `0.0000` |
| **SentenceTransformer (`all-MiniLM-L6-v2`)** | **`0.8410`** | `0.1555` | **`+0.0364`** | **`1.0000`** | **`1.0000`** | **`1.0000`** (`10/10` TP, `0` FP) | **`1.0000`** (`6/6` TP, `0` FP) |

### 2. Local Difficulty Classifier & Gap Analysis (`notebooks/03_classification_and_clustering_eval.ipynb`)
- **5-Fold Stratified Cross-Validation (`LocalDifficultyClassifier` — embeddings + `spaCy` Bloom verb features):**
  - Overall CV Accuracy: **`80.0%`** (`0.8000`) | Macro F1: **`78.4%`** (`0.7843`)
  - **Confidence-Routed Predictions ($\ge 0.75$):** Covers **`70.0%`** (49/70) of questions locally offline at **`91.8%` (`0.9184`) accuracy**, routing the remaining 30% uncertain edge cases to Gemini Flash.
- **PCA + K-Means Clustering & Gap Detection:**
  - Automatically selected optimal **$K = 6$** (Silhouette Score = `0.1063`, 20 PCA components).
  - Weak-topic detector accurately flagged **`Cybersecurity & Cryptography`** (`3/70 = 4.3%`, triggering both `< 10%` share and `> 1.0 SD` below mean).

### 3. PuLP ILP Smart Exam Generator Benchmark (`notebooks/03_classification_and_clustering_eval.ipynb`)

| Exam Size | Feasible | Solve Time (ms) | Target vs. Actual (`E / M / H`) | Similar-Pair Collisions | ILP Avg `usage_count` | Random Baseline Avg `usage_count` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **10** | Yes | `64.6 ms` | `3 / 5 / 2` (Exact) | **`0`** | **`0.20`** | `1.84` |
| **15** | Yes | `49.1 ms` | `5 / 7 / 3` (Exact) | **`0`** | **`0.27`** | `1.84` |
| **20** | Yes | `47.0 ms` | `6 / 10 / 4` (Exact) | **`0`** | **`0.35`** | `1.83` |

- All solves completed in **< 65 ms** (over 30× faster than the 2-second non-functional requirement) while reducing average question reuse by **> 80%** compared to random selection.
