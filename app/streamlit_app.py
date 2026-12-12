"""Home & Question Bank Ingestion page for the Smart Question Bank Analyzer."""

from __future__ import annotations

import io
import sys
from pathlib import Path
from typing import List, Optional

import pandas as pd
import streamlit as st

from config.settings import PROJECT_ROOT, SIMILARITY_THRESHOLD

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_helpers import render_sidebar_status
from src.database import init_db
from src.llm_classifier import is_gemini_configured
from src.pipeline import PipelineResult, QuestionBankPipeline

SAMPLE_DATASET_PATH: Path = PROJECT_ROOT / "data" / "raw" / "sample_questions.csv"

st.set_page_config(
    page_title="Smart Question Bank Analyzer",
    page_icon="📚",
    layout="wide",
)

init_db()
kpis = render_sidebar_status()

st.title("Smart Question Bank Analysis Application")
st.markdown(
    "Analyze academic question banks with a **Hybrid AI Architecture** — combining "
    "local semantic embeddings, cosine duplicate detection, Gemini Flash + Scikit-learn "
    "hybrid classification, K-Means topic gap analysis, and PuLP ILP exam optimization."
)

# Top-level summary strip
m1, m2, m3, m4 = st.columns(4)
m1.metric("Active Questions in Bank", kpis["total_questions"])
m2.metric("Topics Discovered", kpis["total_topics"])
m3.metric("Pending Potential Duplicates", kpis["potential_duplicates"])
m4.metric("Verified Questions", kpis["verified_questions"])

st.divider()

# ---------------------------------------------------------------------------
# Section 1: Data Source Selection (Upload or Sample Dataset)
# ---------------------------------------------------------------------------
st.subheader("1. Upload Question Bank or Load Sample Dataset")

left_col, right_col = st.columns([2, 1], gap="large")

with left_col:
    uploaded_file = st.file_uploader(
        "Upload a `.csv` or `.xlsx` file (must contain a `question_text` column)",
        type=["csv", "xlsx"],
        help="Optional columns: question_type, topic, difficulty, usage_count, answer_key (or answer).",
    )
    if uploaded_file is not None:
        st.session_state["selected_source_mode"] = "upload"
        st.session_state["uploaded_bytes"] = uploaded_file.getvalue()
        st.session_state["uploaded_name"] = uploaded_file.name

with right_col:
    st.markdown("**Quick Demo / Testing**")
    st.caption(
        "Load the built-in 70-question Computer Science & Python sample bank "
        "(includes paraphrased duplicates and an underrepresented Cryptography topic)."
    )
    if st.button(
        "Load Sample Dataset (sample_questions.csv)",
        use_container_width=True,
        type="secondary",
    ):
        if SAMPLE_DATASET_PATH.exists():
            st.session_state["selected_source_mode"] = "sample"
            st.success("Sample dataset selected (`data/raw/sample_questions.csv`).")
        else:
            st.error(f"Sample dataset not found at `{SAMPLE_DATASET_PATH}`.")

# Preview selected dataset if available
source_mode = st.session_state.get("selected_source_mode")
if source_mode == "upload" and st.session_state.get("uploaded_bytes"):
    fname = st.session_state.get("uploaded_name", "uploaded.csv")
    st.info(f"Active source: **Uploaded file** (`{fname}`)")
    try:
        buf = io.BytesIO(st.session_state["uploaded_bytes"])
        preview_df = (
            pd.read_csv(buf)
            if fname.lower().endswith(".csv")
            else pd.read_excel(buf, engine="openpyxl")
        )
        with st.expander(f"Preview Uploaded Data ({len(preview_df)} rows)", expanded=False):
            st.dataframe(preview_df.head(10), use_container_width=True)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not preview uploaded file: {exc}")
elif source_mode == "sample" and SAMPLE_DATASET_PATH.exists():
    st.info("Active source: **Sample Dataset** (`data/raw/sample_questions.csv`)")
    sample_df = pd.read_csv(SAMPLE_DATASET_PATH)
    with st.expander(f"Preview Sample Dataset ({len(sample_df)} rows)", expanded=False):
        st.dataframe(sample_df.head(10), use_container_width=True)

st.divider()

# ---------------------------------------------------------------------------
# Section 2: Pipeline Configuration & Execution
# ---------------------------------------------------------------------------
st.subheader("2. Configure & Run Analysis Pipeline")

cfg_col1, cfg_col2 = st.columns([1.4, 1], gap="large")

with cfg_col1:
    syllabus_text = st.text_area(
        "Optional Syllabus Topics (one topic per line)",
        height=130,
        placeholder=(
            "Python Fundamentals\n"
            "Data Structures\n"
            "Algorithms & Complexity\n"
            "Object-Oriented Programming\n"
            "Databases & SQL\n"
            "Operating Systems & Concurrency\n"
            "Cybersecurity & Cryptography"
        ),
        help="When provided, Gemini LLM classification restricts assigned topics strictly to this syllabus list.",
    )

with cfg_col2:
    gemini_ready = is_gemini_configured()
    use_llm = st.toggle(
        "Use Gemini LLM Classification",
        value=gemini_ready,
        help=(
            "Uses batched Gemini Flash structured JSON calls for unclassified unique questions. "
            "Turn off to run fully offline (ingestion, embeddings, similarity, local ML, clustering)."
        ),
    )
    if use_llm and not gemini_ready:
        st.caption(
            "Note: `GEMINI_API_KEY` is not set in `.env`; LLM batches will gracefully skip "
            "while all local stages complete normally."
        )

    sim_threshold = st.slider(
        "Semantic Duplicate Threshold (Cosine Similarity)",
        min_value=0.60,
        max_value=0.98,
        value=float(SIMILARITY_THRESHOLD),
        step=0.01,
        help="Pairs with cosine similarity >= this threshold are flagged as potential duplicates.",
    )

allowed_topics: Optional[List[str]] = [
    line.strip() for line in syllabus_text.splitlines() if line.strip()
] or None

run_col1, run_col2 = st.columns([1, 1])
run_upload_btn = run_col1.button(
    "Run Analysis Pipeline",
    type="primary",
    use_container_width=True,
    disabled=source_mode not in {"upload", "sample"},
)
rerun_existing_btn = run_col2.button(
    "Re-Run Stages 2–5 on Existing Bank",
    use_container_width=True,
    disabled=kpis["total_questions"] == 0,
    help="Recompute embeddings, similarity pairs, classification, and clustering on questions already in SQLite.",
)


def _display_pipeline_summary(result: PipelineResult) -> None:
    if result.llm_errors:
        st.warning(
            "Local pipeline stages (ingestion, embeddings, similarity, clustering) completed, "
            "but **Gemini LLM classification failed** for one or more batches:"
        )
        for err in result.llm_errors:
            st.error(err)
    else:
        st.success("Analysis pipeline completed successfully!")

    s1, s2, s3, s4, s5, s6 = st.columns(6)
    s1.metric("Newly Ingested", result.ingestion.newly_added)
    s2.metric(
        "Exact Duplicates Skipped",
        result.ingestion.exact_duplicates_skipped + result.ingestion.already_in_db_skipped,
    )
    s3.metric("Semantic Pairs Flagged", result.similarity_pairs_flagged)
    s4.metric(
        "Classified (Local / LLM)",
        f"{result.classified_locally} / {result.classified_via_llm}",
    )
    s5.metric("Topics Discovered", result.topics_discovered)
    s6.metric("Optimal Clusters (K)", result.clustering.get("optimal_k", 0))

    if result.propagated_to_similar > 0:
        st.caption(
            f"Propagated metadata to {result.propagated_to_similar} pending semantic twin(s) "
            "without extra LLM token calls."
        )

    if result.weak_topics:
        weak_list = ", ".join(
            f"**{w['topic']}** ({w['count']} Qs, {w['share'] * 100:.1f}%)"
            for w in result.weak_topics
        )
        st.warning(f"Weakly covered topics detected: {weak_list}")


if run_upload_btn:
    progress_bar = st.progress(0.0)
    status_placeholder = st.empty()

    def _on_progress(step_name: str, pct: float) -> None:
        progress_bar.progress(pct)
        status_placeholder.info(f"{step_name} ({int(pct * 100)}%)")

    try:
        pipeline = QuestionBankPipeline(similarity_threshold=sim_threshold)
        if source_mode == "upload":
            buffer = io.BytesIO(st.session_state["uploaded_bytes"])
            result = pipeline.run(
                buffer,
                filename=st.session_state["uploaded_name"],
                allowed_topics=allowed_topics,
                use_llm=use_llm,
                progress_callback=_on_progress,
            )
        else:
            result = pipeline.run(
                SAMPLE_DATASET_PATH,
                allowed_topics=allowed_topics,
                use_llm=use_llm,
                progress_callback=_on_progress,
            )
        st.session_state["last_pipeline_result"] = result
        status_placeholder.empty()
        st.rerun()
    except Exception as exc:  # noqa: BLE001
        progress_bar.empty()
        status_placeholder.empty()
        st.error(f"Pipeline execution failed: {exc}")

elif rerun_existing_btn:
    progress_bar = st.progress(0.0)
    status_placeholder = st.empty()

    def _on_existing_progress(step_name: str, pct: float) -> None:
        progress_bar.progress(pct)
        status_placeholder.info(f"{step_name} ({int(pct * 100)}%)")

    try:
        pipeline = QuestionBankPipeline(similarity_threshold=sim_threshold)
        result = pipeline.run_on_existing(
            allowed_topics=allowed_topics,
            use_llm=use_llm,
            progress_callback=_on_existing_progress,
        )
        st.session_state["last_pipeline_result"] = result
        status_placeholder.empty()
        st.rerun()
    except Exception as exc:  # noqa: BLE001
        progress_bar.empty()
        status_placeholder.empty()
        st.error(f"Pipeline execution failed: {exc}")

if "last_pipeline_result" in st.session_state:
    st.divider()
    _display_pipeline_summary(st.session_state["last_pipeline_result"])
