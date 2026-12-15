"""Home & Question Bank Ingestion page for the Smart Question Bank Analyzer."""

from __future__ import annotations

import io
import sys
from typing import List, Optional

import pandas as pd
import streamlit as st

from config.settings import PROJECT_ROOT, SIMILARITY_THRESHOLD

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_helpers import render_sidebar_status
from src.data_processing import (
    list_builtin_question_banks,
    load_builtin_question_banks,
)
from src.database import init_db
from src.llm_classifier import is_gemini_configured
from src.pipeline import PipelineResult, QuestionBankPipeline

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
    "local semantic embeddings, cosine duplicate detection, Gemini Flash + Scikit-learn + "
    "Offline Bloom's Taxonomy classification, K-Means topic gap analysis, and PuLP ILP exam optimization."
)

# Top-level summary strip
m1, m2, m3, m4 = st.columns(4)
m1.metric("Active Questions in Bank", kpis["total_questions"])
m2.metric("Topics Discovered", kpis["total_topics"])
m3.metric("Pending Potential Duplicates", kpis["potential_duplicates"])
m4.metric("Verified Questions", kpis["verified_questions"])

st.divider()

# ---------------------------------------------------------------------------
# Section 1: Data Source Selection (Upload or Built-in Question Bank Library)
# ---------------------------------------------------------------------------
st.subheader("1. Upload Question Bank or Select from Built-in Library (~2,000+ Questions)")

catalog = [b for b in list_builtin_question_banks() if b["exists"]]
key_to_label = {b["key"]: f"{b['domain']} ({b['row_count']} Qs)" for b in catalog}
ai_ds_keys = [b["key"] for b in catalog if b["key"] != "cs_python_sample"]

st.session_state.setdefault("builtin_selected_keys", ["machine_learning"])

left_col, right_col = st.columns([1.15, 1.35], gap="large")

with left_col:
    st.markdown("**Option A: Upload Custom File (`.csv` / `.xlsx`)**")
    uploaded_file = st.file_uploader(
        "Upload a file containing at least a `question_text` column",
        type=["csv", "xlsx"],
        help="Optional columns: question_type, topic, difficulty, bloom_level, usage_count, answer_key (or answer).",
    )
    if uploaded_file is not None:
        st.session_state["selected_source_mode"] = "upload"
        st.session_state["uploaded_bytes"] = uploaded_file.getvalue()
        st.session_state["uploaded_name"] = uploaded_file.name

with right_col:
    st.markdown("**Option B: Built-in Categorized Question Bank Library**")
    preset_c1, preset_c2 = st.columns(2)
    if preset_c1.button(
        "Select All 7 AI/DS Banks (~2,040 Qs)",
        use_container_width=True,
    ):
        st.session_state["builtin_selected_keys"] = list(ai_ds_keys)
        st.session_state["strip_builtin_labels"] = False
        st.session_state["selected_source_mode"] = "builtin"
        st.rerun()

    if preset_c2.button(
        "Select CS & Python Demo (70 Qs)",
        use_container_width=True,
    ):
        st.session_state["builtin_selected_keys"] = ["cs_python_sample"]
        st.session_state["selected_source_mode"] = "builtin"
        st.rerun()

    chosen_keys = st.multiselect(
        "Choose one or more domain banks to load",
        options=list(key_to_label.keys()),
        format_func=lambda k: key_to_label.get(k, k),
        key="builtin_selected_keys",
    )
    strip_labels = st.checkbox(
        "Ignore pre-filled labels (test live Gemini / Offline Bloom classification)",
        value=False,
        key="strip_builtin_labels",
        help="When checked, drops pre-filled topic/difficulty/bloom_level columns so Stage 4 categorizes them automatically.",
    )
    if st.button(
        "Load Selected Built-in Bank(s)",
        use_container_width=True,
        type="secondary",
        disabled=not chosen_keys,
    ):
        st.session_state["selected_source_mode"] = "builtin"
        total_sel = sum(
            b["row_count"] for b in catalog if b["key"] in set(chosen_keys)
        )
        st.success(
            f"Selected {len(chosen_keys)} built-in bank(s) ({total_sel} questions ready for pipeline)."
        )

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
elif source_mode == "builtin" and st.session_state.get("builtin_selected_keys"):
    active_keys = st.session_state["builtin_selected_keys"]
    try:
        builtin_df = load_builtin_question_banks(
            active_keys,
            strip_labels=bool(st.session_state.get("strip_builtin_labels", False)),
        )
        bank_names = ", ".join(key_to_label.get(k, k) for k in active_keys)
        st.info(f"Active source: **Built-in Library** — {bank_names} (**{len(builtin_df)} rows**)")
        with st.expander(f"Preview Selected Bank Data ({len(builtin_df)} rows)", expanded=False):
            st.dataframe(builtin_df.head(12), use_container_width=True)
    except Exception as exc:  # noqa: BLE001
        st.error(f"Could not load selected built-in bank(s): {exc}")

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
            "Machine Learning\n"
            "Deep Learning\n"
            "Data Analysis\n"
            "Data Mining\n"
            "Natural Language Processing\n"
            "Computer Vision\n"
            "Generative AI"
        ),
        help="When provided, both Gemini LLM and the Offline Bloom Fallback restrict assigned topics strictly to this list.",
    )

with cfg_col2:
    gemini_ready = is_gemini_configured()
    use_llm = st.toggle(
        "Use Gemini LLM Classification",
        value=gemini_ready,
        help=(
            "Uses batched Gemini Flash structured JSON calls for unclassified unique questions. "
            "If turned off or if the API is unreachable, the Offline Bloom's Taxonomy Fallback "
            "automatically categorizes all questions."
        ),
    )
    if not use_llm or not gemini_ready:
        st.caption(
            "Offline Bloom's Taxonomy Fallback Classifier is active — unclassified questions "
            "will be categorized locally with zero internet dependency."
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
    disabled=source_mode not in {"upload", "builtin"},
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
            "Gemini API was unreachable for one or more batches; the **Offline Bloom's Taxonomy "
            "Fallback Classifier** automatically took over so your workflow was uninterrupted:"
        )
        for err in result.llm_errors:
            st.caption(f"API detail: {err}")
    else:
        st.success("Analysis pipeline completed successfully!")

    if result.classified_via_fallback > 0:
        st.info(
            f"Offline Bloom's Taxonomy Fallback categorized **{result.classified_via_fallback}** "
            f"unique question(s) locally (plus **{result.propagated_to_similar}** duplicate twin(s))."
        )

    s1, s2, s3, s4, s5, s6 = st.columns(6)
    s1.metric("Newly Ingested", result.ingestion.newly_added)
    s2.metric(
        "Exact Duplicates Skipped",
        result.ingestion.exact_duplicates_skipped + result.ingestion.already_in_db_skipped,
    )
    s3.metric("Semantic Pairs Flagged", result.similarity_pairs_flagged)
    s4.metric(
        "Classified (ML / LLM / Offline)",
        f"{result.classified_locally} / {result.classified_via_llm} / {result.classified_via_fallback}",
    )
    s5.metric("Topics Discovered", result.topics_discovered)
    s6.metric("Optimal Clusters (K)", result.clustering.get("optimal_k", 0))

    if result.propagated_to_similar > 0 and result.classified_via_fallback == 0:
        st.caption(
            f"Propagated metadata to {result.propagated_to_similar} pending semantic twin(s) "
            "without extra LLM token calls."
        )

    if result.weak_topics:
        weak_list = ", ".join(
            f"**{w['topic']}** ({w['count']} Qs, {w['share'] * 100:.1f}%)"
            for w in result.weak_topics[:8]
        )
        suffix = (
            f" (+{len(result.weak_topics) - 8} more)"
            if len(result.weak_topics) > 8
            else ""
        )
        st.warning(f"Weakly covered topics detected: {weak_list}{suffix}")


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
            selected_df = load_builtin_question_banks(
                st.session_state.get("builtin_selected_keys", []),
                strip_labels=bool(st.session_state.get("strip_builtin_labels", False)),
            )
            result = pipeline.run(
                selected_df,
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
