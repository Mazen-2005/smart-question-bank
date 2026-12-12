"""Analytics Dashboard, Manual Label Verification, Local Classifier Retraining & AI Insights."""

from __future__ import annotations

import sys
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import PROJECT_ROOT

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_helpers import render_sidebar_status
from src.analytics import (
    get_difficulty_distribution,
    get_full_analytics_summary,
    get_question_type_distribution,
    get_questions_dataframe,
    get_topic_difficulty_matrix,
    get_topic_distribution,
    get_usage_frequency_stats,
    update_verified_questions,
)
from src.difficulty_classifier import train_local_classifier_from_db
from src.llm_classifier import generate_bank_insights, generate_gap_questions
from src.pipeline import insert_generated_questions
from src.schemas import BloomLevel, DifficultyLevel, QuestionType

st.set_page_config(
    page_title="Analytics Dashboard | Smart Question Bank",
    page_icon="📊",
    layout="wide",
)

kpis = render_sidebar_status()

st.title("Analytics Dashboard & Manual Verification")
st.caption(
    "Audit difficulty balance, topic coverage gaps, question reuse frequency, "
    "manually verify labels to train the local classifier, and generate AI insights."
)

# ---------------------------------------------------------------------------
# KPI Cards
# ---------------------------------------------------------------------------
c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Total Active Questions", kpis["total_questions"])
c2.metric("Topics Count", kpis["total_topics"])
c3.metric("Pending Duplicates", kpis["potential_duplicates"])
c4.metric("Average Usage", f"{kpis['average_usage']:.2f}")
c5.metric("Verified Questions", kpis["verified_questions"])

if kpis["total_questions"] == 0:
    st.info(
        "Your question bank is currently empty. Go to the **Home** page to upload a "
        "CSV/Excel file or load the sample dataset."
    )
    st.stop()

st.divider()

# ---------------------------------------------------------------------------
# Interactive Plotly Visualizations
# ---------------------------------------------------------------------------
st.subheader("Question Bank Health & Distributions")

diff_df = get_difficulty_distribution()
topic_df = get_topic_distribution()
matrix_df = get_topic_difficulty_matrix()
type_df = get_question_type_distribution()
usage_stats = get_usage_frequency_stats(top_n=10)

row1_col1, row1_col2 = st.columns(2, gap="large")

with row1_col1:
    st.markdown("**Difficulty Distribution**")
    diff_colors = {
        "Easy": "#2E7D32",
        "Medium": "#F9A825",
        "Hard": "#C62828",
        "Unclassified": "#9E9E9E",
    }
    fig_diff = px.pie(
        diff_df,
        names="difficulty",
        values="count",
        hole=0.45,
        color="difficulty",
        color_discrete_map=diff_colors,
    )
    fig_diff.update_traces(textposition="inside", textinfo="percent+label")
    fig_diff.update_layout(margin=dict(t=20, b=20, l=10, r=10), height=340)
    st.plotly_chart(fig_diff, use_container_width=True)

with row1_col2:
    st.markdown("**Topic Distribution (Weakly Covered Topics Highlighted)**")
    if not topic_df.empty:
        topic_plot_df = topic_df.copy()
        topic_plot_df["coverage_status"] = topic_plot_df["is_weak"].map(
            {True: "Weak Coverage (<10% or >1 SD below mean)", False: "Adequate Coverage"}
        )
        fig_topic = px.bar(
            topic_plot_df.sort_values("count", ascending=True),
            x="count",
            y="topic",
            orientation="h",
            color="coverage_status",
            color_discrete_map={
                "Weak Coverage (<10% or >1 SD below mean)": "#D32F2F",
                "Adequate Coverage": "#1976D2",
            },
            hover_data=["percentage", "weak_reasons"],
        )
        fig_topic.update_layout(
            margin=dict(t=20, b=20, l=10, r=10),
            height=340,
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            xaxis_title="Question Count",
            yaxis_title="",
        )
        st.plotly_chart(fig_topic, use_container_width=True)

row2_col1, row2_col2 = st.columns([1.25, 1], gap="large")

with row2_col1:
    st.markdown("**Topic × Difficulty Heatmap**")
    if not matrix_df.empty:
        fig_heat = px.imshow(
            matrix_df,
            text_auto=True,
            aspect="auto",
            color_continuous_scale="YlGnBu",
            labels=dict(x="Difficulty", y="Topic", color="Count"),
        )
        fig_heat.update_layout(margin=dict(t=20, b=20, l=10, r=10), height=360)
        st.plotly_chart(fig_heat, use_container_width=True)

with row2_col2:
    st.markdown("**Question Type Breakdown**")
    if not type_df.empty:
        fig_type = px.bar(
            type_df,
            x="question_type",
            y="count",
            text="count",
            color="question_type",
            hover_data=["percentage"],
        )
        fig_type.update_layout(
            showlegend=False,
            margin=dict(t=20, b=20, l=10, r=10),
            height=360,
            xaxis_title="Question Type",
            yaxis_title="Count",
        )
        st.plotly_chart(fig_type, use_container_width=True)

st.markdown("**Usage Frequency Distribution**")
hist_col, top_col = st.columns([1.3, 1], gap="large")
with hist_col:
    hist_df = usage_stats["histogram_df"]
    if not hist_df.empty:
        fig_usage = px.bar(
            hist_df,
            x="usage_count",
            y="question_count",
            text="question_count",
            labels={"usage_count": "Times Used in Exams", "question_count": "Questions"},
            color_discrete_sequence=["#5C6BC0"],
        )
        fig_usage.update_layout(margin=dict(t=20, b=20, l=10, r=10), height=280)
        st.plotly_chart(fig_usage, use_container_width=True)
    st.caption(
        f"Never used: **{usage_stats['never_used_count']}** | "
        f"Min: **{usage_stats['min_usage']}** | "
        f"Median: **{usage_stats['median_usage']}** | "
        f"Max: **{usage_stats['max_usage']}**"
    )

with top_col:
    st.markdown("**Most Frequently Used Questions**")
    most_used_df = pd.DataFrame(usage_stats["most_used_questions"])
    if not most_used_df.empty:
        st.dataframe(
            most_used_df[["id", "question_text", "topic", "usage_count"]],
            use_container_width=True,
            hide_index=True,
            height=280,
        )

st.divider()

# ---------------------------------------------------------------------------
# Editable Question Bank Table & Local Classifier Retraining
# ---------------------------------------------------------------------------
st.subheader("Manual Verification & Local Classifier Training")
st.caption(
    "Edit `topic`, `difficulty`, `bloom_level`, or `question_type` inline below. "
    "Saving edits marks modified records as `is_verified = True` to improve the local Scikit-learn classifier."
)

all_q_df = get_questions_dataframe(include_duplicates=False)

f_col1, f_col2 = st.columns(2)
topic_options = ["All"] + sorted([t for t in all_q_df["topic"].unique() if t])
diff_options = ["All"] + [d.value for d in DifficultyLevel] + ["(Unclassified)"]

selected_topic_filter = f_col1.selectbox("Filter by Topic", topic_options)
selected_diff_filter = f_col2.selectbox("Filter by Difficulty", diff_options)

filtered_df = all_q_df.copy()
if selected_topic_filter != "All":
    filtered_df = filtered_df[filtered_df["topic"] == selected_topic_filter]
if selected_diff_filter == "(Unclassified)":
    filtered_df = filtered_df[filtered_df["difficulty"] == ""]
elif selected_diff_filter != "All":
    filtered_df = filtered_df[filtered_df["difficulty"] == selected_diff_filter]

display_cols = [
    "id",
    "question_text",
    "topic",
    "difficulty",
    "bloom_level",
    "question_type",
    "usage_count",
    "cluster_id",
    "is_verified",
]
editable_source = filtered_df[display_cols].reset_index(drop=True)

edited_df = st.data_editor(
    editable_source,
    use_container_width=True,
    hide_index=True,
    num_rows="fixed",
    disabled=["id", "question_text", "usage_count", "cluster_id", "is_verified"],
    column_config={
        "id": st.column_config.NumberColumn("ID", width="small"),
        "question_text": st.column_config.TextColumn("Question", width="large"),
        "topic": st.column_config.TextColumn("Topic", width="medium"),
        "difficulty": st.column_config.SelectboxColumn(
            "Difficulty",
            options=["", *[d.value for d in DifficultyLevel]],
            width="small",
        ),
        "bloom_level": st.column_config.SelectboxColumn(
            "Bloom Level",
            options=["", *[b.value for b in BloomLevel]],
            width="small",
        ),
        "question_type": st.column_config.SelectboxColumn(
            "Type",
            options=["", *[qt.value for qt in QuestionType]],
            width="small",
        ),
        "usage_count": st.column_config.NumberColumn("Usage", width="small"),
        "cluster_id": st.column_config.NumberColumn("Cluster", width="small"),
        "is_verified": st.column_config.CheckboxColumn("Verified", width="small"),
    },
    key="question_bank_editor",
)

edit_btn_col1, edit_btn_col2, edit_btn_col3 = st.columns([1, 1, 1])

if edit_btn_col1.button("Save Manual Edits", type="primary", use_container_width=True):
    editable_fields = ["topic", "difficulty", "bloom_level", "question_type"]
    updates: List[Dict[str, Any]] = []
    for idx in range(len(editable_source)):
        orig_row = editable_source.iloc[idx]
        new_row = edited_df.iloc[idx]
        diff_fields: Dict[str, Any] = {}
        for col in editable_fields:
            orig_val = "" if pd.isna(orig_row[col]) else str(orig_row[col]).strip()
            new_val = "" if pd.isna(new_row[col]) else str(new_row[col]).strip()
            if orig_val != new_val:
                diff_fields[col] = new_val if new_val else None
        if diff_fields:
            diff_fields["id"] = int(orig_row["id"])
            updates.append(diff_fields)

    if updates:
        saved = update_verified_questions(updates)
        st.success(f"Saved {saved} manually verified question(s).")
        st.rerun()
    else:
        st.info("No edits detected.")

train_verified_only = edit_btn_col3.checkbox(
    "Train on verified rows only",
    value=True,
    help="Uncheck to train the local classifier on all difficulty-labeled questions in the bank.",
)
if edit_btn_col2.button(
    "Retrain Local Difficulty Classifier", use_container_width=True
):
    with st.spinner("Training local Scikit-learn classifier..."):
        train_res = train_local_classifier_from_db(verified_only=train_verified_only)
    if train_res.get("trained"):
        st.success(
            f"Classifier trained on {train_res['n_samples']} questions "
            f"(accuracy: {train_res['train_accuracy'] * 100:.1f}%, "
            f"classes: {train_res['class_counts']})."
        )
    else:
        st.warning(train_res.get("reason", "Could not train local classifier."))

st.divider()

# ---------------------------------------------------------------------------
# FR-09: AI Insights & Gap Question Generator
# ---------------------------------------------------------------------------
st.subheader("AI Insights & Gap Question Generator")

insights_col, gap_col = st.columns([1, 1.1], gap="large")

with insights_col:
    st.markdown("**Executive Bank Health Report**")
    if st.button("Generate AI Insights", type="primary", use_container_width=True):
        with st.spinner("Analyzing question bank summary..."):
            summary = get_full_analytics_summary()
            report = generate_bank_insights(summary, summary.get("weak_topics", []))
            st.session_state["ai_insights_report"] = report

    if "ai_insights_report" in st.session_state:
        st.markdown(st.session_state["ai_insights_report"])
    else:
        st.caption(
            "Click **Generate AI Insights** to produce a concise executive summary "
            "and actionable curriculum recommendations (works offline via fallback if API key is unset)."
        )

with gap_col:
    st.markdown("**Draft Questions for Weakly Covered Topics**")
    weak_topic_names = (
        topic_df[topic_df["is_weak"]]["topic"].tolist() if not topic_df.empty else []
    )
    all_topic_names = (
        [t for t in topic_df["topic"].tolist() if t != "Unclassified"]
        if not topic_df.empty
        else []
    )
    dropdown_topics = weak_topic_names or all_topic_names or ["General Computer Science"]

    target_topic = st.selectbox(
        "Target Weak Topic",
        options=dropdown_topics,
        help="Automatically populated with weakly covered topics when detected.",
    )
    num_to_draft = st.slider("Number of Questions to Draft", min_value=3, max_value=5, value=3)

    if st.button("Draft Gap Questions", use_container_width=True):
        existing_examples = (
            all_q_df[all_q_df["topic"] == target_topic]["question_text"].tolist()[:8]
            if not all_q_df.empty
            else []
        )
        with st.spinner(f"Drafting {num_to_draft} questions for '{target_topic}'..."):
            drafted = generate_gap_questions(
                target_topic,
                count=num_to_draft,
                existing_examples=existing_examples,
            )
        if drafted:
            st.session_state["drafted_gap_questions"] = drafted
            st.success(f"Drafted {len(drafted)} candidate question(s) for review.")
        else:
            st.warning(
                "No questions were drafted. Ensure `GEMINI_API_KEY` is configured in `.env`."
            )

    drafted_list = st.session_state.get("drafted_gap_questions", [])
    if drafted_list:
        selected_indices: List[int] = []
        for idx, item in enumerate(drafted_list):
            with st.container(border=True):
                keep = st.checkbox(
                    f"Select Draft #{idx + 1} [{item.get('difficulty', '')} | "
                    f"{item.get('question_type', '')} | {item.get('bloom_level', '')}]",
                    value=True,
                    key=f"draft_select_{idx}",
                )
                st.markdown(f"**Q:** {item.get('question_text', '')}")
                st.caption(f"**Answer Key:** {item.get('answer_key', '')}")
                if keep:
                    selected_indices.append(idx)

        if st.button(
            "Add Selected to Bank",
            type="primary",
            disabled=not selected_indices,
            use_container_width=True,
        ):
            chosen = [drafted_list[i] for i in selected_indices]
            insert_res = insert_generated_questions(chosen)
            st.session_state.pop("drafted_gap_questions", None)
            st.success(
                f"Inserted {insert_res['added_count']} new question(s) into the bank "
                f"(skipped {insert_res['skipped_duplicates']} exact duplicate(s))."
            )
            st.rerun()
