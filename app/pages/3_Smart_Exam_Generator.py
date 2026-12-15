"""Smart Exam Generator page: ILP Constraint Builder, Live Swap, Approval & PDF/DOCX Export."""

from __future__ import annotations

import sys
from collections import Counter
from typing import Any, Dict, List, Optional

import pandas as pd
import plotly.express as px
import streamlit as st

from config.settings import PROJECT_ROOT

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_helpers import render_sidebar_status
from src.analytics import get_approved_exams_summary, get_topic_distribution
from src.exam_generator import SmartExamGenerator, question_to_dict
from src.exporter import export_to_docx, export_to_pdf
from src.schemas import DifficultyLevel, ExamConstraints, QuestionType

st.set_page_config(
    page_title="Smart Exam Generator | Smart Question Bank",
    page_icon="📝",
    layout="wide",
)

kpis = render_sidebar_status()

st.title("Smart Exam Generator (ILP Optimizer)")
st.caption(
    "Generate balanced, non-overlapping exams via PuLP Integer Linear Programming, "
    "swap individual questions in one click, and export Student Copies & Answer Keys."
)

if kpis["total_questions"] == 0:
    st.info(
        "No questions found in the database. Upload and analyze a dataset on the **Home** page first."
    )
    st.stop()

# Fetch available topics from analytics
topic_df = get_topic_distribution()
available_topics = (
    [t for t in topic_df["topic"].tolist() if t != "Unclassified"]
    if not topic_df.empty
    else []
)

# Initialize session defaults for constraints (allows 1-click Apply Suggested Constraints)
st.session_state.setdefault("exam_total_q", min(10, max(1, kpis["total_questions"])))
st.session_state.setdefault("exam_easy_pct", 30)
st.session_state.setdefault("exam_med_pct", 50)
st.session_state.setdefault("exam_hard_pct", 20)
st.session_state.setdefault("exam_topics", [])
st.session_state.setdefault("exam_use_types", False)
st.session_state.setdefault("exam_type_counts", {qt.value: 0 for qt in QuestionType})

# Apply pending suggestion if clicked on previous rerun
if "pending_suggestion" in st.session_state:
    sug = st.session_state.pop("pending_suggestion")
    st.session_state["exam_total_q"] = int(sug["total_questions"])
    sug_ratios = sug.get("difficulty_ratios", {})
    e_pct = int(round(sug_ratios.get("Easy", 0.0) * 100))
    m_pct = int(round(sug_ratios.get("Medium", 0.0) * 100))
    h_pct = max(0, 100 - e_pct - m_pct)
    st.session_state["exam_easy_pct"] = e_pct
    st.session_state["exam_med_pct"] = m_pct
    st.session_state["exam_hard_pct"] = h_pct
    if sug.get("topics") is not None:
        st.session_state["exam_topics"] = [
            t for t in sug["topics"] if t in available_topics
        ]
    if sug.get("question_types"):
        st.session_state["exam_use_types"] = True
        st.session_state["exam_type_counts"] = {
            qt.value: int(sug["question_types"].get(qt.value, 0))
            for qt in QuestionType
        }
        for qt in QuestionType:
            st.session_state[f"qt_input_{qt.value}"] = int(
                sug["question_types"].get(qt.value, 0)
            )
    else:
        st.session_state["exam_use_types"] = False

# ---------------------------------------------------------------------------
# Section 1: Constraint Builder
# ---------------------------------------------------------------------------
st.subheader("1. Define Exam Constraints")

col_left, col_right = st.columns([1.2, 1], gap="large")

with col_left:
    exam_title = st.text_input("Exam Title", value="Computer Science Midterm Exam")
    total_questions = st.number_input(
        "Total Questions",
        min_value=1,
        max_value=max(1, kpis["total_questions"]),
        key="exam_total_q",
        step=1,
    )
    selected_topics = st.multiselect(
        "Topics (leave blank to include all topics)",
        options=available_topics,
        key="exam_topics",
    )

    st.markdown("**Difficulty Ratios (must sum to 100%)**")
    d1, d2, d3 = st.columns(3)
    easy_pct = d1.slider("Easy (%)", 0, 100, step=1, key="exam_easy_pct")
    med_pct = d2.slider("Medium (%)", 0, 100, step=1, key="exam_med_pct")
    hard_pct = d3.slider("Hard (%)", 0, 100, step=1, key="exam_hard_pct")

    ratio_sum = easy_pct + med_pct + hard_pct
    if ratio_sum != 100:
        st.error(f"Difficulty ratios currently sum to **{ratio_sum}%** (must equal 100%).")
    else:
        st.success("Difficulty ratios sum to **100%**.")

with col_right:
    sim_excl = st.slider(
        "Similarity Exclusion Threshold",
        min_value=0.60,
        max_value=0.98,
        value=0.80,
        step=0.01,
        help="Prevents selecting any two questions with cosine similarity >= this threshold.",
    )

    use_max_usage = st.checkbox("Limit Maximum Question Usage Count", value=False)
    max_usage_count: Optional[int] = None
    if use_max_usage:
        max_usage_count = int(
            st.number_input("Max Usage Count Allowed", min_value=0, value=3, step=1)
        )

    use_type_constraints = st.checkbox(
        "Specify Exact Counts per Question Type",
        key="exam_use_types",
    )
    question_types_dict: Optional[Dict[QuestionType, int]] = None
    types_valid = True
    if use_type_constraints:
        t_cols = st.columns(2)
        type_counts: Dict[QuestionType, int] = {}
        saved_tc = st.session_state.get("exam_type_counts", {})
        for idx, qt in enumerate(QuestionType):
            val = t_cols[idx % 2].number_input(
                qt.value,
                min_value=0,
                max_value=int(total_questions),
                value=int(saved_tc.get(qt.value, 0)),
                step=1,
                key=f"qt_input_{qt.value}",
            )
            if val > 0:
                type_counts[qt] = int(val)

        typed_sum = sum(type_counts.values())
        if typed_sum != int(total_questions):
            types_valid = False
            st.warning(
                f"Question type counts sum to **{typed_sum}**, which must equal "
                f"Total Questions (**{int(total_questions)}**)."
            )
        else:
            question_types_dict = type_counts

generate_clicked = st.button(
    "Generate Balanced Exam",
    type="primary",
    use_container_width=True,
    disabled=(ratio_sum != 100) or (not types_valid),
)

if generate_clicked:
    ratios = {
        DifficultyLevel.EASY: easy_pct / 100.0,
        DifficultyLevel.MEDIUM: med_pct / 100.0,
        DifficultyLevel.HARD: hard_pct / 100.0,
    }
    constraints = ExamConstraints(
        total_questions=int(total_questions),
        topics=selected_topics or None,
        difficulty_ratios=ratios,
        question_types=question_types_dict,
        similarity_exclusion_threshold=float(sim_excl),
        max_usage_count=max_usage_count,
    )

    generator = SmartExamGenerator()
    with st.spinner("Solving Integer Linear Program via PuLP CBC..."):
        result = generator.generate_exam(constraints)

    st.session_state["last_constraints"] = constraints.model_dump(mode="json")
    st.session_state["last_exam_title"] = exam_title.strip() or "Untitled Exam"

    if result.feasible:
        st.session_state["draft_exam"] = [
            question_to_dict(q) for q in result.selected_questions
        ]
        st.session_state["draft_warnings"] = result.warnings
        st.session_state.pop("infeasibility_report", None)
        st.session_state.pop("approved_exam_info", None)
    else:
        st.session_state.pop("draft_exam", None)
        st.session_state["infeasibility_report"] = result.diagnostics

# ---------------------------------------------------------------------------
# Infeasibility Diagnostics Panel (FR-07)
# ---------------------------------------------------------------------------
if "infeasibility_report" in st.session_state and st.session_state["infeasibility_report"]:
    diag = st.session_state["infeasibility_report"]
    st.divider()
    st.error("The requested constraints cannot be satisfied with the current question bank.")

    st.markdown("**Deficit Diagnostics:**")
    for msg in diag.get("messages", []):
        st.markdown(f"- {msg}")

    pool = diag.get("available_pool", {})
    with st.expander("Inspect Eligible Candidate Pool", expanded=False):
        st.json(pool)

    suggested = diag.get("suggested_constraints")
    if suggested:
        st.info(
            f"**Closest Feasible Suggestion:** {suggested['total_questions']} total questions — "
            f"Difficulty breakdown: `{suggested.get('difficulty_counts', {})}`"
        )
        if st.button(
            "Apply Suggested Feasible Constraints",
            type="primary",
            use_container_width=True,
        ):
            st.session_state["pending_suggestion"] = suggested
            st.session_state.pop("infeasibility_report", None)
            st.rerun()

# ---------------------------------------------------------------------------
# Section 2: Live Draft Preview, Balance Charts, Swap & Approve (FR-08)
# ---------------------------------------------------------------------------
draft_questions: List[Dict[str, Any]] = st.session_state.get("draft_exam", [])

if draft_questions:
    st.divider()
    st.subheader(
        f"2. Exam Draft Preview — {st.session_state.get('last_exam_title', 'Untitled Exam')}"
    )

    for warn in st.session_state.get("draft_warnings", []):
        st.warning(warn)

    # Live Balance Summary
    total_draft = len(draft_questions)
    total_usage = sum(int(q["usage_count"]) for q in draft_questions)
    avg_usage = total_usage / total_draft if total_draft else 0.0
    diff_counter = Counter(q["difficulty"] for q in draft_questions)
    topic_counter = Counter(q["topic"] for q in draft_questions)

    b1, b2, b3, b4 = st.columns(4)
    b1.metric("Selected Questions", total_draft)
    b2.metric("Topics Covered", len(topic_counter))
    b3.metric("Total Usage Score", total_usage)
    b4.metric("Avg Question Usage", f"{avg_usage:.2f}")

    chart_c1, chart_c2 = st.columns(2)
    with chart_c1:
        diff_chart_df = pd.DataFrame(
            [{"Difficulty": k, "Count": v} for k, v in diff_counter.items()]
        )
        fig_d = px.bar(
            diff_chart_df,
            x="Difficulty",
            y="Count",
            text="Count",
            color="Difficulty",
            title="Draft Difficulty Balance",
        )
        fig_d.update_layout(showlegend=False, height=250, margin=dict(t=40, b=10, l=10, r=10))
        st.plotly_chart(fig_d, use_container_width=True)

    with chart_c2:
        topic_chart_df = pd.DataFrame(
            [{"Topic": k, "Count": v} for k, v in topic_counter.items()]
        )
        fig_t = px.bar(
            topic_chart_df,
            x="Count",
            y="Topic",
            orientation="h",
            text="Count",
            title="Draft Topic Balance",
        )
        fig_t.update_layout(showlegend=False, height=250, margin=dict(t=40, b=10, l=10, r=10))
        st.plotly_chart(fig_t, use_container_width=True)

    # Question List with 1-Click Swap
    st.markdown("### Selected Questions (Click **Swap** for an Equivalent Alternative)")
    saved_constraints = ExamConstraints.model_validate(
        st.session_state["last_constraints"]
    )
    current_ids = [int(q["id"]) for q in draft_questions]

    for idx, q in enumerate(draft_questions):
        with st.container(border=True):
            q_col, swap_col = st.columns([5, 1])
            with q_col:
                st.markdown(f"**{idx + 1}. {q['question_text']}**")
                st.caption(
                    f"ID #{q['id']} | Topic: **{q['topic']}** | "
                    f"Difficulty: **{q['difficulty']}** | "
                    f"Type: **{q['question_type'] or 'N/A'}** | "
                    f"Bloom: **{q['bloom_level'] or 'N/A'}** | "
                    f"Usage Count: **{q['usage_count']}**"
                )
            with swap_col:
                st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
                if st.button("Swap", key=f"swap_q_{q['id']}_{idx}", use_container_width=True):
                    generator = SmartExamGenerator()
                    replacement = generator.swap_question(
                        current_exam_ids=current_ids,
                        question_id_to_replace=int(q["id"]),
                        constraints=saved_constraints,
                    )
                    if replacement is not None:
                        st.session_state["draft_exam"][idx] = question_to_dict(replacement)
                        st.session_state.pop("approved_exam_info", None)
                        st.rerun()
                    else:
                        st.warning(
                            f"No equivalent non-similar replacement available for Q#{q['id']}."
                        )

    # Approve & Finalize Exam
    st.divider()
    st.subheader("3. Approve & Export Exam")

    if st.button(
        "Approve & Finalize Exam",
        type="primary",
        use_container_width=True,
    ):
        generator = SmartExamGenerator()
        final_title = st.session_state.get("last_exam_title", "Untitled Exam")
        exam_id = generator.approve_exam(
            title=final_title,
            question_ids=[int(q["id"]) for q in draft_questions],
            constraints=saved_constraints,
        )
        # Pre-generate all 4 export artifacts in memory for instant downloads
        st.session_state["approved_exam_info"] = {
            "exam_id": exam_id,
            "title": final_title,
            "student_pdf": export_to_pdf(final_title, draft_questions, include_answers=False),
            "student_docx": export_to_docx(final_title, draft_questions, include_answers=False),
            "key_pdf": export_to_pdf(final_title, draft_questions, include_answers=True),
            "key_docx": export_to_docx(final_title, draft_questions, include_answers=True),
        }
        # Refresh usage counts displayed in draft
        for item in st.session_state["draft_exam"]:
            item["usage_count"] = int(item["usage_count"]) + 1
        st.rerun()

if "approved_exam_info" in st.session_state:
    approved = st.session_state["approved_exam_info"]
    safe_slug = (
        "".join(c if c.isalnum() else "_" for c in approved["title"]).strip("_").lower()
        or "exam"
    )
    st.success(
        f"Exam **#{approved['exam_id']} — {approved['title']}** approved and saved! "
        "`usage_count` has been incremented by `+1` for every selected question."
    )

    dl1, dl2, dl3, dl4 = st.columns(4)
    dl1.download_button(
        "Student Copy (PDF)",
        data=approved["student_pdf"],
        file_name=f"{safe_slug}_student_copy.pdf",
        mime="application/pdf",
        use_container_width=True,
    )
    dl2.download_button(
        "Student Copy (DOCX)",
        data=approved["student_docx"],
        file_name=f"{safe_slug}_student_copy.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        use_container_width=True,
    )
    dl3.download_button(
        "Answer Key (PDF)",
        data=approved["key_pdf"],
        file_name=f"{safe_slug}_answer_key.pdf",
        mime="application/pdf",
        use_container_width=True,
    )
    dl4.download_button(
        "Answer Key (DOCX)",
        data=approved["key_docx"],
        file_name=f"{safe_slug}_answer_key.docx",
        mime="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        use_container_width=True,
    )

# ---------------------------------------------------------------------------
# Approved Exams Audit History
# ---------------------------------------------------------------------------
approved_history = get_approved_exams_summary()
if approved_history:
    st.divider()
    with st.expander(f"Approved Exams History ({len(approved_history)})", expanded=False):
        st.dataframe(
            pd.DataFrame(approved_history),
            use_container_width=True,
            hide_index=True,
        )
