"""Semantic Duplicates Review page for inspecting and resolving flagged pairs."""

from __future__ import annotations

import sys

import streamlit as st

from config.settings import PROJECT_ROOT, SIMILARITY_THRESHOLD

if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.ui_helpers import render_sidebar_status
from src.similarity import (
    get_flagged_pairs_with_text,
    mark_question_as_duplicate,
    run_similarity_detection,
    update_pair_status,
)

st.set_page_config(
    page_title="Duplicates Review | Smart Question Bank",
    page_icon="🔍",
    layout="wide",
)

kpis = render_sidebar_status()

st.title("Semantic Duplicates Review")
st.caption(
    "Inspect semantically similar question pairs side-by-side, resolve duplicates "
    "to keep your bank clean, or ignore false positives."
)

if kpis["total_questions"] == 0:
    st.info(
        "No questions found in the database. Upload a dataset on the **Home** page first."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Filter & Re-Scan Controls
# ---------------------------------------------------------------------------
ctrl1, ctrl2, ctrl3 = st.columns([2, 1.2, 1.2], gap="medium")

with ctrl1:
    min_sim_score = st.slider(
        "Minimum Similarity Threshold",
        min_value=0.60,
        max_value=0.98,
        value=float(SIMILARITY_THRESHOLD),
        step=0.01,
        help="Filter displayed pairs and optionally re-scan the bank at this threshold.",
    )

with ctrl2:
    status_choice = st.selectbox(
        "Pair Status Filter",
        options=["pending", "resolved", "ignored", "All"],
        index=0,
    )

with ctrl3:
    st.markdown("<div style='height: 28px;'></div>", unsafe_allow_html=True)
    if st.button("Re-Scan Bank at Threshold", use_container_width=True):
        with st.spinner(f"Scanning embeddings at threshold {min_sim_score:.2f}..."):
            found = run_similarity_detection(threshold=min_sim_score)
        st.success(f"Similarity scan complete: {len(found)} pair(s) >= {min_sim_score:.2f}.")
        st.rerun()

status_filter = None if status_choice == "All" else status_choice
pairs = get_flagged_pairs_with_text(status=status_filter, min_score=min_sim_score)

st.divider()
st.markdown(
    f"Showing **{len(pairs)}** pair(s) "
    f"(status: `{status_choice}`, similarity >= `{min_sim_score * 100:.0f}%`)."
)

if not pairs:
    st.success(
        "No duplicate pairs match the current filter! Try lowering the similarity "
        "threshold and clicking **Re-Scan Bank at Threshold**, or switch the status filter."
    )
    st.stop()

# ---------------------------------------------------------------------------
# Side-by-Side Duplicate Cards
# ---------------------------------------------------------------------------
for pair in pairs:
    pair_id = pair["pair_id"]
    score_pct = pair["similarity_score"] * 100.0
    status = pair["status"]

    with st.container(border=True):
        header_l, header_r = st.columns([3, 1])
        badge_color = "red" if score_pct >= 88 else ("orange" if score_pct >= 80 else "blue")
        header_l.markdown(
            f"#### Pair #{pair_id} — :{badge_color}[**{score_pct:.1f}% Semantic Similarity**]"
        )
        header_r.markdown(f"**Status:** `{status.upper()}`")

        col_a, col_b = st.columns(2, gap="large")

        with col_a:
            dup_tag_a = " *(Marked Duplicate)*" if pair["question_a_is_duplicate"] else ""
            st.markdown(f"**Question A (ID #{pair['question_a_id']}){dup_tag_a}**")
            st.info(pair["question_a_text"])
            st.caption(
                f"Topic: **{pair['question_a_topic']}** | "
                f"Difficulty: **{pair['question_a_difficulty']}** | "
                f"Usage Count: **{pair['question_a_usage_count']}**"
            )

        with col_b:
            dup_tag_b = " *(Marked Duplicate)*" if pair["question_b_is_duplicate"] else ""
            st.markdown(f"**Question B (ID #{pair['question_b_id']}){dup_tag_b}**")
            st.info(pair["question_b_text"])
            st.caption(
                f"Topic: **{pair['question_b_topic']}** | "
                f"Difficulty: **{pair['question_b_difficulty']}** | "
                f"Usage Count: **{pair['question_b_usage_count']}**"
            )

        act1, act2, act3 = st.columns(3)
        if act1.button(
            "Keep A (Mark B Duplicate)",
            key=f"keep_a_{pair_id}",
            type="primary",
            use_container_width=True,
        ):
            mark_question_as_duplicate(pair["question_b_id"], pair_id=pair_id)
            st.rerun()

        if act2.button(
            "Keep B (Mark A Duplicate)",
            key=f"keep_b_{pair_id}",
            type="secondary",
            use_container_width=True,
        ):
            mark_question_as_duplicate(pair["question_a_id"], pair_id=pair_id)
            st.rerun()

        if act3.button(
            "Not Duplicate (Ignore)",
            key=f"ignore_{pair_id}",
            use_container_width=True,
        ):
            update_pair_status(pair_id, "ignored")
            st.rerun()
