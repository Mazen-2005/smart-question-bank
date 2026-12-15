"""Shared Streamlit UI layout helpers (presentation layer only — zero SQL/ML/API logic)."""

from __future__ import annotations

import streamlit as st

from config.settings import EMBEDDING_MODEL, GEMINI_MODEL
from src.analytics import get_kpis
from src.database import clear_database, init_db
from src.llm_classifier import is_gemini_configured


def render_sidebar_status() -> dict:
    """Ensure DB is initialized and render system status indicators in the sidebar."""
    init_db()
    kpis = get_kpis()
    gemini_ready = is_gemini_configured()

    with st.sidebar:
        st.markdown("### System Status")
        col1, col2 = st.columns(2)
        col1.metric("Active Qs", kpis["total_questions"])
        col2.metric("Pending Dups", kpis["potential_duplicates"])

        col3, col4 = st.columns(2)
        col3.metric("Topics", kpis["total_topics"])
        col4.metric("Exams", kpis["total_exams"])

        st.divider()
        if gemini_ready:
            st.success(f"Gemini API: Ready (`{GEMINI_MODEL}`)", icon="✅")
            st.caption("Offline Bloom Fallback: Standby (auto-activates on API outage)")
        else:
            st.info(
                "Offline Bloom Fallback: Active (100% offline categorization ready)",
                icon="🛡️",
            )
        st.caption(f"Embeddings: `{EMBEDDING_MODEL}`")

        if kpis["total_questions"] > 0:
            with st.expander("Reset / Clear Bank"):
                confirm_clear = st.checkbox(
                    "Confirm deleting all questions & exams",
                    key="sidebar_confirm_clear",
                )
                if st.button(
                    "Clear Question Bank",
                    disabled=not confirm_clear,
                    use_container_width=True,
                ):
                    clear_database()
                    for state_key in (
                        "last_pipeline_result",
                        "draft_exam",
                        "approved_exam_info",
                        "infeasibility_report",
                        "ai_insights_report",
                        "drafted_gap_questions",
                    ):
                        st.session_state.pop(state_key, None)
                    st.rerun()

    return kpis
