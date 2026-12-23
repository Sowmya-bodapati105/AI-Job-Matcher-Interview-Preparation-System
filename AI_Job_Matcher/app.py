"""AI Job Matcher & Interview Preparation System — Streamlit Application."""

from __future__ import annotations

import hashlib
import html
import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from config import (
    APP_NAME,
    APP_VERSION,
    ASSETS_DIR,
    ATS_CATEGORY_LABELS,
    ATS_WEIGHTS,
    AVAILABLE_GEMINI_MODELS,
    DEFAULT_GEMINI_MODEL,
    EXPERIENCE_LEVELS,
    QUESTION_CATEGORIES,
    get_gemini_api_key,
)
from database.db_connection import init_database
from database.db_operations import (
    create_or_update_session,
    delete_all_data,
    delete_session,
    list_sessions,
    load_full_session,
    save_ats_score,
    save_company_research,
    save_interview_questions,
    save_mock_interview_attempt,
    save_mock_summary,
    save_project_recommendations,
    save_resume_analysis,
)
from modules.answer_evaluator import evaluate_interview_answer, generate_mock_interview_summary
from modules.ats_scorer import calculate_ats_score
from modules.company_research import research_company_hiring
from modules.interview_predictor import predict_interview_rounds
from modules.project_recommender import generate_project_guidance
from modules.question_generator import generate_interview_questions
from modules.report_generator import generate_final_pdf_report
from modules.resume_analyzer import analyze_resume
from modules.resume_parser import parse_resume_pdf
from utils.gemini_client import GeminiAPIError, list_available_models
from utils.helpers import (
    compute_mock_stats,
    compute_report_completeness,
    validate_job_inputs,
)

# ---------------------------------------------------------------------------
# Page Setup & Styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title=APP_NAME,
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="expanded",
)

init_database()


def _load_css() -> None:
    css_path = ASSETS_DIR / "style.css"
    if css_path.exists():
        st.markdown(f"<style>{css_path.read_text(encoding='utf-8')}</style>", unsafe_allow_html=True)


_load_css()

NAV_PAGES = [
    "1. Home Dashboard",
    "2. Resume Analyzer",
    "3. ATS Score",
    "4. Resume Guidance",
    "5. Company Research",
    "6. Interview Preparation",
    "7. AI Mock Interview",
    "8. Final Report",
]


# ---------------------------------------------------------------------------
# Session State Defaults
# ---------------------------------------------------------------------------
def _init_session_state() -> None:
    defaults = {
        "active_session_id": None,
        "resume_filename": "",
        "resume_hash": "",
        "resume_text": "",
        "resume_meta": None,
        "company_name": "",
        "job_role": "",
        "job_description": "",
        "experience_level": EXPERIENCE_LEVELS[0],
        "required_skills_input": "",
        "resume_analysis": None,
        "ats_result": None,
        "project_recommendations": None,
        "company_research": None,
        "interview_rounds": None,
        "interview_questions": None,
        "mock_history": [],
        "mock_summary": None,
        "mock_current_idx": 0,
        "mock_last_eval": None,
        "mock_custom_queue": [],
        "latest_pdf_path": None,
        "api_key_override": "",
        "selected_model": DEFAULT_GEMINI_MODEL,
        "discovered_models": list(AVAILABLE_GEMINI_MODELS),
        "use_embeddings": True,
        "nav_page": NAV_PAGES[0],
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


_init_session_state()


# ---------------------------------------------------------------------------
# UI Helper Functions
# ---------------------------------------------------------------------------
def _esc(text: str) -> str:
    return html.escape(str(text or ""))


def _render_hero(title: str, subtitle: str) -> None:
    st.markdown(
        f"""
        <div class="hero-banner">
            <h1>{_esc(title)}</h1>
            <p>{_esc(subtitle)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_metric_card(label: str, value: str, sub: str = "", variant: str = "") -> None:
    cls = f"metric-card {variant}".strip()
    st.markdown(
        f"""
        <div class="{cls}">
            <div class="metric-label">{_esc(label)}</div>
            <div class="metric-value">{_esc(value)}</div>
            <div class="metric-sub">{_esc(sub)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def _render_chips(items: list[str], chip_class: str = "chip-purple") -> None:
    if not items:
        st.caption("None identified.")
        return
    chips_html = "".join(f'<span class="chip {chip_class}">{_esc(item)}</span>' for item in items)
    st.markdown(f'<div class="chip-container">{chips_html}</div>', unsafe_allow_html=True)


def _ensure_session_saved() -> int:
    sid = create_or_update_session(
        session_id=st.session_state.active_session_id,
        company_name=st.session_state.company_name.strip(),
        job_role=st.session_state.job_role.strip(),
        experience_level=st.session_state.experience_level,
        job_description=st.session_state.job_description.strip(),
        resume_filename=st.session_state.resume_filename,
        resume_text=st.session_state.resume_text,
        candidate_name=(st.session_state.resume_analysis or {}).get("candidate_name", ""),
        required_skills_input=st.session_state.required_skills_input,
    )
    st.session_state.active_session_id = sid
    return sid


def _clear_mock_answer_inputs() -> None:
    """Clear per-question mock answer text-area widget keys to prevent stale leaks."""
    for key in list(st.session_state.keys()):
        if key.startswith("mock_ans_"):
            del st.session_state[key]


def _load_session_into_state(session_id: int) -> None:
    payload = load_full_session(session_id)
    if not payload:
        st.error("Could not load selected session.")
        return
    _clear_mock_answer_inputs()
    s = payload["session"]
    st.session_state.active_session_id = s["id"]
    st.session_state.company_name = s.get("company_name") or ""
    st.session_state.job_role = s.get("job_role") or ""
    st.session_state.job_description = s.get("job_description") or ""
    st.session_state.experience_level = s.get("experience_level") or EXPERIENCE_LEVELS[0]
    st.session_state.required_skills_input = s.get("required_skills_input") or ""
    st.session_state.resume_filename = s.get("resume_filename") or ""
    st.session_state.resume_text = s.get("resume_text") or ""
    st.session_state.resume_hash = (
        hashlib.sha256(st.session_state.resume_text.encode("utf-8")).hexdigest()[:12]
        if st.session_state.resume_text
        else ""
    )
    st.session_state.resume_analysis = payload.get("resume_analysis")
    st.session_state.ats_result = payload.get("ats_result")
    st.session_state.project_recommendations = payload.get("project_recommendations")
    st.session_state.company_research = payload.get("company_research")
    st.session_state.interview_rounds = payload.get("interview_rounds")
    st.session_state.interview_questions = payload.get("interview_questions")
    st.session_state.mock_history = payload.get("mock_history") or []
    st.session_state.mock_summary = payload.get("mock_summary")
    st.session_state.mock_current_idx = 0
    st.session_state.mock_last_eval = None
    st.session_state.mock_custom_queue = []
    st.session_state.latest_pdf_path = None


def _reset_workspace_state() -> None:
    _clear_mock_answer_inputs()
    for key in (
        "active_session_id",
        "resume_analysis",
        "ats_result",
        "project_recommendations",
        "company_research",
        "interview_rounds",
        "interview_questions",
        "mock_summary",
        "mock_last_eval",
        "latest_pdf_path",
    ):
        st.session_state[key] = None
    st.session_state.mock_history = []
    st.session_state.mock_custom_queue = []
    st.session_state.mock_current_idx = 0
    st.session_state.resume_filename = ""
    st.session_state.resume_hash = ""
    st.session_state.resume_text = ""
    st.session_state.resume_meta = None
    st.session_state.company_name = ""
    st.session_state.job_role = ""
    st.session_state.job_description = ""
    st.session_state.required_skills_input = ""


def _active_api_key() -> str | None:
    return st.session_state.api_key_override.strip() or None


def _has_api_key() -> bool:
    return bool(get_gemini_api_key(_active_api_key()))


def _ready_for_analysis(require_resume_analysis: bool = False) -> bool:
    ok, errors = validate_job_inputs(
        st.session_state.company_name,
        st.session_state.job_role,
        st.session_state.job_description,
        st.session_state.experience_level,
        st.session_state.resume_text,
    )
    if not ok:
        for err in errors:
            st.warning(err)
        st.info("Go to **1. Home Dashboard** to upload your PDF resume and enter the job details.")
        return False
    if require_resume_analysis and not st.session_state.resume_analysis:
        st.warning("Please run **Resume Analysis** first (on **2. Resume Analyzer**).")
        return False
    return True


def _completion_progress() -> tuple[int, int, list[tuple[str, bool]]]:
    comp = compute_report_completeness(
        resume_text=st.session_state.resume_text,
        resume_analysis=st.session_state.resume_analysis,
        ats_result=st.session_state.ats_result,
        project_recommendations=st.session_state.project_recommendations,
        company_research=st.session_state.company_research,
        interview_rounds=st.session_state.interview_rounds,
        interview_questions=st.session_state.interview_questions,
        mock_history=st.session_state.mock_history,
    )
    return comp["completed"], comp["total"], comp["sections"]


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown(
        f"""
        <div style="padding:0.4rem 0 0.8rem 0;">
            <div style="font-size:1.15rem;font-weight:700;color:#4c1d95;">🎯 AI Job Matcher</div>
            <div style="font-size:0.78rem;color:#475569;">Interview Preparation System · v{APP_VERSION}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    page = st.radio("Navigation", NAV_PAGES, key="nav_page", label_visibility="collapsed")

    st.divider()

    # Workflow progress
    done_cnt, total_cnt, step_flags = _completion_progress()
    st.caption(f"Workflow Progress: **{done_cnt}/{total_cnt}** stages")
    st.progress(done_cnt / total_cnt)

    st.divider()

    # Gemini API Settings (never stored in SQLite)
    with st.expander("⚙️ Gemini API & Model Settings", expanded=not _has_api_key()):
        api_key_input = st.text_input(
            "Gemini API Key (session only)",
            value=st.session_state.api_key_override,
            type="password",
            help="Optional override. By default reads GEMINI_API_KEY from your local .env file. Never saved to SQLite.",
        )
        st.session_state.api_key_override = api_key_input

        if _has_api_key():
            st.success("API key configured", icon="✅")
        else:
            st.error("API key missing (.env or input above)", icon="🔑")

        model_options = st.session_state.discovered_models or list(AVAILABLE_GEMINI_MODELS)
        if st.session_state.selected_model not in model_options:
            model_options = [st.session_state.selected_model] + model_options

        selected_model = st.selectbox(
            "Gemini Model",
            options=model_options,
            index=model_options.index(st.session_state.selected_model),
            help="Configurable Gemini model used across all GenAI modules.",
        )
        custom_model = st.text_input(
            "Custom model override (optional)",
            placeholder="e.g., gemini-3.8-flash",
        )
        st.session_state.selected_model = custom_model.strip() or selected_model

        if st.button("🔄 Refresh Available Models", use_container_width=True):
            with st.spinner("Fetching models from Gemini API..."):
                fetched = list_available_models(_active_api_key())
                if fetched:
                    st.session_state.discovered_models = fetched
                    st.success(f"Found {len(fetched)} Gemini models.")
                else:
                    st.warning("Could not fetch models. Check API key or network.")

        st.session_state.use_embeddings = st.toggle(
            "Use Sentence Transformers + FAISS",
            value=st.session_state.use_embeddings,
            help="Enables vector semantic similarity matching. Turn off for instant offline lexical fallback.",
        )

    # Saved History & Privacy Controls
    with st.expander("🗂️ Saved Sessions & Privacy", expanded=False):
        history_rows = list_sessions(limit=25)
        if history_rows:
            session_labels = {
                row["id"]: (
                    f"#{row['id']} · {row['company_name']} — {row['job_role']} "
                    f"({row['ats_score']:.0f}/100)"
                    if row["ats_score"] is not None
                    else f"#{row['id']} · {row['company_name']} — {row['job_role']}"
                )
                for row in history_rows
            }
            chosen_sid = st.selectbox(
                "Load previous analysis",
                options=list(session_labels.keys()),
                format_func=lambda sid: session_labels[sid],
            )
            col_l, col_d = st.columns(2)
            with col_l:
                if st.button("Load", use_container_width=True):
                    _load_session_into_state(chosen_sid)
                    st.toast("Session loaded from SQLite.")
                    st.rerun()
            with col_d:
                if st.button("Delete", use_container_width=True):
                    delete_session(chosen_sid)
                    if st.session_state.active_session_id == chosen_sid:
                        _reset_workspace_state()
                    st.toast("Session deleted.")
                    st.rerun()
        else:
            st.caption("No saved sessions yet.")

        if st.button("🆕 New Blank Session", use_container_width=True):
            _reset_workspace_state()
            st.rerun()

        confirm_wipe = st.checkbox("Confirm delete ALL stored data", value=False)
        if st.button("🗑️ Erase All Stored Data", disabled=not confirm_wipe, use_container_width=True):
            delete_all_data()
            _reset_workspace_state()
            st.success("All SQLite records erased.")
            st.rerun()


# ---------------------------------------------------------------------------
# PAGE 1: Home Dashboard
# ---------------------------------------------------------------------------
if page == NAV_PAGES[0]:
    _render_hero(
        APP_NAME,
        "End-to-end GenAI career cockpit powered by Google Gemini, Sentence Transformers & FAISS. "
        "Analyze your resume, score job fit transparently, build targeted projects, and master interviews.",
    )

    # Top KPI strip
    c1, c2, c3, c4 = st.columns(4)
    ats_val = f"{st.session_state.ats_result['total_score']:.1f}/100" if st.session_state.ats_result else "Pending"
    ats_sub = st.session_state.ats_result.get("fit_label", "Run ATS Score") if st.session_state.ats_result else "Not calculated"
    if st.session_state.ats_result:
        exact_m = st.session_state.ats_result.get("exact_matches", st.session_state.ats_result.get("matching_skills", []))
        rel_m = st.session_state.ats_result.get("related_skills", [])
        skills_matched = str(len(exact_m))
        skills_matched_sub = f"+ {len(rel_m)} related" if rel_m else "Exact matches"
        skills_missing = str(len(st.session_state.ats_result.get("missing_skills", [])))
        skills_missing_sub = "Focus areas to learn"
    else:
        skills_matched = "Pending"
        skills_matched_sub = "Run ATS Score"
        skills_missing = "Pending"
        skills_missing_sub = "Run ATS Score"
    mock_stats = compute_mock_stats(st.session_state.mock_history)

    with c1:
        _render_metric_card("Estimated ATS Score", ats_val, ats_sub, "")
    with c2:
        _render_metric_card("Exact Skill Matches", skills_matched, skills_matched_sub, "emerald")
    with c3:
        _render_metric_card("Missing Skills", skills_missing, skills_missing_sub, "amber")
    with c4:
        _render_metric_card("Mock Interview Avg", mock_stats["average_display"], f"{mock_stats['count']} answered", "blue")

    st.markdown('<span class="section-badge">Step 1 · Candidate & Job Input</span>', unsafe_allow_html=True)
    st.subheader("Upload Resume & Target Job Details")

    col_left, col_right = st.columns([1.05, 1.25], gap="large")

    with col_left:
        uploaded_file = st.file_uploader(
            "Upload Resume (PDF only, max 10 MB)",
            type=["pdf"],
            help="Text-based PDF resumes give the highest parsing accuracy.",
        )
        if uploaded_file is not None:
            file_bytes = uploaded_file.getvalue()
            new_hash = hashlib.sha256(file_bytes).hexdigest()[:12]
            if new_hash != st.session_state.resume_hash or not st.session_state.resume_text:
                try:
                    parsed = parse_resume_pdf(file_bytes, uploaded_file.name)
                    had_old_resume = bool(st.session_state.resume_text and st.session_state.resume_hash)
                    st.session_state.resume_filename = parsed["file_name"]
                    st.session_state.resume_hash = new_hash
                    st.session_state.resume_text = parsed["text"]
                    st.session_state.resume_meta = parsed
                    # Invalidate stale analysis if a new resume file was uploaded
                    if had_old_resume:
                        st.session_state.resume_analysis = None
                        st.session_state.ats_result = None
                        st.session_state.project_recommendations = None
                        st.session_state.latest_pdf_path = None
                        st.info("New resume detected — previous analysis cleared. Click **Analyze Resume + Calculate ATS**.")
                    st.success(
                        f"Parsed **{parsed['file_name']}** "
                        f"({parsed['page_count']} page(s), {parsed['word_count']} words)."
                    )
                    for w in parsed.get("warnings", []):
                        st.warning(w)
                except ValueError as err:
                    st.error(str(err))
            else:
                st.success(f"Loaded: **{st.session_state.resume_filename}**")
        elif st.session_state.resume_filename:
            st.info(f"Active resume from session: **{st.session_state.resume_filename}**")

        st.session_state.company_name = st.text_input(
            "Company Name *",
            value=st.session_state.company_name,
            placeholder="e.g., Google, TCS, Infosys, Startup Name",
        )
        st.session_state.job_role = st.text_input(
            "Job Role / Designation *",
            value=st.session_state.job_role,
            placeholder="e.g., GenAI Engineer, Python AI Intern, ML Engineer",
        )
        st.session_state.experience_level = st.selectbox(
            "Experience Level *",
            options=EXPERIENCE_LEVELS,
            index=EXPERIENCE_LEVELS.index(st.session_state.experience_level)
            if st.session_state.experience_level in EXPERIENCE_LEVELS
            else 0,
        )
        st.session_state.required_skills_input = st.text_input(
            "Required Skills (optional, comma-separated)",
            value=st.session_state.required_skills_input,
            placeholder="e.g., Python, LangChain, RAG, FAISS, FastAPI, SQL",
        )

    with col_right:
        st.session_state.job_description = st.text_area(
            "Complete Job Description *",
            value=st.session_state.job_description,
            height=330,
            placeholder="Paste the full job description here including responsibilities, required skills, and qualifications...",
        )

        b1, b2 = st.columns(2)
        with b1:
            if st.button("💾 Validate & Save Session", use_container_width=True):
                ok, errors = validate_job_inputs(
                    st.session_state.company_name,
                    st.session_state.job_role,
                    st.session_state.job_description,
                    st.session_state.experience_level,
                    st.session_state.resume_text,
                )
                if not ok:
                    for e in errors:
                        st.error(e)
                else:
                    sid = _ensure_session_saved()
                    st.success(f"Session #{sid} validated and saved to SQLite!")

        with b2:
            if st.button("🚀 Analyze Resume + Calculate ATS", type="primary", use_container_width=True):
                ok, errors = validate_job_inputs(
                    st.session_state.company_name,
                    st.session_state.job_role,
                    st.session_state.job_description,
                    st.session_state.experience_level,
                    st.session_state.resume_text,
                )
                if not ok:
                    for e in errors:
                        st.error(e)
                elif not _has_api_key():
                    st.error("Please configure GEMINI_API_KEY in `.env` or in the sidebar first.")
                else:
                    try:
                        sid = _ensure_session_saved()
                        with st.spinner("Step 1/2: Extracting structured resume data with Gemini..."):
                            analysis = analyze_resume(
                                st.session_state.resume_text,
                                model=st.session_state.selected_model,
                                api_key=_active_api_key(),
                            )
                            st.session_state.resume_analysis = analysis
                            save_resume_analysis(sid, analysis, analysis.get("candidate_name"))

                        with st.spinner("Step 2/2: Calculating transparent 100-point ATS score & insights..."):
                            ats_res = calculate_ats_score(
                                resume_text=st.session_state.resume_text,
                                resume_analysis=analysis,
                                company_name=st.session_state.company_name.strip(),
                                job_role=st.session_state.job_role.strip(),
                                job_description=st.session_state.job_description.strip(),
                                experience_level=st.session_state.experience_level,
                                required_skills_input=st.session_state.required_skills_input,
                                use_embeddings=st.session_state.use_embeddings,
                                use_gemini_interpretation=True,
                                model=st.session_state.selected_model,
                                api_key=_active_api_key(),
                            )
                            st.session_state.ats_result = ats_res
                            save_ats_score(sid, ats_res)

                        st.success(
                            f"Done! Estimated ATS Score: **{ats_res['total_score']:.1f}/100** "
                            f"({ats_res['fit_label']}). Open **2. Resume Analyzer** or **3. ATS Score**."
                        )
                    except (GeminiAPIError, ValueError) as exc:
                        st.error(str(exc))

    # Workflow checklist table
    st.divider()
    st.markdown("#### Pipeline Checklist")
    chk_cols = st.columns(len(step_flags))
    for col, (label, is_done) in zip(chk_cols, step_flags):
        icon = "✅" if is_done else "⏳"
        col.markdown(
            f'<div style="text-align:center;font-size:0.78rem;padding:0.45rem;border-radius:8px;'
            f'background:{"#ecfdf5" if is_done else "#f8fafc"};border:1px solid {"#86efac" if is_done else "#e2e8f0"};">'
            f'<div style="font-size:1.1rem;">{icon}</div>{_esc(label)}</div>',
            unsafe_allow_html=True,
        )

    # Recent history table
    recent = list_sessions(limit=10)
    if recent:
        st.divider()
        st.markdown("#### Recent Analysis History (SQLite)")
        hist_df = pd.DataFrame(recent)[
            ["id", "candidate_name", "company_name", "job_role", "experience_level", "ats_score", "mock_count", "updated_at"]
        ]
        hist_df.columns = ["ID", "Candidate", "Company", "Role", "Experience", "ATS Score", "Mocks", "Updated"]
        st.dataframe(hist_df, use_container_width=True, hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 2: Resume Analyzer
# ---------------------------------------------------------------------------
elif page == NAV_PAGES[1]:
    _render_hero(
        "Resume Analyzer",
        "Strictly grounded structured JSON extraction using PyPDF + Google Gemini. "
        "Zero hallucinated skills, qualifications, or experience.",
    )

    if st.button("🔍 Run / Re-run Structured Resume Analysis", type="primary"):
        if not st.session_state.resume_text:
            st.warning("Upload a PDF resume on **1. Home Dashboard** first.")
        elif not _has_api_key():
            st.error("Please configure GEMINI_API_KEY in `.env` or sidebar.")
        else:
            try:
                with st.spinner("Analyzing resume with Gemini (strictly grounded JSON)..."):
                    analysis = analyze_resume(
                        st.session_state.resume_text,
                        model=st.session_state.selected_model,
                        api_key=_active_api_key(),
                    )
                    st.session_state.resume_analysis = analysis
                    if st.session_state.company_name and st.session_state.job_role and st.session_state.job_description:
                        sid = _ensure_session_saved()
                        save_resume_analysis(sid, analysis, analysis.get("candidate_name"))
                st.success("Structured resume analysis complete!")
            except (GeminiAPIError, ValueError) as exc:
                st.error(str(exc))

    analysis = st.session_state.resume_analysis
    if analysis:
        exp_bd = analysis.get("experience_breakdown") or {}
        ft_yrs = exp_bd.get("full_time_years", analysis.get("estimated_years_experience", 0))
        int_mos = exp_bd.get("internship_months", 0)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            _render_metric_card("Candidate", analysis.get("candidate_name") or "Not Listed", analysis.get("location", ""))
        with c2:
            _render_metric_card("Total Skills", str(len(analysis.get("all_skills_flat", []))), "Extracted verbatim", "blue")
        with c3:
            _render_metric_card("Projects", str(len(analysis.get("projects", []))), "Excluded from work exp", "emerald")
        with c4:
            _render_metric_card(
                "Full-Time Exp",
                f"{ft_yrs:.1f} yrs",
                f"+ {int_mos} mo(s) internship",
                "amber",
            )
        if exp_bd.get("duration_source"):
            st.caption(f"Experience calculation: **{exp_bd['duration_source']}**")

        st.markdown('<div class="info-box"><b>Candidate Profile Summary:</b> '
                    f'{_esc(analysis.get("candidate_profile_summary") or "No summary found.")}</div>',
                    unsafe_allow_html=True)

        tab_skills, tab_exp, tab_proj, tab_edu, tab_raw = st.tabs(
            ["Skills & Tech", "Experience & Internships", "Projects", "Education & Certs", "JSON & Raw Text"]
        )

        with tab_skills:
            st.markdown("##### Programming Languages")
            _render_chips(analysis.get("programming_languages", []), "chip-blue")
            st.markdown("##### Technical Skills")
            _render_chips(analysis.get("technical_skills", []), "chip-purple")
            st.markdown("##### Frameworks & Tools")
            _render_chips(analysis.get("frameworks_and_tools", []), "chip-match")

        with tab_exp:
            exps = analysis.get("work_experience", [])
            if not exps:
                st.info("No formal work experience or internships listed in the resume.")
            for exp in exps:
                tag = "Internship" if exp.get("is_internship") else exp.get("employment_type", "full_time").replace("_", " ").title()
                calc_mo = exp.get("calculated_months", 0)
                dur_badge = f" · ~{calc_mo} mo(s)" if calc_mo else ""
                st.markdown(
                    f'<div class="detail-card"><h4>{_esc(exp.get("role"))} — {_esc(exp.get("company"))}</h4>'
                    f'<small>{_esc(exp.get("duration"))} · {tag}{dur_badge}</small></div>',
                    unsafe_allow_html=True,
                )
                for h in exp.get("highlights", []):
                    st.markdown(f"- {h}")
                if exp.get("technologies"):
                    _render_chips(exp["technologies"], "chip-blue")

        with tab_proj:
            projs = analysis.get("projects", [])
            if not projs:
                st.info("No projects section detected in the resume.")
            for proj in projs:
                with st.expander(f"📌 {proj.get('title') or 'Untitled Project'} ({proj.get('project_type', 'Project')})", expanded=True):
                    st.write(proj.get("description", ""))
                    for h in proj.get("highlights", []):
                        st.markdown(f"- {h}")
                    if proj.get("technologies"):
                        _render_chips(proj["technologies"], "chip-purple")

        with tab_edu:
            st.markdown("##### Education")
            edu = analysis.get("education", [])
            if edu:
                st.dataframe(pd.DataFrame(edu), use_container_width=True, hide_index=True)
            else:
                st.caption("No education details extracted.")

            st.markdown("##### Certifications")
            certs = analysis.get("certifications", [])
            if certs:
                st.dataframe(pd.DataFrame(certs), use_container_width=True, hide_index=True)
            else:
                st.caption("No certifications listed.")

            st.markdown("##### Achievements")
            achs = analysis.get("achievements", [])
            if achs:
                for a in achs:
                    st.markdown(f"- {a}")
            else:
                st.caption("No achievements listed.")

        with tab_raw:
            st.download_button(
                "⬇️ Download Structured Resume JSON",
                data=json.dumps(analysis, indent=2),
                file_name="resume_analysis.json",
                mime="application/json",
            )
            st.json(analysis)
            with st.expander("View Raw Extracted PDF Text"):
                st.text(st.session_state.resume_text)
    elif st.session_state.resume_text:
        st.info("Resume PDF is loaded. Click **Run / Re-run Structured Resume Analysis** above.")
    else:
        st.info("Upload a PDF resume on **1. Home Dashboard** to get started.")


# ---------------------------------------------------------------------------
# PAGE 3: ATS Score
# ---------------------------------------------------------------------------
elif page == NAV_PAGES[2]:
    _render_hero(
        "Transparent 100-Point ATS Compatibility Score",
        "Deterministic Python scoring (6 weighted categories) combined with Gemini semantic interpretation.",
    )

    st.markdown(
        '<div class="disclaimer-box"><b>Important Disclaimer:</b> This is an <b>estimated resume '
        "compatibility score</b> calculated transparently in Python using weighted matching rules "
        "and semantic similarity. It is <b>NOT</b> the actual proprietary score of any company's "
        "Applicant Tracking System (ATS).</div>",
        unsafe_allow_html=True,
    )

    col_btn1, col_btn2 = st.columns([1.2, 1])
    with col_btn1:
        run_with_ai = st.button("📊 Calculate ATS Score (with Gemini Insights)", type="primary", use_container_width=True)
    with col_btn2:
        run_fast = st.button("⚡ Deterministic Score Only (No API Call)", use_container_width=True)

    if run_with_ai or run_fast:
        if _ready_for_analysis(require_resume_analysis=True):
            if run_with_ai and not _has_api_key():
                st.error("API key missing. Add GEMINI_API_KEY or use **Deterministic Score Only**.")
            else:
                try:
                    sid = _ensure_session_saved()
                    with st.spinner("Computing 100-point compatibility score..."):
                        ats_res = calculate_ats_score(
                            resume_text=st.session_state.resume_text,
                            resume_analysis=st.session_state.resume_analysis,
                            company_name=st.session_state.company_name.strip(),
                            job_role=st.session_state.job_role.strip(),
                            job_description=st.session_state.job_description.strip(),
                            experience_level=st.session_state.experience_level,
                            required_skills_input=st.session_state.required_skills_input,
                            use_embeddings=st.session_state.use_embeddings,
                            use_gemini_interpretation=run_with_ai,
                            model=st.session_state.selected_model,
                            api_key=_active_api_key(),
                        )
                        st.session_state.ats_result = ats_res
                        save_ats_score(sid, ats_res)
                    st.success(f"Estimated ATS Score: **{ats_res['total_score']:.1f}/100**")
                except (GeminiAPIError, ValueError) as exc:
                    st.error(str(exc))

    ats = st.session_state.ats_result
    if ats:
        g_col, b_col = st.columns([1, 1.35])
        with g_col:
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=ats["total_score"],
                    number={"suffix": " / 100", "font": {"size": 34, "color": "#4c1d95"}},
                    title={"text": ats.get("fit_label", "Estimated Match"), "font": {"size": 16, "color": "#1e293b"}},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": "#5b21b6"},
                        "steps": [
                            {"range": [0, 45], "color": "#fee2e2"},
                            {"range": [45, 65], "color": "#fef3c7"},
                            {"range": [65, 80], "color": "#dbeafe"},
                            {"range": [80, 100], "color": "#dcfce7"},
                        ],
                    },
                )
            )
            fig_gauge.update_layout(height=300, margin=dict(l=20, r=20, t=40, b=10))
            st.plotly_chart(fig_gauge, use_container_width=True)
            st.caption(f"Skill matching engine: **{ats.get('matching_method', 'Deterministic')}**")

        with b_col:
            cat_labels = {k: f"{v} ({ATS_WEIGHTS[k]})" for k, v in ATS_CATEGORY_LABELS.items()}
            cat_scores = ats["category_scores"]
            chart_df = pd.DataFrame(
                [
                    {
                        "Category": cat_labels[k],
                        "Earned": cat_scores.get(k, 0),
                        "Max": ATS_WEIGHTS[k],
                        "Pct": round((cat_scores.get(k, 0) / ATS_WEIGHTS[k]) * 100, 1),
                    }
                    for k in cat_labels
                ]
            )
            fig_bar = px.bar(
                chart_df,
                x="Pct",
                y="Category",
                orientation="h",
                text=chart_df.apply(lambda r: f"{r['Earned']:.1f} / {r['Max']} ({r['Pct']:.0f}%)", axis=1),
                color="Pct",
                color_continuous_scale=["#7c3aed", "#2563eb", "#059669"],
                range_color=[0, 100],
            )
            fig_bar.update_layout(
                height=300,
                xaxis_title="Category Fulfillment (%)",
                yaxis_title="",
                yaxis={"categoryorder": "total ascending"},
                showlegend=False,
                coloraxis_showscale=False,
                margin=dict(l=10, r=20, t=20, b=30),
            )
            st.plotly_chart(fig_bar, use_container_width=True)

        # Category Breakdown Table
        table_rows = [
            {
                "Category": label,
                "Score": f"{cat_scores.get(key, 0):.2f}",
                "Max Points": ATS_WEIGHTS[key],
                "Calculation Note": ats["category_notes"].get(key, ""),
            }
            for key, label in cat_labels.items()
        ]
        st.dataframe(pd.DataFrame(table_rows), use_container_width=True, hide_index=True)

        # 4-Tier Skill Classification: Exact / Equivalent / Related / Missing (Mandatory vs Preferred)
        exact_list = ats.get("exact_matches", ats.get("matching_skills", []))
        equiv_list = ats.get("equivalent_matches", [])
        related_list = ats.get("related_skills", [])
        miss_mand = ats.get("missing_mandatory_skills")
        miss_pref = ats.get("missing_preferred_skills")
        if miss_mand is None and miss_pref is None:
            miss_mand = ats.get("missing_skills", [])
            miss_pref = []

        s1, s2, s3 = st.columns(3)
        with s1:
            st.markdown(f"##### ✅ Exact Skill Matches ({len(exact_list)})")
            _render_chips(exact_list, "chip-match")
        with s2:
            st.markdown(f"##### 🔁 Equivalent Matches ({len(equiv_list)})")
            _render_chips(equiv_list, "chip-blue")
        with s3:
            st.markdown(f"##### 🔗 Related / Partial Matches ({len(related_list)})")
            _render_chips(related_list, "chip-purple")

        m1, m2 = st.columns(2)
        with m1:
            st.markdown(f"##### ❌ Missing Mandatory Skills ({len(miss_mand or [])})")
            _render_chips(miss_mand or [], "chip-miss")
        with m2:
            st.markdown(f"##### 💡 Missing Preferred / Optional Skills ({len(miss_pref or [])})")
            _render_chips(miss_pref or [], "chip-amber")

        st.markdown(f"##### ⚠️ Missing Non-Skill Domain Keywords ({len(ats.get('missing_keywords', []))})")
        _render_chips(ats.get("missing_keywords", [])[:18], "chip-amber")

        # Evidence & Individual Project Relevance
        if ats.get("equivalent_evidence") or ats.get("semantic_matches"):
            with st.expander("View Skill Matching Evidence (Exact / Equivalent / Related)"):
                ev_rows = (
                    list(ats.get("exact_evidence", []))
                    + list(ats.get("equivalent_evidence", []))
                    + [
                        {
                            "skill": sm.get("required_skill", ""),
                            "match_type": sm.get("match_type", "Related"),
                            "evidence": f"Aligned with '{sm.get('matched_resume_skill', '')}' (sim={sm.get('similarity', 0):.2f})",
                        }
                        for sm in ats.get("semantic_matches", [])
                    ]
                )
                if ev_rows:
                    st.dataframe(pd.DataFrame(ev_rows), use_container_width=True, hide_index=True)

        if ats.get("project_evaluations"):
            with st.expander("View Individual Project Relevance Breakdown", expanded=True):
                proj_df = pd.DataFrame(
                    [
                        {
                            "Project": p.get("title", ""),
                            "Relevance (%)": p.get("relevance_score", 0),
                            "Cosine Sim": p.get("semantic_similarity", 0),
                            "Matched JD Skills": ", ".join(p.get("matched_jd_skills", [])) or "None directly",
                            "Evidence": p.get("evidence_note", ""),
                        }
                        for p in ats["project_evaluations"]
                    ]
                )
                st.dataframe(proj_df, use_container_width=True, hide_index=True)

        deductions = ats.get("deduction_explanations") or {}
        flat_deds = [
            {"Category": ATS_CATEGORY_LABELS.get(k, k), "Deduction Reason": msg}
            for k, msgs in deductions.items()
            for msg in (msgs or [])
        ]
        if flat_deds:
            with st.expander("View Explanation of Deductions"):
                st.dataframe(pd.DataFrame(flat_deds), use_container_width=True, hide_index=True)

        jd_reqs = ats.get("jd_requirements") or {}
        if jd_reqs:
            with st.expander("View Classified Job Description Requirements"):
                rc1, rc2 = st.columns(2)
                with rc1:
                    st.markdown("**Mandatory Skills:** " + (", ".join(jd_reqs.get("mandatory_skills", [])) or "None"))
                    st.markdown("**Preferred / Optional Skills:** " + (", ".join(jd_reqs.get("preferred_skills", [])) or "None"))
                    if jd_reqs.get("education_requirements"):
                        st.markdown("**Education:** " + " | ".join(jd_reqs["education_requirements"][:3]))
                with rc2:
                    if jd_reqs.get("experience_requirements"):
                        st.markdown("**Experience:** " + " | ".join(jd_reqs["experience_requirements"][:3]))
                    if jd_reqs.get("responsibilities"):
                        st.markdown("**Responsibilities:** " + "; ".join(jd_reqs["responsibilities"][:3]))

        # Gemini Interpretation
        interp = ats.get("interpretation") or {}
        if interp:
            st.divider()
            st.markdown(f'<div class="info-box"><b>Executive Summary:</b> {_esc(interp.get("executive_summary", ""))}</div>', unsafe_allow_html=True)
            ic1, ic2 = st.columns(2)
            with ic1:
                st.markdown("##### 💪 Resume Strengths")
                for item in interp.get("strengths", []):
                    st.markdown(f"- {item}")
                st.markdown("##### 📌 Relevant Experience Highlights")
                for item in interp.get("relevant_experience_highlights", []):
                    st.markdown(f"- {item}")
            with ic2:
                st.markdown("##### 📉 Resume Weaknesses / Gaps")
                for item in interp.get("weaknesses", []):
                    st.markdown(f"- {item}")
                st.markdown("##### 🛠️ Suggestions to Improve Your Resume")
                for item in interp.get("improvement_suggestions", []):
                    st.markdown(f"- {item}")
            if interp.get("keyword_placement_tips"):
                st.markdown("##### 🔑 Honest Keyword Placement Tips")
                for item in interp["keyword_placement_tips"]:
                    st.markdown(f"- {item}")
    else:
        st.info("Run **Calculate ATS Score** above to inspect your 100-point breakdown.")


# ---------------------------------------------------------------------------
# PAGE 4: Resume Guidance & Project Recommendations
# ---------------------------------------------------------------------------
elif page == NAV_PAGES[3]:
    _render_hero(
        "Resume Guidance & Project Recommendations",
        "Role-targeted portfolio projects, existing project prioritization, missing skill roadmap, and honest bullet upgrades.",
    )

    st.markdown(
        '<div class="disclaimer-box"><b>Resume Integrity Rule:</b> Suggested future projects are '
        "learning roadmap recommendations <b>ONLY</b>. Never list uncompleted projects on your "
        "resume as completed experience. This page strictly separates your existing projects from suggested future builds.</div>",
        unsafe_allow_html=True,
    )

    if st.button("✨ Generate Project Recommendations & Resume Guidance", type="primary"):
        if _ready_for_analysis(require_resume_analysis=True):
            if not _has_api_key():
                st.error("Please configure GEMINI_API_KEY in `.env` or sidebar.")
            else:
                try:
                    sid = _ensure_session_saved()
                    ats = st.session_state.ats_result or {}
                    with st.spinner("Designing role-aligned projects and resume guidance with Gemini..."):
                        guidance = generate_project_guidance(
                            resume_analysis=st.session_state.resume_analysis,
                            company_name=st.session_state.company_name.strip(),
                            job_role=st.session_state.job_role.strip(),
                            job_description=st.session_state.job_description.strip(),
                            experience_level=st.session_state.experience_level,
                            matching_skills=ats.get("exact_matches", ats.get("matching_skills", [])),
                            missing_skills=ats.get("missing_skills", []),
                            related_skills=ats.get("related_skills", []),
                            missing_keywords=ats.get("missing_keywords", []),
                            model=st.session_state.selected_model,
                            api_key=_active_api_key(),
                        )
                        st.session_state.project_recommendations = guidance
                        save_project_recommendations(sid, guidance)
                    st.success("Personalized guidance and project recommendations ready!")
                except (GeminiAPIError, ValueError) as exc:
                    st.error(str(exc))

    guidance = st.session_state.project_recommendations
    if guidance:
        t_existing, t_future, t_skills, t_bullets = st.tabs(
            [
                "📌 Existing Projects & Priority",
                "🚀 Suggested Future Projects",
                "📚 Skills to Emphasize & Learn",
                "✍️ Bullet Point Upgrades",
            ]
        )

        with t_future:
            for idx, proj in enumerate(guidance.get("recommended_projects", []), start=1):
                with st.expander(
                    f"Future Project {idx}: {proj.get('title')} · [{proj.get('difficulty', 'Intermediate')}]",
                    expanded=(idx <= 2),
                ):
                    st.markdown(
                        f'<span class="chip chip-amber">🚧 {_esc(proj.get("status", "Suggested Future Project"))}</span>',
                        unsafe_allow_html=True,
                    )
                    if proj.get("jd_gaps_addressed"):
                        st.markdown("**JD Gaps Addressed:**")
                        _render_chips(proj.get("jd_gaps_addressed", []), "chip-miss")
                    st.markdown(f"**Why it's relevant:** {proj.get('relevance_to_role', '')}")
                    st.markdown(f"**Problem Statement:** {proj.get('problem_statement', '')}")
                    st.markdown("**Technologies Required:**")
                    _render_chips(proj.get("technologies_required", []), "chip-blue")
                    st.markdown("**Skills Demonstrated:**")
                    _render_chips(proj.get("skills_demonstrated", []), "chip-purple")
                    st.markdown("**Main Features:**")
                    for feat in proj.get("main_features", []):
                        st.markdown(f"- {feat}")
                    st.info(f"**Future Resume Description:** {proj.get('resume_description_template', '')}")

        with t_existing:
            st.markdown("#### Existing Resume Projects to Highlight")
            ex_list = guidance.get("existing_projects_to_highlight", [])
            if ex_list:
                for ex in ex_list:
                    st.markdown(
                        f'<div class="detail-card"><h4>✅ {_esc(ex.get("project_title"))}</h4>'
                        f'<p><b>Why highlight:</b> {_esc(ex.get("why_highlight"))}</p>'
                        f'<p><b>How to refine:</b> {_esc(ex.get("improvement_tip"))}</p></div>',
                        unsafe_allow_html=True,
                    )
            else:
                st.caption("No existing projects identified to highlight.")

            st.markdown("#### Recommended Priority Order")
            prio = guidance.get("project_priority_order", [])
            if prio:
                st.dataframe(pd.DataFrame(prio), use_container_width=True, hide_index=True)

        with t_skills:
            c1, c2 = st.columns([1, 1.4])
            with c1:
                st.markdown("#### Technical Skills to Emphasize (Already on Resume)")
                _render_chips(guidance.get("technical_skills_to_emphasize", []), "chip-match")
            with c2:
                st.markdown("#### Missing Skills to Learn (Action Plan)")
                learn_items = guidance.get("missing_skills_to_learn", [])
                if learn_items:
                    st.dataframe(pd.DataFrame(learn_items), use_container_width=True, hide_index=True)
                else:
                    st.caption("No major missing skill items flagged.")

        with t_bullets:
            bullets = guidance.get("resume_bullet_improvements", [])
            if bullets:
                for b in bullets:
                    with st.container(border=True):
                        col_o, col_i = st.columns(2)
                        with col_o:
                            st.caption("Original Bullet")
                            st.write(b.get("original_bullet", ""))
                        with col_i:
                            st.caption("Suggested Stronger Phrasing (No Fabricated Metrics)")
                            st.write(b.get("improved_bullet", ""))
                        st.caption(f"Rationale: {b.get('rationale', '')}")
            else:
                st.caption("No bullet improvement suggestions generated.")
    else:
        st.info("Click **Generate Project Recommendations & Resume Guidance** above.")


# ---------------------------------------------------------------------------
# PAGE 5: Company Research & Interview Round Prediction
# ---------------------------------------------------------------------------
elif page == NAV_PAGES[4]:
    _render_hero(
        "Company Research & Interview Round Prediction",
        "Live Google Search grounding when available, transparently separated from AI-generated industry estimates.",
    )

    enable_search = st.checkbox(
        "Enable Google Search Grounding (two-step verified lookup)",
        value=True,
        help="Requires a Gemini model/API tier supporting the Google Search grounding tool. Falls back transparently to an industry estimate if unavailable.",
    )

    if st.button("🔎 Research Company & Predict Interview Rounds", type="primary"):
        if _ready_for_analysis(require_resume_analysis=False):
            if not _has_api_key():
                st.error("Please configure GEMINI_API_KEY in `.env` or sidebar.")
            else:
                try:
                    sid = _ensure_session_saved()
                    ats = st.session_state.ats_result or {}
                    with st.spinner(f"Step 1/2: Researching hiring patterns for {st.session_state.company_name}..."):
                        research = research_company_hiring(
                            company_name=st.session_state.company_name.strip(),
                            job_role=st.session_state.job_role.strip(),
                            experience_level=st.session_state.experience_level,
                            enable_web_search=enable_search,
                            model=st.session_state.selected_model,
                            api_key=_active_api_key(),
                        )
                        st.session_state.company_research = research

                    with st.spinner("Step 2/2: Predicting likely interview rounds..."):
                        rounds = predict_interview_rounds(
                            company_name=st.session_state.company_name.strip(),
                            job_role=st.session_state.job_role.strip(),
                            experience_level=st.session_state.experience_level,
                            job_description=st.session_state.job_description.strip(),
                            company_research=research,
                            matching_skills=ats.get("matching_skills", []),
                            missing_skills=ats.get("missing_skills", []),
                            model=st.session_state.selected_model,
                            api_key=_active_api_key(),
                        )
                        st.session_state.interview_rounds = rounds
                        save_company_research(sid, research, rounds)

                    st.success("Company research and interview round predictions updated!")
                except (GeminiAPIError, ValueError) as exc:
                    st.error(str(exc))

    research = st.session_state.company_research
    rounds_data = st.session_state.interview_rounds

    if research:
        used_web = research.get("used_web_grounding", False)
        box_cls = "verified-box" if used_web else "disclaimer-box"
        st.markdown(
            f'<div class="{box_cls}"><b>Source Label:</b> {_esc(research.get("information_source"))} '
            f'| <b>Confidence:</b> {_esc(research.get("confidence_level"))} '
            f'| <b>Research Date:</b> {_esc(research.get("research_date", "N/A"))}<br/>'
            f'{_esc(research.get("transparency_note", ""))}</div>',
            unsafe_allow_html=True,
        )

        st.markdown(f"**Overview:** {research.get('overview', '')}")

        r1, r2 = st.columns(2)
        with r1:
            st.markdown("##### Common Recruitment Stages")
            for stage in research.get("common_recruitment_stages", []):
                st.markdown(f"- {stage}")
            st.markdown("##### Role-Specific Focus Topics")
            _render_chips(research.get("role_specific_topics", []), "chip-blue")
        with r2:
            st.markdown("##### Technical Assessment Patterns")
            for pat in research.get("technical_assessment_patterns", []):
                st.markdown(f"- {pat}")
            st.markdown(f"**Coding Assessment:** {research.get('coding_assessment_details', 'N/A')}")
            st.markdown(f"**Managerial Stage:** {research.get('managerial_interview_stage', 'N/A')}")
            st.markdown(f"**HR Stage:** {research.get('hr_interview_stage', 'N/A')}")

        if research.get("verified_facts") or research.get("ai_inferences"):
            vc, ic = st.columns(2)
            with vc:
                st.markdown("##### Verified Public Findings")
                for vf in research.get("verified_facts", []):
                    st.markdown(f"- ✅ {vf}")
            with ic:
                st.markdown("##### AI-Generated Inferences / Estimates")
                for ai_inf in research.get("ai_inferences", []):
                    st.markdown(f"- 🤖 {ai_inf}")

        if research.get("sources"):
            with st.expander(f"🔗 Public Sources Cited ({len(research['sources'])})"):
                for src in research["sources"]:
                    st.markdown(f"- [{src.get('title', 'Source')}]({src.get('url', '#')})")

    if rounds_data:
        st.divider()
        st.subheader(f"Predicted Interview Rounds ({rounds_data.get('estimated_total_rounds', 0)} Rounds)")
        st.caption(f"Basis: **{rounds_data.get('prediction_basis', 'Industry Estimate')}**")

        for rnd in rounds_data.get("rounds", []):
            with st.expander(
                f"Round {rnd.get('round_number')}: {rnd.get('round_name')} · "
                f"Difficulty: {rnd.get('difficulty_level')} · Confidence: {rnd.get('confidence_level')}",
                expanded=True,
            ):
                basis = rnd.get("source_basis", "AI-Generated Industry Estimate")
                chip_cls = "chip-match" if "verified" in basis.lower() else "chip-amber"
                st.markdown(f'<span class="chip {chip_cls}">{_esc(basis)}</span>', unsafe_allow_html=True)
                st.markdown(f"**Purpose:** {rnd.get('purpose', '')}")
                st.markdown("**Important Topics:**")
                _render_chips(rnd.get("important_topics", []), "chip-purple")
                st.markdown("**Possible Questions:**")
                for pq in rnd.get("possible_questions", []):
                    st.markdown(f"- {pq}")
                st.info(f"**Preparation Strategy:** {rnd.get('preparation_strategy', '')}")
    elif not research:
        st.info("Click **Research Company & Predict Interview Rounds** above to begin.")


# ---------------------------------------------------------------------------
# PAGE 6: Interview Preparation (10 Categories)
# ---------------------------------------------------------------------------
elif page == NAV_PAGES[5]:
    _render_hero(
        "Personalized Interview Preparation",
        "Role- and resume-specific questions across all 10 technical, project, HR, and managerial categories.",
    )

    col_q1, col_q2 = st.columns([1, 2])
    with col_q1:
        q_per_cat = st.slider("Questions per category", min_value=1, max_value=3, value=2)
    with col_q2:
        st.caption(f"Generates **{q_per_cat * 10} total prioritized questions** across all 10 categories in a single optimized Gemini API call.")

    if st.button("🧠 Generate Personalized Question Bank", type="primary"):
        if _ready_for_analysis(require_resume_analysis=True):
            if not _has_api_key():
                st.error("Please configure GEMINI_API_KEY in `.env` or sidebar.")
            else:
                try:
                    sid = _ensure_session_saved()
                    with st.spinner("Generating prioritized 10-category interview question bank..."):
                        qbank = generate_interview_questions(
                            company_name=st.session_state.company_name.strip(),
                            job_role=st.session_state.job_role.strip(),
                            experience_level=st.session_state.experience_level,
                            job_description=st.session_state.job_description.strip(),
                            resume_analysis=st.session_state.resume_analysis,
                            interview_rounds=st.session_state.interview_rounds,
                            company_research=st.session_state.company_research,
                            questions_per_category=q_per_cat,
                            model=st.session_state.selected_model,
                            api_key=_active_api_key(),
                        )
                        _clear_mock_answer_inputs()
                        st.session_state.interview_questions = qbank
                        st.session_state.mock_custom_queue = []
                        st.session_state.mock_current_idx = 0
                        st.session_state.mock_last_eval = None
                        save_interview_questions(sid, qbank)
                    st.success(f"Generated {qbank['total_questions']} personalized interview questions!")
                except (GeminiAPIError, ValueError) as exc:
                    st.error(str(exc))

    qbank = st.session_state.interview_questions
    if qbank and qbank.get("questions"):
        if qbank.get("prioritization_notes"):
            st.markdown(
                f'<div class="info-box"><b>Prioritization Notes:</b> {_esc(qbank["prioritization_notes"])}</div>',
                unsafe_allow_html=True,
            )

        fc1, fc2 = st.columns([2, 1])
        with fc1:
            selected_cat = st.selectbox("Filter by Category", ["All Categories"] + QUESTION_CATEGORIES)
        with fc2:
            show_answers = st.toggle("Show Expected Answers & Explanations", value=True)

        filtered = (
            qbank["questions"]
            if selected_cat == "All Categories"
            else qbank.get("by_category", {}).get(selected_cat, [])
        )

        st.caption(f"Showing **{len(filtered)}** question(s).")
        for idx, item in enumerate(filtered, start=1):
            with st.expander(
                f"{idx}. [{item.get('category')}] {item.get('question')} "
                f"({item.get('difficulty')} · Priority: {item.get('relevance_priority', 'High')})",
                expanded=(idx <= 3),
            ):
                st.markdown(f"**Related Concept:** `{item.get('related_concept', 'General')}`")
                if show_answers:
                    st.markdown(f"**Expected Answer:**\n\n{item.get('expected_answer', '')}")
                    st.markdown(f"**Explanation:** {item.get('explanation', '')}")
                if item.get("follow_up_questions"):
                    st.markdown("**Likely Follow-Up Questions:**")
                    for fu in item["follow_up_questions"]:
                        st.markdown(f"- {fu}")

        st.download_button(
            "⬇️ Download Question Bank (JSON)",
            data=json.dumps(qbank, indent=2),
            file_name="interview_questions.json",
            mime="application/json",
        )
    else:
        st.info("Click **Generate Personalized Question Bank** above.")


# ---------------------------------------------------------------------------
# PAGE 7: AI Mock Interview
# ---------------------------------------------------------------------------
elif page == NAV_PAGES[6]:
    _render_hero(
        "AI Mock Interview Simulator",
        "Practice one question at a time with instant Gemini scoring (0–10), technical accuracy feedback, missing concepts, and model answers.",
    )

    qbank = st.session_state.interview_questions
    base_questions = list(qbank.get("questions", [])) if qbank else []
    questions_list = base_questions + list(st.session_state.mock_custom_queue or [])

    if not questions_list:
        st.warning("Generate your personalized question bank on **6. Interview Preparation** first, or ask a custom question below.")
        custom_cat = st.selectbox("Category", QUESTION_CATEGORIES)
        custom_q = st.text_input("Custom Interview Question", placeholder="e.g., Explain how RAG reduces hallucinations in LLMs.")
        if custom_q.strip():
            questions_list = [{"category": custom_cat, "question": custom_q.strip(), "difficulty": "Medium", "expected_answer": ""}]

    if questions_list:
        total_q = len(questions_list)
        idx = min(st.session_state.mock_current_idx, total_q - 1)
        current_q = questions_list[idx]

        # Progress bar using shared mock stats helper
        mock_stats = compute_mock_stats(st.session_state.mock_history)
        pc1, pc2, pc3 = st.columns(3)
        with pc1:
            _render_metric_card("Current Question", f"{idx + 1} / {total_q}", current_q.get("category", ""))
        with pc2:
            _render_metric_card("Answered", str(mock_stats["count"]), "Saved to SQLite", "blue")
        with pc3:
            _render_metric_card("Session Average", mock_stats["average_display"], "Out of 10", "emerald")

        st.progress(min(1.0, (idx + 1) / total_q))

        st.markdown(
            f'<div class="detail-card">'
            f'<span class="chip chip-purple">{_esc(current_q.get("category"))}</span> '
            f'<span class="chip chip-blue">{_esc(current_q.get("difficulty", "Medium"))}</span>'
            f'<h4 style="margin-top:0.65rem;font-size:1.15rem;">Q{idx + 1}: {_esc(current_q.get("question"))}</h4>'
            f'</div>',
            unsafe_allow_html=True,
        )

        answer_text = st.text_area(
            "Your Answer",
            key=f"mock_ans_{idx}",
            height=170,
            placeholder="Type your structured answer here as if speaking in the interview...",
        )

        bc1, bc2, bc3 = st.columns([1.4, 1, 1])
        with bc1:
            if st.button("✅ Submit Answer for AI Evaluation", type="primary", use_container_width=True):
                if not _has_api_key():
                    st.error("Please configure GEMINI_API_KEY in `.env` or sidebar.")
                elif not answer_text or len(answer_text.strip()) < 5:
                    st.warning("Please enter your answer before submitting.")
                else:
                    try:
                        with st.spinner("Evaluating your answer with Gemini..."):
                            ev = evaluate_interview_answer(
                                company_name=st.session_state.company_name or "Target Company",
                                job_role=st.session_state.job_role or "Target Role",
                                experience_level=st.session_state.experience_level,
                                category=current_q.get("category", "General"),
                                question=current_q.get("question", ""),
                                candidate_answer=answer_text,
                                expected_answer=current_q.get("expected_answer", ""),
                                model=st.session_state.selected_model,
                                api_key=_active_api_key(),
                            )
                            st.session_state.mock_last_eval = ev
                            attempt = {
                                "category": current_q.get("category", "General"),
                                "question": current_q.get("question", ""),
                                "expected_answer": current_q.get("expected_answer", ""),
                                "candidate_answer": answer_text,
                                "score": ev["score"],
                                "evaluation": ev,
                            }
                            st.session_state.mock_history.append(attempt)
                            if st.session_state.company_name and st.session_state.job_role and st.session_state.job_description:
                                sid = _ensure_session_saved()
                                save_mock_interview_attempt(
                                    sid,
                                    category=attempt["category"],
                                    question=attempt["question"],
                                    expected_answer=attempt["expected_answer"],
                                    candidate_answer=attempt["candidate_answer"],
                                    evaluation=ev,
                                )
                    except (GeminiAPIError, ValueError) as exc:
                        st.error(str(exc))

        with bc2:
            if st.button("⬅️ Previous Question", disabled=(idx == 0), use_container_width=True):
                st.session_state.mock_current_idx = max(0, idx - 1)
                st.session_state.mock_last_eval = None
                st.rerun()

        with bc3:
            if st.button("➡️ Next Question", disabled=(idx >= total_q - 1), use_container_width=True):
                st.session_state.mock_current_idx = min(total_q - 1, idx + 1)
                st.session_state.mock_last_eval = None
                st.rerun()

        # Display latest evaluation
        ev = st.session_state.mock_last_eval
        if ev:
            st.divider()
            st.subheader(f"Evaluation Result — {ev['score']}/10")
            ec1, ec2, ec3 = st.columns(3)
            with ec1:
                _render_metric_card("Overall Score", f"{ev['score']}/10", "", "")
            with ec2:
                _render_metric_card("Technical Accuracy", f"{ev['technical_accuracy_score']}/10", ev.get("technical_accuracy_feedback", ""), "blue")
            with ec3:
                _render_metric_card("Conceptual Depth", f"{ev['conceptual_understanding_score']}/10", ev.get("conceptual_understanding_feedback", ""), "emerald")

            st.markdown(f'<div class="info-box"><b>Coaching Feedback:</b> {_esc(ev.get("overall_feedback", ""))}</div>', unsafe_allow_html=True)

            sc1, sc2 = st.columns(2)
            with sc1:
                st.markdown("##### ✅ What You Got Right")
                for s in ev.get("strengths", []):
                    st.markdown(f"- {s}")
            with sc2:
                st.markdown("##### ⚠️ Missing Concepts")
                for m in ev.get("missing_concepts", []):
                    st.markdown(f"- {m}")

            with st.expander("💡 View Suggested Improved Answer", expanded=True):
                st.write(ev.get("improved_answer", ""))

            if ev.get("follow_up_questions"):
                st.markdown("##### 🔄 Follow-Up Questions to Practice")
                for fu_idx, fu in enumerate(ev["follow_up_questions"]):
                    f_col1, f_col2 = st.columns([4, 1.3])
                    with f_col1:
                        st.markdown(f"- {fu}")
                    with f_col2:
                        if st.button("Practice Follow-Up", key=f"practice_fu_{idx}_{fu_idx}", use_container_width=True):
                            st.session_state.mock_custom_queue.append(
                                {
                                    "category": current_q.get("category", "General"),
                                    "question": fu,
                                    "difficulty": current_q.get("difficulty", "Medium"),
                                    "expected_answer": "",
                                }
                            )
                            st.session_state.mock_current_idx = len(base_questions) + len(st.session_state.mock_custom_queue) - 1
                            st.session_state.mock_last_eval = None
                            st.rerun()

    # End-of-session performance report
    if st.session_state.mock_history:
        st.divider()
        st.subheader("Mock Interview Progress & Performance Report")

        hist_df = pd.DataFrame(
            [
                {
                    "Q#": i + 1,
                    "Category": m["category"],
                    "Question": m["question"][:80] + ("..." if len(m["question"]) > 80 else ""),
                    "Score (/10)": m["score"],
                }
                for i, m in enumerate(st.session_state.mock_history)
            ]
        )
        ch1, ch2 = st.columns([1.3, 1])
        with ch1:
            st.dataframe(hist_df, use_container_width=True, hide_index=True)
        with ch2:
            cat_avg = hist_df.groupby("Category", as_index=False)["Score (/10)"].mean()
            fig_mock = px.bar(
                cat_avg,
                x="Score (/10)",
                y="Category",
                orientation="h",
                range_x=[0, 10],
                color="Score (/10)",
                color_continuous_scale=["#dc2626", "#f59e0b", "#059669"],
            )
            fig_mock.update_layout(height=260, showlegend=False, coloraxis_showscale=False, margin=dict(l=10, r=10, t=10, b=20))
            st.plotly_chart(fig_mock, use_container_width=True)

        if st.button("📝 Generate Final Mock Interview Performance Report", type="primary"):
            if not _has_api_key():
                st.error("Please configure GEMINI_API_KEY in `.env` or sidebar.")
            else:
                try:
                    with st.spinner("Summarizing your mock interview performance..."):
                        summary = generate_mock_interview_summary(
                            company_name=st.session_state.company_name or "Target Company",
                            job_role=st.session_state.job_role or "Target Role",
                            experience_level=st.session_state.experience_level,
                            mock_history=st.session_state.mock_history,
                            model=st.session_state.selected_model,
                            api_key=_active_api_key(),
                        )
                        st.session_state.mock_summary = summary
                        if st.session_state.active_session_id:
                            save_mock_summary(
                                st.session_state.active_session_id,
                                average_score=summary["average_score"],
                                total_questions=summary["total_questions"],
                                summary=summary,
                            )
                    st.success("Mock interview performance report generated!")
                except (GeminiAPIError, ValueError) as exc:
                    st.error(str(exc))

        ms = st.session_state.mock_summary
        if ms:
            st.markdown(f'<div class="verified-box"><b>Overall Verdict:</b> {_esc(ms.get("overall_verdict", ""))}</div>', unsafe_allow_html=True)
            mc1, mc2 = st.columns(2)
            with mc1:
                st.markdown("##### Strongest Areas")
                for item in ms.get("strongest_areas", []):
                    st.markdown(f"- {item}")
            with mc2:
                st.markdown("##### Areas to Improve")
                for item in ms.get("areas_to_improve", []):
                    st.markdown(f"- {item}")
            st.markdown("##### Recommended Next Steps")
            for item in ms.get("recommended_next_steps", []):
                st.markdown(f"- {item}")


# ---------------------------------------------------------------------------
# PAGE 8: Final Job Readiness Report (PDF Export)
# ---------------------------------------------------------------------------
elif page == NAV_PAGES[7]:
    _render_hero(
        "Final Job Readiness Report",
        "Consolidated executive report combining resume insights, ATS breakdown, future projects, company research, interview questions, and mock scores — exportable as a polished PDF.",
    )

    comp = compute_report_completeness(
        resume_text=st.session_state.resume_text,
        resume_analysis=st.session_state.resume_analysis,
        ats_result=st.session_state.ats_result,
        project_recommendations=st.session_state.project_recommendations,
        company_research=st.session_state.company_research,
        interview_rounds=st.session_state.interview_rounds,
        interview_questions=st.session_state.interview_questions,
        mock_history=st.session_state.mock_history,
    )
    st.markdown(
        f"**Report Completeness:** {comp['completed']}/{comp['total']} sections completed "
        f"(**{comp['percent']}%**)"
    )
    st.progress(comp["ratio"])

    # Preview status cards — NEVER display 0 when a module has not been run yet
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        _render_metric_card(
            "ATS Score",
            f"{st.session_state.ats_result['total_score']:.1f}/100" if st.session_state.ats_result else "Pending",
            st.session_state.ats_result.get("fit_label", "") if st.session_state.ats_result else "Not run yet",
        )
    with c2:
        proj_recs = (st.session_state.project_recommendations or {}).get("recommended_projects")
        _render_metric_card(
            "Future Projects",
            str(len(proj_recs)) if st.session_state.project_recommendations else "Pending",
            "Portfolio roadmap" if st.session_state.project_recommendations else "Not run yet",
            "blue",
        )
    with c3:
        rounds_list = (st.session_state.interview_rounds or {}).get("rounds")
        _render_metric_card(
            "Predicted Rounds",
            str(len(rounds_list)) if rounds_list else "Pending",
            "Hiring stages" if rounds_list else "Research pending",
            "amber",
        )
    with c4:
        mock_stats = compute_mock_stats(st.session_state.mock_history)
        _render_metric_card(
            "Mock Avg",
            mock_stats["average_display"],
            f"{mock_stats['count']} answered" if mock_stats["count"] else "Not started yet",
            "emerald",
        )

    # Clear section-by-section status table
    status_df = pd.DataFrame(
        [
            {"Section": name, "Status": "✅ Completed" if ok else "⏳ Pending"}
            for name, ok in comp["sections"]
        ]
    )
    with st.expander("View Report Section Checklist", expanded=bool(comp["pending_names"])):
        st.dataframe(status_df, use_container_width=True, hide_index=True)

    if st.button("📄 Generate Downloadable PDF Report", type="primary"):
        session_info = {
            "company_name": st.session_state.company_name or "Target Company",
            "job_role": st.session_state.job_role or "Target Role",
            "experience_level": st.session_state.experience_level,
            "resume_text": st.session_state.resume_text,
            "candidate_name": (st.session_state.resume_analysis or {}).get("candidate_name", "Candidate"),
        }
        try:
            with st.spinner("Rendering professional PDF report with ReportLab..."):
                pdf_path = generate_final_pdf_report(
                    session_info=session_info,
                    resume_analysis=st.session_state.resume_analysis,
                    ats_result=st.session_state.ats_result,
                    project_recommendations=st.session_state.project_recommendations,
                    company_research=st.session_state.company_research,
                    interview_rounds=st.session_state.interview_rounds,
                    interview_questions=st.session_state.interview_questions,
                    mock_history=st.session_state.mock_history,
                    mock_summary=st.session_state.mock_summary,
                )
                st.session_state.latest_pdf_path = str(pdf_path)
            st.success(f"PDF Report generated successfully: `{pdf_path.name}`")
        except Exception as exc:
            st.error(f"PDF generation failed: {exc}")

    if st.session_state.latest_pdf_path and Path(st.session_state.latest_pdf_path).exists():
        pdf_file = Path(st.session_state.latest_pdf_path)
        st.download_button(
            label=f"⬇️ Download {pdf_file.name}",
            data=pdf_file.read_bytes(),
            file_name=pdf_file.name,
            mime="application/pdf",
            type="primary",
        )

    # Interactive on-screen preview summary
    st.divider()
    st.subheader("On-Screen Executive Preview")
    if st.session_state.resume_analysis:
        st.markdown(f"**Candidate Summary:** {st.session_state.resume_analysis.get('candidate_profile_summary', '')}")
    if st.session_state.ats_result:
        st.markdown(f"**Matching Skills:** {', '.join(st.session_state.ats_result.get('matching_skills', [])) or 'None'}")
        st.markdown(f"**Missing Skills:** {', '.join(st.session_state.ats_result.get('missing_skills', [])) or 'None'}")
        st.caption(st.session_state.ats_result.get("disclaimer", ""))
    if st.session_state.project_recommendations:
        st.markdown("**Top Suggested Future Projects (do not list as completed):**")
        for p in st.session_state.project_recommendations.get("recommended_projects", [])[:5]:
            st.markdown(f"- {p.get('title')} ({p.get('difficulty')})")
    if st.session_state.company_research:
        st.markdown(f"**Hiring Research Basis:** {st.session_state.company_research.get('information_source')}")
    if st.session_state.mock_summary:
        st.markdown(f"**Mock Interview Verdict:** {st.session_state.mock_summary.get('overall_verdict')}")
