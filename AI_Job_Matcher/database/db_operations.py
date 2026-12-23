"""CRUD operations for AI Job Matcher SQLite database.

Protects candidate data with cascade delete options and never stores API keys.
"""

from __future__ import annotations

import json
import uuid
from pathlib import Path
from typing import Any

from database.db_connection import get_connection, init_database


def _json_loads(raw: str | None, default: Any = None) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


def create_or_update_session(
    *,
    company_name: str,
    job_role: str,
    experience_level: str,
    job_description: str,
    resume_filename: str = "",
    resume_text: str = "",
    candidate_name: str = "",
    required_skills_input: str = "",
    session_id: int | None = None,
    db_path: Path | str | None = None,
) -> int:
    """Create a new candidate analysis session or update an existing one."""
    init_database(db_path)
    conn = get_connection(db_path)
    try:
        if session_id is not None:
            conn.execute(
                """
                UPDATE sessions
                SET candidate_name = ?,
                    resume_filename = ?,
                    resume_text = ?,
                    company_name = ?,
                    job_role = ?,
                    experience_level = ?,
                    job_description = ?,
                    required_skills_input = ?,
                    updated_at = datetime('now')
                WHERE id = ?
                """,
                (
                    candidate_name,
                    resume_filename,
                    resume_text,
                    company_name,
                    job_role,
                    experience_level,
                    job_description,
                    required_skills_input,
                    session_id,
                ),
            )
            conn.commit()
            return session_id

        session_uid = str(uuid.uuid4())
        cursor = conn.execute(
            """
            INSERT INTO sessions (
                session_uid, candidate_name, resume_filename, resume_text,
                company_name, job_role, experience_level, job_description, required_skills_input
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_uid,
                candidate_name,
                resume_filename,
                resume_text,
                company_name,
                job_role,
                experience_level,
                job_description,
                required_skills_input,
            ),
        )
        conn.commit()
        return int(cursor.lastrowid)
    finally:
        conn.close()


def _touch_session(conn, session_id: int) -> None:
    conn.execute("UPDATE sessions SET updated_at = datetime('now') WHERE id = ?", (session_id,))


def save_resume_analysis(
    session_id: int,
    analysis: dict[str, Any],
    candidate_name: str | None = None,
    db_path: Path | str | None = None,
) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO resume_analyses (session_id, analysis_json)
            VALUES (?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                analysis_json = excluded.analysis_json,
                created_at = datetime('now')
            """,
            (session_id, json.dumps(analysis)),
        )
        if candidate_name:
            conn.execute(
                "UPDATE sessions SET candidate_name = ?, updated_at = datetime('now') WHERE id = ?",
                (candidate_name, session_id),
            )
        else:
            _touch_session(conn, session_id)
        conn.commit()
    finally:
        conn.close()


def save_ats_score(
    session_id: int,
    ats_result: dict[str, Any],
    db_path: Path | str | None = None,
) -> None:
    breakdown = ats_result.get("category_scores", {})
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO ats_scores (
                session_id, total_score,
                technical_skills_score, keyword_match_score,
                project_experience_score, experience_requirements_score,
                education_requirements_score, structure_readability_score,
                details_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                total_score = excluded.total_score,
                technical_skills_score = excluded.technical_skills_score,
                keyword_match_score = excluded.keyword_match_score,
                project_experience_score = excluded.project_experience_score,
                experience_requirements_score = excluded.experience_requirements_score,
                education_requirements_score = excluded.education_requirements_score,
                structure_readability_score = excluded.structure_readability_score,
                details_json = excluded.details_json,
                created_at = datetime('now')
            """,
            (
                session_id,
                float(ats_result.get("total_score", 0.0)),
                float(breakdown.get("technical_skills", 0.0)),
                float(breakdown.get("keyword_match", 0.0)),
                float(breakdown.get("project_experience", 0.0)),
                float(breakdown.get("experience_requirements", 0.0)),
                float(breakdown.get("education_requirements", 0.0)),
                float(breakdown.get("structure_readability", 0.0)),
                json.dumps(ats_result),
            ),
        )
        _touch_session(conn, session_id)
        conn.commit()
    finally:
        conn.close()


def save_project_recommendations(
    session_id: int,
    recommendations: dict[str, Any],
    db_path: Path | str | None = None,
) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO project_recommendations (session_id, recommendations_json)
            VALUES (?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                recommendations_json = excluded.recommendations_json,
                created_at = datetime('now')
            """,
            (session_id, json.dumps(recommendations)),
        )
        _touch_session(conn, session_id)
        conn.commit()
    finally:
        conn.close()


def save_company_research(
    session_id: int,
    research: dict[str, Any],
    rounds: dict[str, Any] | None = None,
    db_path: Path | str | None = None,
) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO company_research (session_id, research_json, rounds_json)
            VALUES (?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                research_json = excluded.research_json,
                rounds_json = COALESCE(excluded.rounds_json, company_research.rounds_json),
                created_at = datetime('now')
            """,
            (session_id, json.dumps(research), json.dumps(rounds) if rounds else None),
        )
        _touch_session(conn, session_id)
        conn.commit()
    finally:
        conn.close()


def save_interview_questions(
    session_id: int,
    questions: dict[str, Any],
    db_path: Path | str | None = None,
) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO interview_questions (session_id, questions_json)
            VALUES (?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                questions_json = excluded.questions_json,
                created_at = datetime('now')
            """,
            (session_id, json.dumps(questions)),
        )
        _touch_session(conn, session_id)
        conn.commit()
    finally:
        conn.close()


def save_mock_interview_attempt(
    session_id: int,
    *,
    category: str,
    question: str,
    expected_answer: str,
    candidate_answer: str,
    evaluation: dict[str, Any],
    db_path: Path | str | None = None,
) -> int:
    conn = get_connection(db_path)
    try:
        cursor = conn.execute(
            """
            INSERT INTO mock_interviews (
                session_id, category, question, expected_answer,
                candidate_answer, score, evaluation_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                session_id,
                category,
                question,
                expected_answer,
                candidate_answer,
                float(evaluation.get("score", 0.0)),
                json.dumps(evaluation),
            ),
        )
        _touch_session(conn, session_id)
        conn.commit()
        return int(cursor.lastrowid)
    finally:
        conn.close()


def save_mock_summary(
    session_id: int,
    *,
    average_score: float,
    total_questions: int,
    summary: dict[str, Any],
    db_path: Path | str | None = None,
) -> None:
    conn = get_connection(db_path)
    try:
        conn.execute(
            """
            INSERT INTO mock_summaries (session_id, average_score, total_questions, summary_json)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(session_id) DO UPDATE SET
                average_score = excluded.average_score,
                total_questions = excluded.total_questions,
                summary_json = excluded.summary_json,
                created_at = datetime('now')
            """,
            (session_id, average_score, total_questions, json.dumps(summary)),
        )
        _touch_session(conn, session_id)
        conn.commit()
    finally:
        conn.close()


def list_sessions(limit: int = 50, db_path: Path | str | None = None) -> list[dict[str, Any]]:
    """List past analysis sessions ordered by most recently updated."""
    init_database(db_path)
    conn = get_connection(db_path)
    try:
        rows = conn.execute(
            """
            SELECT
                s.id,
                s.candidate_name,
                s.resume_filename,
                s.company_name,
                s.job_role,
                s.experience_level,
                s.created_at,
                s.updated_at,
                a.total_score AS ats_score,
                (SELECT COUNT(*) FROM mock_interviews m WHERE m.session_id = s.id) AS mock_count,
                (SELECT AVG(m.score) FROM mock_interviews m WHERE m.session_id = s.id) AS mock_avg
            FROM sessions s
            LEFT JOIN ats_scores a ON a.session_id = s.id
            ORDER BY s.updated_at DESC, s.id DESC
            LIMIT ?
            """,
            (limit,),
        ).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def load_full_session(session_id: int, db_path: Path | str | None = None) -> dict[str, Any] | None:
    """Load a complete session with all linked analysis artifacts."""
    init_database(db_path)
    conn = get_connection(db_path)
    try:
        session_row = conn.execute("SELECT * FROM sessions WHERE id = ?", (session_id,)).fetchone()
        if not session_row:
            return None

        result: dict[str, Any] = {"session": dict(session_row)}

        ra = conn.execute(
            "SELECT analysis_json FROM resume_analyses WHERE session_id = ?", (session_id,)
        ).fetchone()
        result["resume_analysis"] = _json_loads(ra["analysis_json"]) if ra else None

        ats = conn.execute(
            "SELECT details_json FROM ats_scores WHERE session_id = ?", (session_id,)
        ).fetchone()
        result["ats_result"] = _json_loads(ats["details_json"]) if ats else None

        proj = conn.execute(
            "SELECT recommendations_json FROM project_recommendations WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        result["project_recommendations"] = _json_loads(proj["recommendations_json"]) if proj else None

        cr = conn.execute(
            "SELECT research_json, rounds_json FROM company_research WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        result["company_research"] = _json_loads(cr["research_json"]) if cr else None
        result["interview_rounds"] = _json_loads(cr["rounds_json"]) if cr else None

        iq = conn.execute(
            "SELECT questions_json FROM interview_questions WHERE session_id = ?", (session_id,)
        ).fetchone()
        result["interview_questions"] = _json_loads(iq["questions_json"]) if iq else None

        mocks = conn.execute(
            """
            SELECT id, category, question, expected_answer, candidate_answer, score, evaluation_json, created_at
            FROM mock_interviews
            WHERE session_id = ?
            ORDER BY id ASC
            """,
            (session_id,),
        ).fetchall()
        result["mock_history"] = [
            {
                "id": row["id"],
                "category": row["category"],
                "question": row["question"],
                "expected_answer": row["expected_answer"],
                "candidate_answer": row["candidate_answer"],
                "score": row["score"],
                "evaluation": _json_loads(row["evaluation_json"], {}),
                "created_at": row["created_at"],
            }
            for row in mocks
        ]

        ms = conn.execute(
            "SELECT summary_json FROM mock_summaries WHERE session_id = ?", (session_id,)
        ).fetchone()
        result["mock_summary"] = _json_loads(ms["summary_json"]) if ms else None

        return result
    finally:
        conn.close()


def delete_session(session_id: int, db_path: Path | str | None = None) -> bool:
    """Delete a single session and all linked data (CASCADE)."""
    conn = get_connection(db_path)
    try:
        cursor = conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        conn.commit()
        return cursor.rowcount > 0
    finally:
        conn.close()


def delete_all_data(db_path: Path | str | None = None) -> None:
    """Erase all stored candidate sessions and analysis records."""
    init_database(db_path)
    conn = get_connection(db_path)
    try:
        conn.execute("DELETE FROM sessions;")
        conn.commit()
    finally:
        conn.close()
