"""Shared validation, text processing, JSON parsing, and FAISS helper utilities."""

from __future__ import annotations

import json
import re
from typing import Any

from config import MAX_JD_TEXT_CHARS, MAX_PDF_SIZE_MB, MAX_RESUME_TEXT_CHARS, MIN_RESUME_TEXT_LENGTH


def clean_text(text: str) -> str:
    """Normalize whitespace and strip null/control characters from extracted text."""
    if not text:
        return ""
    cleaned = text.replace("\x00", " ").replace("\r\n", "\n").replace("\r", "\n")
    cleaned = re.sub(r"[ \t]+", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def truncate_text(text: str, max_chars: int) -> str:
    """Safely truncate text to protect token budgets without crashing."""
    text = text or ""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rsplit(" ", 1)[0] + "\n\n[Truncated for length]"


def parse_skills_input(raw_skills: str) -> list[str]:
    """Parse comma-, semicolon-, or newline-separated skill input into unique strings."""
    if not raw_skills or not raw_skills.strip():
        return []
    parts = re.split(r"[,;\n|]+", raw_skills)
    seen: set[str] = set()
    result: list[str] = []
    for part in parts:
        skill = part.strip()
        if not skill:
            continue
        key = skill.lower()
        if key not in seen:
            seen.add(key)
            result.append(skill)
    return result


def validate_uploaded_pdf(file_name: str, file_bytes: bytes | None) -> tuple[bool, str]:
    """Validate an uploaded PDF resume before parsing."""
    if not file_name:
        return False, "Please upload a PDF resume file."
    if not file_name.lower().endswith(".pdf"):
        return False, "Invalid file type. Only PDF (.pdf) resumes are supported."
    if not file_bytes:
        return False, "The uploaded PDF file appears to be empty."
    size_mb = len(file_bytes) / (1024 * 1024)
    if size_mb > MAX_PDF_SIZE_MB:
        return False, f"PDF size ({size_mb:.1f} MB) exceeds the {MAX_PDF_SIZE_MB} MB limit."
    if not file_bytes[:1024].lstrip().startswith(b"%PDF"):
        return False, "The uploaded file does not appear to be a valid PDF document."
    return True, ""


def validate_job_inputs(
    company_name: str,
    job_role: str,
    job_description: str,
    experience_level: str,
    resume_text: str | None = None,
) -> tuple[bool, list[str]]:
    """Validate user inputs before running analysis modules."""
    errors: list[str] = []
    if not company_name or len(company_name.strip()) < 2:
        errors.append("Company Name must be at least 2 characters.")
    if not job_role or len(job_role.strip()) < 2:
        errors.append("Job Role / Designation must be at least 2 characters.")
    if not job_description or len(job_description.strip()) < 50:
        errors.append("Job Description must be at least 50 characters for accurate matching.")
    elif len(job_description) > MAX_JD_TEXT_CHARS:
        errors.append(
            f"Job Description exceeds {MAX_JD_TEXT_CHARS:,} characters. Please trim extra boilerplate."
        )
    if not experience_level or not experience_level.strip():
        errors.append("Please select an Experience Level.")
    if resume_text is not None:
        if len(resume_text.strip()) < MIN_RESUME_TEXT_LENGTH:
            errors.append(
                "Extracted resume text is too short. Ensure your PDF contains selectable text (not just a scanned image)."
            )
        elif len(resume_text) > MAX_RESUME_TEXT_CHARS:
            # Soft handled via truncation downstream, not a hard block
            pass
    return (len(errors) == 0), errors


def extract_json_from_text(raw_text: str) -> Any:
    """Robustly parse JSON from an LLM response, handling markdown fences."""
    if not raw_text or not raw_text.strip():
        raise ValueError("Empty response received when JSON was expected.")

    text = raw_text.strip()
    # Direct parse attempt
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Strip ```json ... ``` fences
    fenced = re.search(r"```(?:json)?\s*([\s\S]*?)```", text, flags=re.IGNORECASE)
    if fenced:
        try:
            return json.loads(fenced.group(1).strip())
        except json.JSONDecodeError:
            pass

    # Extract outermost JSON object or array
    obj_start, obj_end = text.find("{"), text.rfind("}")
    arr_start, arr_end = text.find("["), text.rfind("]")

    candidates: list[str] = []
    if obj_start != -1 and obj_end > obj_start:
        candidates.append(text[obj_start : obj_end + 1])
    if arr_start != -1 and arr_end > arr_start:
        candidates.append(text[arr_start : arr_end + 1])

    for candidate in sorted(candidates, key=len, reverse=True):
        try:
            return json.loads(candidate)
        except json.JSONDecodeError:
            continue

    raise ValueError("Could not parse valid JSON from model response.")


def safe_list(value: Any) -> list[Any]:
    """Ensure a value is a list."""
    if isinstance(value, list):
        return value
    if value is None or value == "":
        return []
    return [value]


def normalize_skill_token(skill: str) -> str:
    """Normalize skill strings for deterministic comparison."""
    s = skill.lower().strip()
    s = re.sub(r"[^a-z0-9+#.\s-]", " ", s)
    s = re.sub(r"\s+", " ", s)
    return s.strip()


def sanitize_filename(name: str) -> str:
    """Convert arbitrary text into a safe Windows/POSIX filename segment."""
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", (name or "report").strip())
    return cleaned.strip("_")[:60] or "report"


def deduplicate_strings(items: list[str]) -> list[str]:
    """Case-insensitively deduplicate a list of strings while preserving order."""
    seen: set[str] = set()
    output: list[str] = []
    for item in items:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if not cleaned:
            continue
        key = normalize_skill_token(cleaned)
        if key and key not in seen:
            seen.add(key)
            output.append(cleaned)
    return output


def compute_mock_stats(mock_history: list[dict[str, Any]] | None) -> dict[str, Any]:
    """Compute consistent mock interview statistics across UI and PDF report."""
    history = mock_history or []
    count = len(history)
    if count == 0:
        return {
            "count": 0,
            "average_score": None,
            "average_display": "Pending",
            "category_averages": {},
        }
    scores = [float(item.get("score", 0.0)) for item in history]
    avg = round(sum(scores) / count, 2)
    cat_map: dict[str, list[float]] = {}
    for item in history:
        cat = item.get("category") or "General"
        cat_map.setdefault(cat, []).append(float(item.get("score", 0.0)))
    return {
        "count": count,
        "average_score": avg,
        "average_display": f"{avg:.1f}/10",
        "category_averages": {c: round(sum(v) / len(v), 2) for c, v in cat_map.items()},
    }


def compute_report_completeness(
    *,
    resume_text: str = "",
    resume_analysis: dict[str, Any] | None = None,
    ats_result: dict[str, Any] | None = None,
    project_recommendations: dict[str, Any] | None = None,
    company_research: dict[str, Any] | None = None,
    interview_rounds: dict[str, Any] | None = None,
    interview_questions: dict[str, Any] | None = None,
    mock_history: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Single source of truth for report & workflow completeness."""
    sections = [
        ("Resume PDF Uploaded", bool((resume_text or "").strip())),
        ("Resume Analysis", bool(resume_analysis)),
        ("ATS Score", bool(ats_result)),
        ("Resume Guidance", bool(project_recommendations)),
        ("Company Research", bool(company_research)),
        (
            "Interview Rounds",
            bool(interview_rounds and (interview_rounds.get("rounds") or [])),
        ),
        (
            "Interview Questions",
            bool(interview_questions and (interview_questions.get("questions") or [])),
        ),
        ("Mock Interview", bool(mock_history and len(mock_history) > 0)),
    ]
    completed = sum(1 for _, ok in sections if ok)
    total = len(sections)
    return {
        "completed": completed,
        "total": total,
        "ratio": completed / total if total else 0.0,
        "percent": round((completed / total) * 100) if total else 0,
        "sections": sections,
        "pending_names": [name for name, ok in sections if not ok],
    }
