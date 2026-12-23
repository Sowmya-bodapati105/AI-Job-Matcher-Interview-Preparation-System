"""Structured resume analysis module using Gemini API + deterministic date-based experience math.

Priority 2 guarantees:
- Distinguishes internships from full-time / part-time / contract employment.
- Calculates exact duration deterministically from parsed date ranges, merging
  overlapping intervals so concurrent roles are NOT double-counted.
- Explicitly excludes academic/personal projects from professional experience totals.
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Any

from pydantic import BaseModel, Field

from utils.gemini_client import generate_structured_json
from utils.helpers import deduplicate_strings
from utils.prompt_templates import RESUME_ANALYSIS_PROMPT

_MONTH_MAP = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_INTERNSHIP_KEYWORDS = ("intern", "internship", "trainee", "apprentice", "co-op", "coop")
_ACADEMIC_KEYWORDS = ("academic project", "coursework", "capstone", "final year project", "college project")


class EducationItem(BaseModel):
    degree: str = Field(default="")
    institution: str = Field(default="")
    graduation_year: str = Field(default="")
    score_or_gpa: str = Field(default="")
    details: str = Field(default="")


class WorkExperienceItem(BaseModel):
    role: str = Field(default="")
    company: str = Field(default="")
    duration: str = Field(default="")
    start_date: str = Field(default="")
    end_date: str = Field(default="")
    employment_type: str = Field(default="full_time")  # full_time | internship | part_time | contract | freelance
    is_internship: bool = Field(default=False)
    highlights: list[str] = Field(default_factory=list)
    technologies: list[str] = Field(default_factory=list)


class ProjectItem(BaseModel):
    title: str = Field(default="")
    project_type: str = Field(default="Personal/Academic")
    description: str = Field(default="")
    technologies: list[str] = Field(default_factory=list)
    highlights: list[str] = Field(default_factory=list)


class CertificationItem(BaseModel):
    name: str = Field(default="")
    issuer: str = Field(default="")
    date: str = Field(default="")


class ResumeAnalysisSchema(BaseModel):
    candidate_name: str = Field(default="")
    email: str = Field(default="")
    phone: str = Field(default="")
    location: str = Field(default="")
    links: list[str] = Field(default_factory=list)
    candidate_profile_summary: str = Field(default="")
    education: list[EducationItem] = Field(default_factory=list)
    technical_skills: list[str] = Field(default_factory=list)
    programming_languages: list[str] = Field(default_factory=list)
    frameworks_and_tools: list[str] = Field(default_factory=list)
    work_experience: list[WorkExperienceItem] = Field(default_factory=list)
    projects: list[ProjectItem] = Field(default_factory=list)
    certifications: list[CertificationItem] = Field(default_factory=list)
    achievements: list[str] = Field(default_factory=list)
    estimated_years_experience: float = Field(default=0.0)


def _parse_single_date(raw: str, *, is_end: bool = False) -> tuple[int, int] | None:
    """Parse a resume date string into (year, month) tuple."""
    if not raw:
        return None
    s = raw.strip().lower()
    if any(tok in s for tok in ("present", "current", "now", "ongoing", "till date", "to date")):
        today = dt.date.today()
        return (today.year, today.month)

    # Pattern: Month YYYY (e.g., "May 2024", "Sept. 2023")
    m = re.search(r"([a-z]{3,9})\.?\s*,?\s*(20\d{2}|19\d{2})", s)
    if m and m.group(1) in _MONTH_MAP:
        return (int(m.group(2)), _MONTH_MAP[m.group(1)])

    # Pattern: MM/YYYY or MM-YYYY
    m = re.search(r"\b(0?[1-9]|1[0-2])\s*[/\-]\s*(20\d{2}|19\d{2})\b", s)
    if m:
        return (int(m.group(2)), int(m.group(1)))

    # Pattern: YYYY/MM or YYYY-MM
    m = re.search(r"\b(20\d{2}|19\d{2})\s*[/\-]\s*(0?[1-9]|1[0-2])\b", s)
    if m:
        return (int(m.group(1)), int(m.group(2)))

    # Pattern: Year only (e.g., "2022")
    m = re.search(r"\b(20\d{2}|19\d{2})\b", s)
    if m:
        return (int(m.group(1)), 12 if is_end else 1)

    return None


def _parse_date_range(exp: dict[str, Any]) -> tuple[tuple[int, int], tuple[int, int]] | None:
    """Extract (start_ym, end_ym) from structured dates or duration text."""
    start_raw = (exp.get("start_date") or "").strip()
    end_raw = (exp.get("end_date") or "").strip()
    duration = (exp.get("duration") or "").strip()

    start_ym = _parse_single_date(start_raw, is_end=False) if start_raw else None
    end_ym = _parse_single_date(end_raw, is_end=True) if end_raw else None

    if (start_ym is None or end_ym is None) and duration:
        # Split on en-dash, em-dash, hyphen, or "to"
        parts = re.split(r"\s*(?:–|—|to|until|-)\s*", duration, maxsplit=1, flags=re.IGNORECASE)
        if len(parts) == 2:
            if start_ym is None:
                start_ym = _parse_single_date(parts[0], is_end=False)
            if end_ym is None:
                end_ym = _parse_single_date(parts[1], is_end=True)

    if start_ym is None or end_ym is None:
        return None
    if start_ym > end_ym:
        return None
    # Reject implausible far-future dates
    max_year = dt.date.today().year + 1
    if start_ym[0] > max_year or end_ym[0] > max_year:
        return None
    return start_ym, end_ym


def _ym_to_month_index(ym: tuple[int, int]) -> int:
    return ym[0] * 12 + (ym[1] - 1)


def _merge_intervals_months(intervals: list[tuple[int, int]]) -> int:
    """Merge overlapping inclusive month intervals and return unique total months."""
    if not intervals:
        return 0
    sorted_iv = sorted(intervals)
    merged: list[list[int]] = [[sorted_iv[0][0], sorted_iv[0][1]]]
    for start, end in sorted_iv[1:]:
        if start <= merged[-1][1] + 1:
            merged[-1][1] = max(merged[-1][1], end)
        else:
            merged.append([start, end])
    return sum((end - start + 1) for start, end in merged)


def _classify_experience_item(exp: dict[str, Any]) -> str:
    """Classify an experience entry deterministically as full_time, internship, or academic_project."""
    role = (exp.get("role") or "").lower()
    company = (exp.get("company") or "").lower()
    emp_type = (exp.get("employment_type") or "").lower().strip()
    combined = f"{role} {company}"

    # Exclude academic/coursework projects mistakenly placed under experience
    if any(kw in combined for kw in _ACADEMIC_KEYWORDS) and not company:
        return "academic_project"
    if emp_type == "internship" or exp.get("is_internship") or any(kw in role for kw in _INTERNSHIP_KEYWORDS):
        return "internship"
    if emp_type in {"part_time", "contract", "freelance"}:
        return emp_type
    return "full_time"


def compute_experience_breakdown(resume_analysis: dict[str, Any]) -> dict[str, Any]:
    """Deterministically calculate full-time vs internship experience from dates.

    Never counts academic/personal projects as professional experience, and merges
    overlapping date intervals so concurrent roles are not double-counted.
    """
    exp_items = resume_analysis.get("work_experience", []) or []

    full_time_intervals: list[tuple[int, int]] = []
    internship_intervals: list[tuple[int, int]] = []
    part_time_intervals: list[tuple[int, int]] = []

    full_time_roles: list[dict[str, Any]] = []
    internship_roles: list[dict[str, Any]] = []
    excluded_academic: list[str] = []
    undated_roles: list[str] = []

    for exp in exp_items:
        category = _classify_experience_item(exp)
        if category == "academic_project":
            excluded_academic.append(exp.get("role") or exp.get("company") or "Academic Entry")
            continue

        parsed_range = _parse_date_range(exp)
        months = 0
        if parsed_range:
            s_idx = _ym_to_month_index(parsed_range[0])
            e_idx = _ym_to_month_index(parsed_range[1])
            months = max(1, e_idx - s_idx + 1)
            if category == "internship":
                internship_intervals.append((s_idx, e_idx))
            elif category in {"part_time", "contract", "freelance"}:
                part_time_intervals.append((s_idx, e_idx))
            else:
                full_time_intervals.append((s_idx, e_idx))
        else:
            undated_roles.append(f"{exp.get('role', 'Role')} at {exp.get('company', 'Company')}")

        enriched = {
            **exp,
            "employment_type": category,
            "is_internship": (category == "internship"),
            "calculated_months": months,
            "date_parsed": bool(parsed_range),
        }
        if category == "internship":
            internship_roles.append(enriched)
        else:
            full_time_roles.append(enriched)

    ft_months = _merge_intervals_months(full_time_intervals)
    int_months = _merge_intervals_months(internship_intervals)
    pt_months = _merge_intervals_months(part_time_intervals)
    all_work_months = _merge_intervals_months(
        full_time_intervals + internship_intervals + part_time_intervals
    )

    # Full-time + part-time counted as professional years; internships tracked separately
    professional_months = _merge_intervals_months(full_time_intervals + part_time_intervals)
    ft_years = round(professional_months / 12.0, 2)
    int_years = round(int_months / 12.0, 2)
    total_years = round(all_work_months / 12.0, 2)

    duration_source = (
        "Deterministic Date-Range Calculation (overlapping intervals merged)"
        if (ft_months + int_months + pt_months) > 0
        else (
            "No dated employment found (projects excluded from experience)"
            if not undated_roles
            else "Dates missing on some roles — verify manually"
        )
    )

    return {
        "full_time_months": ft_months,
        "full_time_years": ft_years,
        "internship_months": int_months,
        "internship_years": int_years,
        "part_time_months": pt_months,
        "total_work_months": all_work_months,
        "total_work_years": total_years,
        "full_time_role_count": len(full_time_roles),
        "internship_role_count": len(internship_roles),
        "project_count_excluded": len(resume_analysis.get("projects", []) or []) + len(excluded_academic),
        "excluded_academic_entries": excluded_academic,
        "undated_roles": undated_roles,
        "full_time_roles": full_time_roles,
        "internship_roles": internship_roles,
        "duration_source": duration_source,
    }


def analyze_resume(
    resume_text: str,
    *,
    model: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Extract structured, strictly grounded JSON data from resume text via Gemini."""
    if not resume_text or len(resume_text.strip()) < 50:
        raise ValueError("Resume text is empty or too short for analysis.")

    prompt = RESUME_ANALYSIS_PROMPT.format(resume_text=resume_text)
    result = generate_structured_json(
        prompt,
        ResumeAnalysisSchema,
        model=model,
        api_key=api_key,
        system_instruction=(
            "You are a precision resume extraction engine. Never hallucinate or fabricate "
            "any skill, qualification, project, date, or metric absent from the resume. "
            "Never put academic or personal projects inside work_experience."
        ),
        temperature=0.0,
    )

    # Deduplicate skill lists cleanly
    result["technical_skills"] = deduplicate_strings(result.get("technical_skills", []))
    result["programming_languages"] = deduplicate_strings(result.get("programming_languages", []))
    result["frameworks_and_tools"] = deduplicate_strings(result.get("frameworks_and_tools", []))

    # Compute deterministic, non-overlapping full-time vs internship experience
    exp_breakdown = compute_experience_breakdown(result)
    result["experience_breakdown"] = exp_breakdown
    # Update work_experience with enriched classifications & calculated months
    result["work_experience"] = exp_breakdown["full_time_roles"] + exp_breakdown["internship_roles"]
    # Override LLM guess with deterministic duration whenever dates are available
    if exp_breakdown["total_work_months"] > 0 or not exp_breakdown["undated_roles"]:
        result["estimated_years_experience"] = exp_breakdown["full_time_years"]
    result["internship_years"] = exp_breakdown["internship_years"]
    result["total_work_years_including_internships"] = exp_breakdown["total_work_years"]

    # Build a unified flat list of all candidate skills explicitly found
    all_skills = deduplicate_strings(
        result["technical_skills"]
        + result["programming_languages"]
        + result["frameworks_and_tools"]
        + [tech for exp in result.get("work_experience", []) for tech in exp.get("technologies", [])]
        + [tech for proj in result.get("projects", []) for tech in proj.get("technologies", [])]
    )
    result["all_skills_flat"] = all_skills
    return result
