"""Resume guidance and future project recommendation module.

Priority 4 guarantees:
- Recommends projects tied directly to the exact job description and missing skills.
- Prioritizes existing resume projects separately BEFORE suggested future projects.
- Enforces strict honesty: never claims an uncompleted project is completed.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from utils.gemini_client import generate_structured_json
from utils.prompt_templates import PROJECT_RECOMMENDATION_PROMPT


class RecommendedProject(BaseModel):
    title: str = Field(default="")
    status: str = Field(default="Suggested Future Project — Do Not List as Completed")
    jd_gaps_addressed: list[str] = Field(default_factory=list)
    relevance_to_role: str = Field(default="")
    problem_statement: str = Field(default="")
    technologies_required: list[str] = Field(default_factory=list)
    skills_demonstrated: list[str] = Field(default_factory=list)
    main_features: list[str] = Field(default_factory=list)
    difficulty: str = Field(default="Intermediate")
    resume_description_template: str = Field(default="")


class ExistingProjectHighlight(BaseModel):
    project_title: str = Field(default="")
    status: str = Field(default="Existing Resume Project (Completed)")
    why_highlight: str = Field(default="")
    improvement_tip: str = Field(default="")


class BulletImprovement(BaseModel):
    original_bullet: str = Field(default="")
    improved_bullet: str = Field(default="")
    rationale: str = Field(default="")


class ProjectPriority(BaseModel):
    rank: int = Field(default=1)
    project_or_focus: str = Field(default="")
    project_type: str = Field(default="Suggested Future Project")
    reason: str = Field(default="")


class SkillLearningItem(BaseModel):
    skill: str = Field(default="")
    priority: str = Field(default="High")
    recommended_action: str = Field(default="")


class ProjectGuidanceSchema(BaseModel):
    recommended_projects: list[RecommendedProject] = Field(default_factory=list)
    existing_projects_to_highlight: list[ExistingProjectHighlight] = Field(default_factory=list)
    project_priority_order: list[ProjectPriority] = Field(default_factory=list)
    technical_skills_to_emphasize: list[str] = Field(default_factory=list)
    missing_skills_to_learn: list[SkillLearningItem] = Field(default_factory=list)
    resume_bullet_improvements: list[BulletImprovement] = Field(default_factory=list)
    honesty_notice: str = Field(
        default=(
            "Suggested future projects are learning roadmap items ONLY. "
            "Do NOT list any suggested project on your resume until you have "
            "personally built, tested, and verified it."
        )
    )


def generate_project_guidance(
    *,
    resume_analysis: dict[str, Any],
    company_name: str,
    job_role: str,
    job_description: str,
    experience_level: str,
    matching_skills: list[str],
    missing_skills: list[str],
    related_skills: list[str] | None = None,
    missing_keywords: list[str] | None = None,
    model: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Generate JD-targeted project recommendations and honest resume guidance."""
    skills_context = list(matching_skills)
    if related_skills:
        skills_context.append(f"(Related/adjacent: {', '.join(related_skills)})")

    gap_context = list(missing_skills)
    if missing_keywords:
        gap_context.append(f"(Domain keywords to address: {', '.join(missing_keywords[:12])})")

    prompt = PROJECT_RECOMMENDATION_PROMPT.format(
        company_name=company_name,
        job_role=job_role,
        experience_level=experience_level,
        matching_skills=", ".join(skills_context) or "None identified",
        missing_skills=", ".join(gap_context) or "None identified",
        resume_json=json.dumps(resume_analysis, indent=2)[:8000],
        job_description=job_description[:6000],
    )

    result = generate_structured_json(
        prompt,
        ProjectGuidanceSchema,
        model=model,
        api_key=api_key,
        system_instruction=(
            "You are a career mentor who enforces strict resume integrity. "
            "Tie every suggested project directly to the exact job description and missing skills. "
            "Always separate existing completed resume projects from suggested future projects."
        ),
        temperature=0.3,
    )

    # Guarantee explicit integrity status labels
    for proj in result.get("recommended_projects", []):
        proj["status"] = "Suggested Future Project — Do Not List as Completed"
        desc = (proj.get("resume_description_template") or "").strip()
        if desc and "after building" not in desc.lower() and "after completing" not in desc.lower():
            proj["resume_description_template"] = (
                f"[Use only after building & completing this project] {desc}"
            )

    for ex in result.get("existing_projects_to_highlight", []):
        ex["status"] = "Existing Resume Project"

    result["honesty_notice"] = (
        "Important Integrity Rule: Suggested future projects are portfolio recommendations "
        "ONLY. Never add an uncompleted project to your resume as completed experience."
    )
    return result
