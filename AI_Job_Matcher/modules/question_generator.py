"""Personalized 10-category interview question generator.

Priority 5 guarantees:
- Anchors questions to resume content, exact JD requirements, AND company research topics/rounds.
- Avoids generic filler questions unrelated to the target role.
- Accurate category bucketing across all 10 required categories.
"""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from config import QUESTION_CATEGORIES
from utils.gemini_client import generate_structured_json
from utils.prompt_templates import QUESTION_GENERATOR_PROMPT

# Exact ordered keyword rules for safe category normalization (prevents mis-bucketing)
_CATEGORY_MATCH_RULES: list[tuple[str, list[str]]] = [
    ("RAG and LLM Questions", ["rag", "llm", "retrieval", "large language"]),
    ("Deep Learning Questions", ["deep learning", "neural network", "cnn", "rnn", "transformer"]),
    ("Machine Learning Questions", ["machine learning", "ml "]),
    ("Generative AI Questions", ["generative ai", "genai", "gen ai", "agent", "prompt"]),
    ("Project-Based Questions", ["project-based", "project based", "project"]),
    ("Python Technical Questions", ["python"]),
    ("SQL Questions", ["sql", "database"]),
    ("Coding Questions", ["coding", "algorithm", "dsa", "leetcode"]),
    ("Managerial Questions", ["managerial", "leadership", "system ownership"]),
    ("HR Questions", ["hr", "behavioral", "culture"]),
]


def _normalize_category(raw_category: str) -> str:
    raw = (raw_category or "").strip().lower()
    for canonical in QUESTION_CATEGORIES:
        if raw == canonical.lower():
            return canonical
    for canonical, keywords in _CATEGORY_MATCH_RULES:
        if any(kw in raw for kw in keywords):
            return canonical
    return "Python Technical Questions"


class InterviewQuestionItem(BaseModel):
    category: str = Field(default="")
    question: str = Field(default="")
    difficulty: str = Field(default="Medium")
    relevance_priority: str = Field(default="High")
    expected_answer: str = Field(default="")
    explanation: str = Field(default="")
    related_concept: str = Field(default="")
    follow_up_questions: list[str] = Field(default_factory=list)


class QuestionBankSchema(BaseModel):
    questions: list[InterviewQuestionItem] = Field(default_factory=list)
    prioritization_notes: str = Field(default="")


def generate_interview_questions(
    *,
    company_name: str,
    job_role: str,
    experience_level: str,
    job_description: str,
    resume_analysis: dict[str, Any] | None = None,
    interview_rounds: dict[str, Any] | None = None,
    company_research: dict[str, Any] | None = None,
    questions_per_category: int = 2,
    model: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Generate role-, resume-, and company-research-specific questions across 10 categories."""
    q_per_cat = max(1, min(4, int(questions_per_category)))

    resume_info = resume_analysis or {}
    resume_summary = json.dumps(
        {
            "summary": resume_info.get("candidate_profile_summary", ""),
            "skills": resume_info.get("all_skills_flat", [])[:35],
            "projects": [
                {
                    "title": p.get("title", ""),
                    "description": p.get("description", ""),
                    "technologies": p.get("technologies", []),
                }
                for p in resume_info.get("projects", [])[:5]
            ],
            "experience": [
                {
                    "role": e.get("role", ""),
                    "company": e.get("company", ""),
                    "employment_type": e.get("employment_type", "internship" if e.get("is_internship") else "full_time"),
                    "technologies": e.get("technologies", []),
                }
                for e in resume_info.get("work_experience", [])[:4]
            ],
        },
        indent=2,
    )

    rounds_list = (interview_rounds or {}).get("rounds", [])
    research_topics = (company_research or {}).get("role_specific_topics", [])
    research_basis = (company_research or {}).get("information_source", "")
    rounds_parts: list[str] = []
    if rounds_list:
        rounds_parts.append(
            "Rounds: " + "; ".join(f"R{r.get('round_number')}: {r.get('round_name')}" for r in rounds_list)
        )
    if research_topics:
        rounds_parts.append(f"Research focus topics ({research_basis}): {', '.join(research_topics[:12])}")
    rounds_summary = (
        " | ".join(rounds_parts)
        if rounds_parts
        else "Standard screening, technical, coding, project deep-dive, HR/managerial rounds"
    )

    prompt = QUESTION_GENERATOR_PROMPT.format(
        company_name=company_name,
        job_role=job_role,
        experience_level=experience_level,
        rounds_summary=rounds_summary,
        resume_summary=resume_summary[:4500],
        jd_excerpt=job_description[:4500],
        questions_per_category=q_per_cat,
    )

    result = generate_structured_json(
        prompt,
        QuestionBankSchema,
        model=model,
        api_key=api_key,
        system_instruction=(
            "You are a senior technical interviewer. Tailor every single question to the "
            "job description, role, company research topics, and actual candidate resume. "
            "Avoid generic filler questions and never invent resume projects."
        ),
        temperature=0.3,
    )

    by_category: dict[str, list[dict[str, Any]]] = {cat: [] for cat in QUESTION_CATEGORIES}
    for item in result.get("questions", []):
        matched_cat = _normalize_category(item.get("category", ""))
        item["category"] = matched_cat
        by_category[matched_cat].append(item)

    return {
        "questions": result.get("questions", []),
        "by_category": by_category,
        "prioritization_notes": result.get("prioritization_notes", ""),
        "categories": QUESTION_CATEGORIES,
        "total_questions": len(result.get("questions", [])),
    }
