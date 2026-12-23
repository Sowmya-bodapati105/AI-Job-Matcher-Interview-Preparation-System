"""AI Mock Interview answer evaluator and session summary generator."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from utils.gemini_client import generate_structured_json
from utils.prompt_templates import ANSWER_EVALUATION_PROMPT, MOCK_SUMMARY_PROMPT


class AnswerEvaluationSchema(BaseModel):
    score: int = Field(default=0, ge=0, le=10)
    technical_accuracy_score: int = Field(default=0, ge=0, le=10)
    technical_accuracy_feedback: str = Field(default="")
    conceptual_understanding_score: int = Field(default=0, ge=0, le=10)
    conceptual_understanding_feedback: str = Field(default="")
    strengths: list[str] = Field(default_factory=list)
    missing_concepts: list[str] = Field(default_factory=list)
    improved_answer: str = Field(default="")
    follow_up_questions: list[str] = Field(default_factory=list)
    overall_feedback: str = Field(default="")


class MockSummarySchema(BaseModel):
    overall_verdict: str = Field(default="")
    strongest_areas: list[str] = Field(default_factory=list)
    areas_to_improve: list[str] = Field(default_factory=list)
    recommended_next_steps: list[str] = Field(default_factory=list)
    confidence_note: str = Field(default="")


def evaluate_interview_answer(
    *,
    company_name: str,
    job_role: str,
    experience_level: str,
    category: str,
    question: str,
    candidate_answer: str,
    expected_answer: str = "",
    model: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Evaluate a candidate's mock interview response using Gemini."""
    cleaned_answer = (candidate_answer or "").strip()
    if len(cleaned_answer) < 5:
        raise ValueError("Please provide a substantive answer (at least a few words) before submitting.")

    prompt = ANSWER_EVALUATION_PROMPT.format(
        company_name=company_name,
        job_role=job_role,
        experience_level=experience_level,
        category=category,
        question=question,
        expected_answer=expected_answer or "Not provided — evaluate against industry best practices.",
        candidate_answer=cleaned_answer[:5000],
    )

    result = generate_structured_json(
        prompt,
        AnswerEvaluationSchema,
        model=model,
        api_key=api_key,
        system_instruction=(
            "You are a constructive, fair senior interviewer. Score strictly and honestly "
            "from 0 to 10 based on technical accuracy and conceptual depth."
        ),
        temperature=0.2,
    )

    # Clamp scores defensively
    for key in ("score", "technical_accuracy_score", "conceptual_understanding_score"):
        result[key] = max(0, min(10, int(result.get(key, 0))))

    return result


def generate_mock_interview_summary(
    *,
    company_name: str,
    job_role: str,
    experience_level: str,
    mock_history: list[dict[str, Any]],
    model: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Generate a consolidated mock interview performance report."""
    if not mock_history:
        raise ValueError("Answer at least one mock interview question before generating a summary report.")

    scores = [float(item.get("score", 0.0)) for item in mock_history]
    avg_score = round(sum(scores) / len(scores), 2)

    compact_history = [
        {
            "category": item.get("category", ""),
            "question": item.get("question", ""),
            "score": item.get("score", 0),
            "missing_concepts": (item.get("evaluation") or {}).get("missing_concepts", []),
            "strengths": (item.get("evaluation") or {}).get("strengths", []),
        }
        for item in mock_history
    ]

    prompt = MOCK_SUMMARY_PROMPT.format(
        company_name=company_name,
        job_role=job_role,
        experience_level=experience_level,
        total_answered=len(mock_history),
        average_score=f"{avg_score:.1f}",
        history_json=json.dumps(compact_history, indent=2)[:8000],
    )

    summary = generate_structured_json(
        prompt,
        MockSummarySchema,
        model=model,
        api_key=api_key,
        temperature=0.25,
    )
    summary["average_score"] = avg_score
    summary["total_questions"] = len(mock_history)

    # Compute per-category averages deterministically
    cat_scores: dict[str, list[float]] = {}
    for item in mock_history:
        cat = item.get("category") or "General"
        cat_scores.setdefault(cat, []).append(float(item.get("score", 0.0)))
    summary["category_averages"] = {
        cat: round(sum(vals) / len(vals), 2) for cat, vals in cat_scores.items()
    }
    return summary
