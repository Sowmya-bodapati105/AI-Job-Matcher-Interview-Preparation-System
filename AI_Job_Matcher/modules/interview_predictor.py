"""Interview round prediction module based on company research and JD."""

from __future__ import annotations

import json
from typing import Any

from pydantic import BaseModel, Field

from utils.gemini_client import generate_structured_json
from utils.prompt_templates import INTERVIEW_PREDICTION_PROMPT


class PredictedRound(BaseModel):
    round_number: int = Field(default=1)
    round_name: str = Field(default="")
    source_basis: str = Field(default="AI-Generated Industry Estimate")
    purpose: str = Field(default="")
    possible_questions: list[str] = Field(default_factory=list)
    important_topics: list[str] = Field(default_factory=list)
    difficulty_level: str = Field(default="Medium")
    preparation_strategy: str = Field(default="")
    confidence_level: str = Field(default="Medium")


class InterviewPredictionSchema(BaseModel):
    estimated_total_rounds: int = Field(default=4)
    prediction_basis: str = Field(default="AI-Generated Industry Estimate")
    summary: str = Field(default="")
    rounds: list[PredictedRound] = Field(default_factory=list)
    disclaimer: str = Field(
        default=(
            "Predicted rounds are estimates based on available public data and standard "
            "industry patterns. Actual hiring processes may differ."
        )
    )


def predict_interview_rounds(
    *,
    company_name: str,
    job_role: str,
    experience_level: str,
    job_description: str,
    company_research: dict[str, Any] | None = None,
    matching_skills: list[str] | None = None,
    missing_skills: list[str] | None = None,
    model: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Estimate likely interview rounds with purpose, topics, strategy, and confidence."""
    research_payload = company_research or {
        "information_source": "General Industry-Based Estimate (No Verified Company-Specific Data)",
        "used_web_grounding": False,
    }

    prompt = INTERVIEW_PREDICTION_PROMPT.format(
        company_name=company_name,
        job_role=job_role,
        experience_level=experience_level,
        company_research_json=json.dumps(research_payload, indent=2)[:6000],
        missing_skills=", ".join(missing_skills or []) or "None identified",
        matching_skills=", ".join(matching_skills or []) or "None identified",
        job_description=job_description[:5000],
    )

    result = generate_structured_json(
        prompt,
        InterviewPredictionSchema,
        model=model,
        api_key=api_key,
        system_instruction=(
            "You predict realistic interview stages. Never claim unverified estimates "
            "are confirmed company policy. Clearly label source_basis for every round."
        ),
        temperature=0.25,
    )

    used_grounding = bool(research_payload.get("used_web_grounding"))
    if not used_grounding:
        result["prediction_basis"] = "AI-Generated Industry Estimate (No Verified Company Data)"
        for rnd in result.get("rounds", []):
            rnd["source_basis"] = "AI-Generated Industry Estimate"
    elif not result.get("prediction_basis"):
        result["prediction_basis"] = "Verified Public Sources + AI Synthesis"

    rounds = result.get("rounds", [])
    if rounds:
        result["estimated_total_rounds"] = len(rounds)
        for idx, rnd in enumerate(rounds, start=1):
            rnd["round_number"] = idx

    return result
