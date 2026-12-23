"""Company hiring-process research module with Google Search grounding.

Priority 3 guarantees:
- Records exact research_date on every lookup.
- Validates returned web source URLs and drops malformed/empty entries.
- Strictly separates verified public findings from AI-generated estimates.
- Never fabricates company-specific hiring rounds or labels estimates as verified.
"""

from __future__ import annotations

import datetime as dt
from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from utils.gemini_client import generate_grounded_search_text, generate_structured_json
from utils.prompt_templates import (
    COMPANY_RESEARCH_SEARCH_PROMPT,
    COMPANY_RESEARCH_STRUCTURE_PROMPT,
)


class CompanyResearchSchema(BaseModel):
    company_name: str = Field(default="")
    job_role: str = Field(default="")
    information_source: str = Field(
        default="General Industry-Based Estimate (No Verified Company-Specific Data)"
    )
    confidence_level: str = Field(default="Low")
    overview: str = Field(default="")
    common_recruitment_stages: list[str] = Field(default_factory=list)
    technical_assessment_patterns: list[str] = Field(default_factory=list)
    coding_assessment_details: str = Field(default="")
    hr_interview_stage: str = Field(default="")
    managerial_interview_stage: str = Field(default="")
    role_specific_topics: list[str] = Field(default_factory=list)
    estimated_round_count: str = Field(default="3–4 rounds (industry estimate)")
    verified_facts: list[str] = Field(default_factory=list)
    ai_inferences: list[str] = Field(default_factory=list)
    transparency_note: str = Field(default="")


def _sanitize_sources(raw_sources: list[dict[str, str]]) -> list[dict[str, str]]:
    """Keep only unique sources with valid HTTP(S) URLs."""
    cleaned: list[dict[str, str]] = []
    seen_urls: set[str] = set()
    for src in raw_sources or []:
        url = (src.get("url") or "").strip()
        title = (src.get("title") or url).strip()
        parsed = urlparse(url)
        if parsed.scheme not in {"http", "https"} or not parsed.netloc:
            continue
        if url in seen_urls:
            continue
        seen_urls.add(url)
        cleaned.append({"title": title, "url": url})
    return cleaned


def research_company_hiring(
    *,
    company_name: str,
    job_role: str,
    experience_level: str,
    enable_web_search: bool = True,
    model: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Research company hiring process using two-step Gemini grounding.

    Step 1: Query Gemini with Google Search tool enabled (NO response_schema).
    Step 2: Structure verified notes into JSON using response_schema.
    """
    sources: list[dict[str, str]] = []
    used_grounding = False
    research_notes = ""
    research_date = dt.date.today().isoformat()

    if enable_web_search:
        search_prompt = COMPANY_RESEARCH_SEARCH_PROMPT.format(
            company_name=company_name,
            job_role=job_role,
            experience_level=experience_level,
        )
        research_notes, raw_sources, used_grounding = generate_grounded_search_text(
            search_prompt,
            model=model,
            api_key=api_key,
            temperature=0.1,
        )
        sources = _sanitize_sources(raw_sources)
        used_grounding = used_grounding and len(sources) > 0 and bool(research_notes.strip())

    # Detect explicit "no verified company-specific data found" replies even if generic URLs exist
    no_data_signals = (
        "no verified company-specific",
        "could not find reliable",
        "no publicly available information",
        "unable to find specific hiring",
    )
    if used_grounding and any(sig in research_notes.lower() for sig in no_data_signals):
        used_grounding = False

    if not used_grounding or not research_notes:
        research_notes = (
            f"No verified public search results were retrieved for '{company_name}' "
            f"({job_role}, {experience_level}) on {research_date}. Provide ONLY a general "
            f"industry-standard hiring-process estimate typical for a '{job_role}' "
            f"({experience_level}) role. Do NOT make company-specific factual claims or invent "
            f"company-specific interview rounds about '{company_name}'."
        )

    structure_prompt = COMPANY_RESEARCH_STRUCTURE_PROMPT.format(
        company_name=company_name,
        job_role=job_role,
        experience_level=experience_level,
        has_verified_sources="YES" if used_grounding else "NO",
        research_notes=research_notes[:12000],
    )

    result = generate_structured_json(
        structure_prompt,
        CompanyResearchSchema,
        model=model,
        api_key=api_key,
        system_instruction=(
            "You strictly preserve epistemic honesty. Never invent company-specific "
            "hiring rounds, facts, or URLs. Clearly separate verified_facts from ai_inferences."
        ),
        temperature=0.1,
    )

    result["company_name"] = company_name
    result["job_role"] = job_role
    result["research_date"] = research_date
    result["used_web_grounding"] = used_grounding and len(result.get("verified_facts", []) or sources) > 0
    result["sources"] = sources if result["used_web_grounding"] else []
    result["verified_source_count"] = len(result["sources"])

    if not result["used_web_grounding"]:
        result["information_source"] = (
            "General Industry-Based Estimate (No Verified Company-Specific Data)"
        )
        result["confidence_level"] = "Low (General Industry Estimate)"
        # Ensure nothing unverified masquerades inside verified_facts
        if result.get("verified_facts"):
            result["ai_inferences"] = list(result.get("ai_inferences", [])) + list(result["verified_facts"])
            result["verified_facts"] = []
        result["transparency_note"] = (
            f"Researched on {research_date}. Verified public hiring data was unavailable for "
            f"{company_name}. The stages shown are honest general industry estimates for "
            f"{job_role} ({experience_level}) roles — not confirmed facts about {company_name}."
        )
    else:
        result["information_source"] = "Verified Public Sources + AI Synthesis"
        result["transparency_note"] = (
            f"Researched on {research_date} using {len(result['sources'])} verified public web "
            "source(s) via Gemini Search grounding. Verified findings and AI inferences are "
            "listed separately. Actual interview stages may vary by team and location."
        )

    return result
