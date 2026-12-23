"""Transparent 100-point ATS Resume Scoring Module.

Scoring Categories & Weights (unchanged, strictly deterministic in Python):
- Technical Skills Match:        30 points  (mandatory 78% / preferred 22%; exact=1.0, equiv=0.9, related=0.5)
- Job Description Keyword Match: 20 points  (meaningful non-skill domain requirements only)
- Relevant Project Experience:   20 points  (per-project evaluation: semantic + tech overlap + substance)
- Experience Requirements:       15 points  (deterministic full-time vs internship math)
- Education Requirements:        10 points  (properly handles OR-lists like "B.Tech / BE / M.Tech / M.Sc / MCA")
- Resume Structure & Readability: 5 points
-------------------------------------------
Total:                          100 points

Gemini is used ONLY for semantic interpretation, evidence commentary, deduction
explanations, and honest resume recommendations — NEVER to overwrite numeric scores.
"""

from __future__ import annotations

import json
import re
from typing import Any

from pydantic import BaseModel, Field

from config import (
    ATS_WEIGHTS,
    EQUIVALENT_SKILL_CREDIT,
    EXACT_SKILL_CREDIT,
    MANDATORY_SKILL_SHARE,
    PREFERRED_SKILL_SHARE,
    RELATED_SKILL_CREDIT,
)
from modules.resume_analyzer import compute_experience_breakdown
from modules.skill_extractor import (
    canonicalize_skill,
    compare_skills,
    compute_document_similarity,
    extract_known_skills,
)
from utils.gemini_client import generate_structured_json
from utils.helpers import normalize_skill_token
from utils.prompt_templates import ATS_INTERPRETATION_PROMPT


class ATSInterpretationSchema(BaseModel):
    executive_summary: str = Field(default="")
    disclaimer: str = Field(
        default=(
            "This is an estimated resume compatibility score calculated transparently "
            "using Python rules and semantic similarity. It is NOT the actual "
            "proprietary score of any company's Applicant Tracking System (ATS)."
        )
    )
    strengths: list[str] = Field(default_factory=list)
    weaknesses: list[str] = Field(default_factory=list)
    relevant_experience_highlights: list[str] = Field(default_factory=list)
    improvement_suggestions: list[str] = Field(default_factory=list)
    keyword_placement_tips: list[str] = Field(default_factory=list)


def _credit_for_skill(
    skill: str,
    exact_set: set[str],
    equiv_set: set[str],
    related_set: set[str],
) -> float:
    ns = normalize_skill_token(skill)
    if ns in exact_set:
        return EXACT_SKILL_CREDIT
    if ns in equiv_set:
        return EQUIVALENT_SKILL_CREDIT
    if ns in related_set:
        return RELATED_SKILL_CREDIT
    return 0.0


def _score_technical_skills(skill_comparison: dict[str, Any]) -> tuple[float, str, list[str]]:
    max_pts = ATS_WEIGHTS["technical_skills"]
    mandatory = skill_comparison.get("mandatory_skills", [])
    preferred = skill_comparison.get("preferred_skills", [])

    exact_set = {normalize_skill_token(s) for s in skill_comparison.get("exact_matches", [])}
    equiv_set = {normalize_skill_token(s) for s in skill_comparison.get("equivalent_matches", [])}
    related_set = {normalize_skill_token(s) for s in skill_comparison.get("related_skills", [])}

    deductions: list[str] = []

    if not mandatory and not preferred:
        return (
            round(max_pts * 0.65, 2),
            "No explicit technical skills detected in JD; neutral 65% baseline applied.",
            deductions,
        )

    def _ratio(skills: list[str]) -> tuple[float, float]:
        if not skills:
            return 0.0, 0.0
        earned = sum(_credit_for_skill(s, exact_set, equiv_set, related_set) for s in skills)
        return earned, earned / len(skills)

    if mandatory and preferred:
        m_max = round(max_pts * MANDATORY_SKILL_SHARE, 2)
        p_max = round(max_pts * PREFERRED_SKILL_SHARE, 2)
        m_earned, m_ratio = _ratio(mandatory)
        p_earned, p_ratio = _ratio(preferred)
        m_pts = round(m_ratio * m_max, 2)
        p_pts = round(p_ratio * p_max, 2)
        score = round(min(max_pts, m_pts + p_pts), 2)
        note = (
            f"Mandatory ({m_earned:.1f}/{len(mandatory)} = {m_ratio * 100:.0f}% → {m_pts:.2f}/{m_max:.1f}) "
            f"+ Preferred ({p_earned:.1f}/{len(preferred)} = {p_ratio * 100:.0f}% → {p_pts:.2f}/{p_max:.1f}) "
            f"[exact=1.0, equiv={EQUIVALENT_SKILL_CREDIT:.1f}, related={RELATED_SKILL_CREDIT:.1f}]."
        )
    elif mandatory:
        m_earned, m_ratio = _ratio(mandatory)
        score = round(m_ratio * max_pts, 2)
        note = (
            f"Mandatory skills ({m_earned:.1f}/{len(mandatory)} = {m_ratio * 100:.0f}% → {score:.2f}/{max_pts}) "
            f"[exact=1.0, equiv={EQUIVALENT_SKILL_CREDIT:.1f}, related={RELATED_SKILL_CREDIT:.1f}]."
        )
    else:
        p_earned, p_ratio = _ratio(preferred)
        score = round(p_ratio * max_pts, 2)
        note = f"Preferred skills only ({p_earned:.1f}/{len(preferred)} = {p_ratio * 100:.0f}% → {score:.2f}/{max_pts})."

    for ms in skill_comparison.get("missing_mandatory_skills", []):
        deductions.append(f"Missing mandatory skill: {ms}")
    for ps in skill_comparison.get("missing_preferred_skills", []):
        deductions.append(f"Missing preferred/optional skill (lower weight): {ps}")
    return score, note, deductions


def _score_keywords(skill_comparison: dict[str, Any]) -> tuple[float, str, list[str]]:
    max_pts = ATS_WEIGHTS["keyword_match"]
    jd_kw = skill_comparison.get("jd_keywords", [])
    matched_kw = skill_comparison.get("matched_keywords", [])
    missing_kw = skill_comparison.get("missing_keywords", [])
    deductions: list[str] = []

    if not jd_kw:
        # Fallback when JD is very concise: reflect clean requirement alignment proportionally
        req_count = len(skill_comparison.get("required_skills", []))
        if req_count:
            exact_c = len(skill_comparison.get("exact_matches", []))
            equiv_c = len(skill_comparison.get("equivalent_matches", []))
            rel_c = len(skill_comparison.get("related_skills", []))
            ratio = min(1.0, (exact_c + equiv_c * 0.9 + rel_c * 0.5) / req_count)
            score = round(ratio * max_pts, 2)
            return (
                score,
                f"Concise JD with no separate prose domain keywords; aligned with core requirement match ({ratio * 100:.0f}%).",
                deductions,
            )
        return round(max_pts * 0.60, 2), "Insufficient non-skill domain keywords extracted; neutral 60% baseline.", deductions

    ratio = min(1.0, len(matched_kw) / len(jd_kw))
    score = round(ratio * max_pts, 2)
    note = (
        f"Matched {len(matched_kw)}/{len(jd_kw)} meaningful domain/requirement terms ({ratio * 100:.0f}%) "
        f"— excludes boilerplate, alternative degrees, and already-scored skills."
    )
    if missing_kw:
        deductions.append(f"Missing domain terminology: {', '.join(missing_kw[:6])}")
    return score, note, deductions


def _score_projects(
    resume_analysis: dict[str, Any],
    skill_comparison: dict[str, Any],
    *,
    use_embeddings: bool = True,
) -> tuple[float, str, list[dict[str, Any]], list[str]]:
    """Evaluate every resume project individually using semantic + tech/evidence alignment."""
    max_pts = ATS_WEIGHTS["project_experience"]
    projects = resume_analysis.get("projects", [])
    deductions: list[str] = []

    if not projects:
        deductions.append("No personal or academic projects listed in the resume.")
        return 0.0, "No personal or academic projects listed (0/20 pts).", [], deductions

    jd_reqs = skill_comparison.get("jd_requirements") or {}
    clean_jd_focus = jd_reqs.get("clean_jd_focus") or ""
    jd_skills = [canonicalize_skill(s) for s in skill_comparison.get("required_skills", [])]
    jd_skill_set = {normalize_skill_token(s) for s in jd_skills}

    project_evaluations: list[dict[str, Any]] = []
    method_used = "Lexical Fallback"

    for proj in projects:
        title = (proj.get("title") or "Untitled Project").strip()
        desc = (proj.get("description") or "").strip()
        techs = [t for t in (proj.get("technologies") or []) if str(t).strip()]
        highlights = [h for h in (proj.get("highlights") or []) if str(h).strip()]

        # Anti-gaming rule: title alone must NOT earn full marks
        has_substance = bool(desc or highlights or techs)
        substance_factor = 1.0 if (desc and (techs or highlights)) else (0.75 if has_substance else 0.30)

        project_text = " ".join([title, desc, " ".join(techs), " ".join(highlights)]).strip()
        sim, method_used = compute_document_similarity(
            project_text, clean_jd_focus, use_embeddings=use_embeddings
        )
        # Fair calibration: relevant GenAI/ML projects typically land around 0.32–0.65 cosine sim
        if "FAISS" in method_used:
            sem_factor = max(0.0, min(1.0, (sim - 0.14) / 0.44))
        else:
            sem_factor = max(0.0, min(1.0, sim * 1.15))

        # Explicit skill & technology overlap between this project and JD skills
        proj_skills = {
            normalize_skill_token(canonicalize_skill(s))
            for s in (techs + extract_known_skills(project_text))
        }
        matched_proj_skills = sorted(
            {
                s for s in jd_skills
                if normalize_skill_token(s) in proj_skills
            }
        )
        tech_factor = (
            min(1.0, len(matched_proj_skills) / max(1, min(len(jd_skill_set), 4)))
            if jd_skill_set
            else sem_factor
        )

        # Combine semantic relevance (55%) + explicit skill proof (45%), scaled by substance
        raw_relevance = 0.55 * sem_factor + 0.45 * tech_factor
        final_rel = round(raw_relevance * substance_factor, 3)

        project_evaluations.append(
            {
                "title": title,
                "relevance_score": round(final_rel * 100, 1),
                "semantic_similarity": round(sim, 3),
                "matched_jd_skills": matched_proj_skills,
                "has_substance": has_substance,
                "evidence_note": (
                    f"Matched JD skills: {', '.join(matched_proj_skills) or 'None directly'}; "
                    f"semantic alignment {sem_factor * 100:.0f}% ({method_used})."
                    + ("" if has_substance else " [Capped: missing description/tech details]")
                ),
            }
        )

    # Sort best projects first — reward strong depth even with 1–2 highly relevant projects!
    project_evaluations.sort(key=lambda p: p["relevance_score"], reverse=True)
    top_rel = project_evaluations[0]["relevance_score"] / 100.0
    avg_top2 = (
        sum(p["relevance_score"] for p in project_evaluations[:2]) / (min(2, len(project_evaluations)) * 100.0)
    )

    # Portfolio depth factor (1 strong project gets 0.72, 2+ projects gets 1.0)
    depth_factor = 1.0 if len(projects) >= 2 else 0.72

    # Final 20-pt project score: 65% best relevant project + 20% top-2 average + 15% portfolio depth
    combined_factor = 0.65 * top_rel + 0.20 * avg_top2 + 0.15 * depth_factor
    total = round(min(max_pts, max(0.0, combined_factor * max_pts)), 2)

    best_proj = project_evaluations[0]
    note = (
        f"{len(projects)} project(s) evaluated individually; best '{best_proj['title']}' "
        f"({best_proj['relevance_score']:.0f}% relevance), depth factor {depth_factor:.2f} → {total:.2f}/{max_pts} pts."
    )
    if len(projects) < 2:
        deductions.append("Only 1 project listed; adding a second JD-aligned project improves portfolio depth.")
    if best_proj["relevance_score"] < 55:
        deductions.append("Top project shows limited alignment with the target JD technologies and responsibilities.")
    return total, note, project_evaluations, deductions


def _required_years_from_level(experience_level: str, job_description: str) -> float:
    if experience_level == "Fresher":
        return 0.0
    match = re.search(r"(\d+)\s*(?:\+|to|-|–)\s*(?:\d+\s*)?years?", job_description.lower())
    if match:
        years = float(match.group(1))
        if 0 <= years <= 15:
            return years
    return {"Fresher": 0.0, "1–3 years": 1.0, "3–5 years": 3.0, "5+ years": 5.0}.get(experience_level, 0.0)


def _score_experience(
    resume_analysis: dict[str, Any],
    experience_level: str,
    job_description: str,
) -> tuple[float, str, dict[str, Any], list[str]]:
    max_pts = ATS_WEIGHTS["experience_requirements"]
    req_years = _required_years_from_level(experience_level, job_description)
    exp_bd = resume_analysis.get("experience_breakdown") or compute_experience_breakdown(resume_analysis)
    ft_years = float(exp_bd.get("full_time_years", 0.0))
    int_months = int(exp_bd.get("internship_months", 0))
    int_years = float(exp_bd.get("internship_years", 0.0))
    has_ft = exp_bd.get("full_time_role_count", 0) > 0
    has_int = exp_bd.get("internship_role_count", 0) > 0
    deductions: list[str] = []

    if req_years == 0.0:
        if has_ft:
            return float(max_pts), f"Fresher/entry-level target: {ft_years:.1f} yr(s) full-time experience exceeds baseline.", exp_bd, deductions
        if has_int:
            dur_bonus = min(1.0, int_months / 6.0) if int_months > 0 else 0.5
            score = round(max_pts * (0.80 + 0.20 * dur_bonus), 2)
            if score < max_pts:
                deductions.append(f"Internship duration ({int_months} mo) is shorter than 6 months for full fresher bonus.")
            return (
                score,
                f"Fresher/entry-level target: {int_months} mo(s) internship experience (projects scored separately).",
                exp_bd,
                deductions,
            )
        deductions.append("No formal internship or employment listed yet (projects scored separately).")
        return (
            round(max_pts * 0.55, 2),
            "Fresher/entry-level target with no formal employment/internship yet (55% baseline; projects scored separately).",
            exp_bd,
            deductions,
        )

    internship_equiv = min(0.5, int_years * 0.35)
    effective_years = round(ft_years + internship_equiv, 2)
    ratio = effective_years / req_years if req_years > 0 else 1.0
    if ratio >= 1.0:
        score = float(max_pts)
        note = f"Full-time {ft_years:.1f} yr(s) + internship {int_months} mo(s) (~{effective_years:.1f} yr equiv.) meets {req_years:.0f}+ yrs."
    elif ratio >= 0.6:
        score = round(max_pts * (0.62 + 0.38 * ((ratio - 0.6) / 0.4)), 2)
        note = f"Full-time {ft_years:.1f} yr(s) + internship {int_months} mo(s) (~{effective_years:.1f} yr equiv.) slightly below {req_years:.0f}+ yrs."
        deductions.append(f"Slightly below target experience (~{effective_years:.1f} vs {req_years:.0f}+ yrs).")
    else:
        score = round(max_pts * max(0.10, ratio * 0.85), 2)
        note = f"Experience gap: full-time {ft_years:.1f} yr(s), internship {int_months} mo(s) vs target {req_years:.0f}+ yrs."
        deductions.append(f"Experience gap (~{effective_years:.1f} yr equiv. vs {req_years:.0f}+ yrs required).")
    return score, note, exp_bd, deductions


def _score_education(resume_analysis: dict[str, Any], job_description: str) -> tuple[float, str, list[str]]:
    """Score education accurately, properly supporting OR-lists like 'B.Tech / BE / M.Tech / M.Sc / MCA'."""
    max_pts = ATS_WEIGHTS["education_requirements"]
    education = resume_analysis.get("education", [])
    deductions: list[str] = []

    if not education:
        deductions.append("No education section found in resume.")
        return round(max_pts * 0.2, 2), "No education section detected in the resume.", deductions

    edu_text = " ".join(
        f"{e.get('degree', '')} {e.get('institution', '')} {e.get('details', '')}" for e in education
    ).lower()
    jd_lower = job_description.lower()

    score = 0.70
    bachelor_in_jd = bool(re.search(r"\b(b\.?tech|b\.?e\.?|b\.?sc|bca|bachelor|undergraduate)\b", jd_lower))
    masters_in_jd = bool(re.search(r"\b(m\.?tech|m\.?sc|m\.?s\.?|mca|master)\b", jd_lower))
    phd_in_jd = bool(re.search(r"\bphd|doctorate\b", jd_lower))

    has_bachelor = bool(re.search(r"\b(b\.?tech|b\.?e\.?|b\.?sc|b\.?s\.?|bca|bachelor|undergraduate)\b", edu_text))
    has_masters = bool(re.search(r"\b(m\.?tech|m\.?sc|m\.?s\.?|mca|master|postgraduate)\b", edu_text))
    has_phd = bool(re.search(r"\bphd|doctorate\b", edu_text))

    if has_bachelor or has_masters or has_phd or "diploma" in edu_text:
        score += 0.15

    stem_markers = (
        "computer", "ai", "artificial intelligence", "data science", "software",
        "machine learning", "information technology", "electronics", "ece",
        "math", "statistics", "engineering",
    )
    if any(m in edu_text for m in stem_markers):
        score += 0.15
    else:
        deductions.append("Degree field is not clearly aligned with CS / AI / Data Science / Engineering.")

    # Only penalize for missing PhD/Master's when NO lower degree alternative is listed in JD!
    if phd_in_jd and not (bachelor_in_jd or masters_in_jd) and not has_phd:
        score = min(score, 0.70)
        deductions.append("JD strictly requires a PhD.")
    elif masters_in_jd and not bachelor_in_jd and not (has_masters or has_phd):
        score = min(score, 0.80)
        deductions.append("JD strictly requires a Master's degree.")

    final_score = round(min(1.0, score) * max_pts, 2)
    top_degree = education[0].get("degree") or "Degree listed"
    return final_score, f"Education verified ({top_degree}) → {final_score:.2f}/{max_pts} pts.", deductions


def _score_structure_readability(resume_text: str, resume_analysis: dict[str, Any]) -> tuple[float, str, list[str]]:
    max_pts = ATS_WEIGHTS["structure_readability"]
    checks = 0
    total_checks = 6
    passed_notes: list[str] = []
    missing_notes: list[str] = []

    if resume_analysis.get("email") or re.search(r"[\w.+-]+@[\w-]+\.[\w.-]+", resume_text):
        checks += 1
        passed_notes.append("email")
    else:
        missing_notes.append("email")
    if resume_analysis.get("phone") or re.search(r"\+?\d[\d\s\-()]{8,}", resume_text):
        checks += 1
        passed_notes.append("phone")
    else:
        missing_notes.append("phone")
    if resume_analysis.get("education"):
        checks += 1
        passed_notes.append("education")
    else:
        missing_notes.append("education")
    if resume_analysis.get("technical_skills") or resume_analysis.get("programming_languages"):
        checks += 1
        passed_notes.append("skills")
    else:
        missing_notes.append("skills")
    if resume_analysis.get("projects") or resume_analysis.get("work_experience"):
        checks += 1
        passed_notes.append("projects/exp")
    else:
        missing_notes.append("projects/exp")
    word_count = len(resume_text.split())
    if 180 <= word_count <= 1300:
        checks += 1
        passed_notes.append(f"length ({word_count}w)")
    else:
        missing_notes.append(f"length ({word_count}w; ideal 180–1300)")

    score = round((checks / total_checks) * max_pts, 2)
    note = f"Passed {checks}/{total_checks} checks: {', '.join(passed_notes) or 'minimal structure'}."
    deductions = [f"Structure check missing: {m}" for m in missing_notes]
    return score, note, deductions


def calculate_ats_score(
    *,
    resume_text: str,
    resume_analysis: dict[str, Any],
    company_name: str,
    job_role: str,
    job_description: str,
    experience_level: str,
    required_skills_input: str = "",
    use_embeddings: bool = True,
    use_gemini_interpretation: bool = True,
    model: str | None = None,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Calculate a transparent, evidence-backed 100-pt estimated ATS compatibility score."""
    skill_comparison = compare_skills(
        resume_text=resume_text,
        resume_analysis=resume_analysis,
        job_description=job_description,
        required_skills_input=required_skills_input,
        company_name=company_name,
        use_embeddings=use_embeddings,
    )

    ts_score, ts_note, ts_ded = _score_technical_skills(skill_comparison)
    kw_score, kw_note, kw_ded = _score_keywords(skill_comparison)
    proj_score, proj_note, project_evals, proj_ded = _score_projects(
        resume_analysis, skill_comparison, use_embeddings=use_embeddings
    )
    exp_score, exp_note, exp_bd, exp_ded = _score_experience(
        resume_analysis, experience_level, job_description
    )
    edu_score, edu_note, edu_ded = _score_education(resume_analysis, job_description)
    struct_score, struct_note, struct_ded = _score_structure_readability(resume_text, resume_analysis)

    category_scores = {
        "technical_skills": ts_score,
        "keyword_match": kw_score,
        "project_experience": proj_score,
        "experience_requirements": exp_score,
        "education_requirements": edu_score,
        "structure_readability": struct_score,
    }
    category_notes = {
        "technical_skills": ts_note,
        "keyword_match": kw_note,
        "project_experience": proj_note,
        "experience_requirements": exp_note,
        "education_requirements": edu_note,
        "structure_readability": struct_note,
    }
    deduction_explanations = {
        "technical_skills": ts_ded,
        "keyword_match": kw_ded,
        "project_experience": proj_ded,
        "experience_requirements": exp_ded,
        "education_requirements": edu_ded,
        "structure_readability": struct_ded,
    }
    total_score = round(max(0.0, min(100.0, sum(category_scores.values()))), 1)

    if total_score >= 80:
        fit_label = "Strong Estimated Match"
    elif total_score >= 65:
        fit_label = "Good Estimated Match"
    elif total_score >= 45:
        fit_label = "Moderate Estimated Match"
    else:
        fit_label = "Low Estimated Match — Upskilling Recommended"

    disclaimer = (
        "This is an estimated resume compatibility score calculated transparently "
        "in Python using weighted rules and semantic similarity. It is NOT the "
        "actual proprietary score of any company's ATS."
    )

    exact_matches = skill_comparison["exact_matches"]
    equivalent_matches = skill_comparison["equivalent_matches"]
    related_skills = skill_comparison["related_skills"]
    missing_mandatory = skill_comparison["missing_mandatory_skills"]
    missing_preferred = skill_comparison["missing_preferred_skills"]
    missing_skills = skill_comparison["missing_skills"]

    interpretation: dict[str, Any] = {
        "executive_summary": (
            f"Estimated compatibility score is {total_score:.1f}/100 ({fit_label}) "
            f"for {job_role} at {company_name}. "
            f"Exact: {len(exact_matches)}, Equivalent: {len(equivalent_matches)}, "
            f"Related: {len(related_skills)}, Missing Mandatory: {len(missing_mandatory)}, "
            f"Missing Preferred: {len(missing_preferred)}."
        ),
        "disclaimer": disclaimer,
        "strengths": [
            f"Exact match: {s}" for s in exact_matches[:4]
        ] + [
            f"Equivalent match: {e['skill']} ({e['evidence']})"
            for e in skill_comparison["equivalent_evidence"][:4]
        ],
        "weaknesses": (
            [f"Missing mandatory skill: {s}" for s in missing_mandatory[:4]]
            + [f"Missing preferred/optional skill: {s}" for s in missing_preferred[:4]]
        ),
        "relevant_experience_highlights": [
            f"{p['title']} ({p['relevance_score']:.0f}% relevance — {', '.join(p['matched_jd_skills']) or 'semantic match'})"
            for p in project_evals[:3]
        ],
        "improvement_suggestions": [
            "Close missing mandatory requirements first before optional/preferred bonuses.",
            "Mirror relevant terminology honestly only for skills and projects already completed.",
        ],
        "keyword_placement_tips": [],
    }

    if use_gemini_interpretation:
        prompt = ATS_INTERPRETATION_PROMPT.format(
            company_name=company_name,
            job_role=job_role,
            experience_level=experience_level,
            score_breakdown_json=json.dumps(
                {
                    "total_score": total_score,
                    "weights": ATS_WEIGHTS,
                    "category_scores": category_scores,
                    "category_notes": category_notes,
                    "project_evaluations": project_evals,
                    "experience_breakdown": {
                        "full_time_years": exp_bd.get("full_time_years", 0.0),
                        "internship_months": exp_bd.get("internship_months", 0),
                    },
                    "deduction_explanations": deduction_explanations,
                },
                indent=2,
            ),
            matching_skills=(
                f"Exact: {', '.join(exact_matches) or 'None'} | "
                f"Equivalent: {', '.join(equivalent_matches) or 'None'} | "
                f"Related (partial credit): {', '.join(related_skills) or 'None'}"
            ),
            missing_skills=(
                f"Mandatory missing: {', '.join(missing_mandatory) or 'None'} | "
                f"Preferred missing: {', '.join(missing_preferred) or 'None'}"
            ),
            missing_keywords=", ".join(skill_comparison["missing_keywords"][:15]) or "None identified",
            resume_json=json.dumps(resume_analysis, indent=2)[:8000],
            job_description=job_description[:6000],
        )
        interpretation = generate_structured_json(
            prompt,
            ATSInterpretationSchema,
            model=model,
            api_key=api_key,
            system_instruction=(
                "You provide honest, evidence-backed ATS explanations. Never change numeric "
                "Python-calculated scores, cite actual resume evidence for every match, and "
                "never invent experience or technologies."
            ),
            temperature=0.2,
        )
        if not interpretation.get("disclaimer"):
            interpretation["disclaimer"] = disclaimer

    return {
        "total_score": total_score,
        "fit_label": fit_label,
        "weights": ATS_WEIGHTS,
        "category_scores": category_scores,
        "category_notes": category_notes,
        "deduction_explanations": deduction_explanations,
        "project_evaluations": project_evals,
        "jd_requirements": skill_comparison["jd_requirements"],
        "experience_breakdown": exp_bd,
        "skill_comparison": skill_comparison,
        "exact_matches": exact_matches,
        "equivalent_matches": equivalent_matches,
        "related_skills": related_skills,
        "matching_skills": skill_comparison["matching_skills"],
        "missing_skills": missing_skills,
        "missing_mandatory_skills": missing_mandatory,
        "missing_preferred_skills": missing_preferred,
        "exact_evidence": skill_comparison["exact_evidence"],
        "equivalent_evidence": skill_comparison["equivalent_evidence"],
        "semantic_matches": skill_comparison["semantic_matches"],
        "matched_keywords": skill_comparison["matched_keywords"],
        "missing_keywords": skill_comparison["missing_keywords"],
        "matching_method": skill_comparison["matching_method"],
        "interpretation": interpretation,
        "disclaimer": disclaimer,
    }
