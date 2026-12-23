"""Professional PDF Job Readiness Report Generator using ReportLab.

Priority 7 guarantees:
- Includes accurate Report Completeness section (clearly marking incomplete modules as Pending).
- Displays Exact / Related / Missing skills separately.
- Shows full-time vs internship experience breakdown (academic projects excluded).
- Includes Company Research date, verified vs estimate label, and cited public source URLs.
- Never displays '0 rounds' when company research / round prediction is pending.
"""

from __future__ import annotations

import datetime as dt
import html
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    HRFlowable,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from config import APP_NAME, ATS_CATEGORY_LABELS, REPORTS_DIR
from utils.helpers import compute_mock_stats, compute_report_completeness, sanitize_filename

# Theme colors (Purple & Blue palette)
PRIMARY_PURPLE = colors.HexColor("#5B21B6")
ACCENT_BLUE = colors.HexColor("#2563EB")
DARK_SLATE = colors.HexColor("#1E293B")
MUTED_GRAY = colors.HexColor("#475569")
LIGHT_BG = colors.HexColor("#F5F3FF")
SOFT_BLUE_BG = colors.HexColor("#EFF6FF")
BORDER_COLOR = colors.HexColor("#CBD5E1")
WARN_BG = colors.HexColor("#FEF3C7")
WARN_TEXT = colors.HexColor("#92400E")
OK_GREEN = colors.HexColor("#065F46")


def _esc(value: Any) -> str:
    """Safely escape text for ReportLab Paragraph XML markup."""
    if value is None:
        return ""
    return html.escape(str(value)).replace("\n", "<br/>")


def _build_styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=20,
            leading=24,
            textColor=colors.white,
            spaceAfter=4,
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            leading=14,
            textColor=colors.HexColor("#E0E7FF"),
        ),
        "section": ParagraphStyle(
            "SectionHeading",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=16,
            textColor=PRIMARY_PURPLE,
            spaceBefore=14,
            spaceAfter=6,
        ),
        "subsection": ParagraphStyle(
            "SubHeading",
            parent=base["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=10.5,
            leading=13,
            textColor=ACCENT_BLUE,
            spaceBefore=8,
            spaceAfter=3,
        ),
        "body": ParagraphStyle(
            "BodyTextCustom",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9.2,
            leading=13,
            textColor=DARK_SLATE,
            spaceAfter=4,
        ),
        "bullet": ParagraphStyle(
            "BulletCustom",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=12.5,
            textColor=DARK_SLATE,
            leftIndent=14,
            spaceAfter=2,
        ),
        "small": ParagraphStyle(
            "SmallNote",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.2,
            leading=11,
            textColor=MUTED_GRAY,
            spaceAfter=4,
        ),
        "warn": ParagraphStyle(
            "WarnNote",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=8.5,
            leading=11.5,
            textColor=WARN_TEXT,
        ),
    }


def _add_footer(canvas, doc) -> None:
    canvas.saveState()
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(MUTED_GRAY)
    canvas.drawRightString(A4[0] - 0.6 * inch, 0.35 * inch, f"{APP_NAME}  |  Page {doc.page}")
    canvas.drawString(0.6 * inch, 0.35 * inch, "Estimated AI-assisted report — verify factual details independently")
    canvas.restoreState()


def generate_final_pdf_report(
    *,
    session_info: dict[str, Any],
    resume_analysis: dict[str, Any] | None = None,
    ats_result: dict[str, Any] | None = None,
    project_recommendations: dict[str, Any] | None = None,
    company_research: dict[str, Any] | None = None,
    interview_rounds: dict[str, Any] | None = None,
    interview_questions: dict[str, Any] | None = None,
    mock_history: list[dict[str, Any]] | None = None,
    mock_summary: dict[str, Any] | None = None,
    output_path: Path | str | None = None,
) -> Path:
    """Build and save a comprehensive Job Readiness PDF report."""
    company = session_info.get("company_name", "Target Company")
    role = session_info.get("job_role", "Target Role")
    exp_level = session_info.get("experience_level", "N/A")
    candidate = (
        (resume_analysis or {}).get("candidate_name")
        or session_info.get("candidate_name")
        or "Candidate"
    )

    if output_path is None:
        stamp = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"Job_Readiness_{sanitize_filename(company)}_{sanitize_filename(role)}_{stamp}.pdf"
        target_path = REPORTS_DIR / filename
    else:
        target_path = Path(output_path)
    target_path.parent.mkdir(parents=True, exist_ok=True)

    styles = _build_styles()
    doc = SimpleDocTemplate(
        str(target_path),
        pagesize=A4,
        leftMargin=0.6 * inch,
        rightMargin=0.6 * inch,
        topMargin=0.55 * inch,
        bottomMargin=0.6 * inch,
        title=f"{APP_NAME} - {role} at {company}",
    )

    story: list[Any] = []
    usable_width = A4[0] - 1.2 * inch

    completeness = compute_report_completeness(
        resume_text=session_info.get("resume_text") or ("ok" if resume_analysis else ""),
        resume_analysis=resume_analysis,
        ats_result=ats_result,
        project_recommendations=project_recommendations,
        company_research=company_research,
        interview_rounds=interview_rounds,
        interview_questions=interview_questions,
        mock_history=mock_history,
    )
    mock_stats = compute_mock_stats(mock_history)

    # Header banner
    banner_data = [
        [Paragraph(_esc(APP_NAME), styles["title"])],
        [
            Paragraph(
                _esc(f"Final Job Readiness Report  |  {candidate}  |  {role} at {company} ({exp_level})"),
                styles["subtitle"],
            )
        ],
        [
            Paragraph(
                _esc(
                    f"Generated on {dt.datetime.now().strftime('%B %d, %Y at %I:%M %p')}  |  "
                    f"Completeness: {completeness['completed']}/{completeness['total']} sections ({completeness['percent']}%)"
                ),
                styles["subtitle"],
            )
        ],
    ]
    banner = Table(banner_data, colWidths=[usable_width])
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), PRIMARY_PURPLE),
                ("LEFTPADDING", (0, 0), (-1, -1), 16),
                ("RIGHTPADDING", (0, 0), (-1, -1), 16),
                ("TOPPADDING", (0, 0), (0, 0), 14),
                ("BOTTOMPADDING", (0, -1), (0, -1), 14),
                ("LINEBELOW", (0, -1), (-1, -1), 3, ACCENT_BLUE),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 10))

    # Executive Summary Metrics Row (never shows 0 when module is pending!)
    ats_score = f"{ats_result['total_score']:.1f}/100" if ats_result else "Pending"
    exact_cnt = (
        len(ats_result.get("exact_matches", ats_result.get("matching_skills", [])))
        if ats_result
        else "Pending"
    )
    rounds_display = (
        str(len(interview_rounds.get("rounds", [])))
        if interview_rounds and interview_rounds.get("rounds")
        else "Pending"
    )
    metrics_table = Table(
        [
            ["Estimated ATS Score", "Exact Skill Matches", "Predicted Rounds", "Mock Interview Avg"],
            [ats_score, str(exact_cnt), rounds_display, mock_stats["average_display"]],
        ],
        colWidths=[usable_width / 4] * 4,
    )
    metrics_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), SOFT_BLUE_BG),
                ("BACKGROUND", (0, 1), (-1, 1), LIGHT_BG),
                ("TEXTCOLOR", (0, 0), (-1, 0), ACCENT_BLUE),
                ("TEXTCOLOR", (0, 1), (-1, 1), PRIMARY_PURPLE),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 8.2),
                ("FONTSIZE", (0, 1), (-1, 1), 12),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("BOX", (0, 0), (-1, -1), 0.75, BORDER_COLOR),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(metrics_table)
    story.append(Spacer(1, 6))

    # Completeness Status Strip
    if completeness["pending_names"]:
        story.append(
            Paragraph(
                f"<b>Incomplete Sections ({len(completeness['pending_names'])}):</b> "
                f"{_esc(', '.join(completeness['pending_names']))}",
                styles["small"],
            )
        )
    else:
        story.append(Paragraph("<b>All 8 report sections completed.</b>", styles["small"]))

    # 1. Candidate Profile Summary & Experience Breakdown
    story.append(Paragraph("1. Candidate Profile & Experience Summary", styles["section"]))
    if resume_analysis:
        story.append(
            Paragraph(
                _esc(resume_analysis.get("candidate_profile_summary") or "No summary extracted."),
                styles["body"],
            )
        )
        exp_bd = resume_analysis.get("experience_breakdown") or {}
        if exp_bd:
            story.append(
                Paragraph(
                    f"<b>Professional Experience:</b> {exp_bd.get('full_time_years', 0):.2f} yr(s) full-time/part-time "
                    f"({exp_bd.get('full_time_role_count', 0)} role(s))  |  "
                    f"<b>Internships:</b> {exp_bd.get('internship_months', 0)} mo(s) "
                    f"({exp_bd.get('internship_role_count', 0)} role(s))  |  "
                    f"<i>Academic/personal projects ({exp_bd.get('project_count_excluded', 0)}) excluded from work experience.</i>",
                    styles["body"],
                )
            )
        all_skills = resume_analysis.get("all_skills_flat", [])
        if all_skills:
            story.append(
                Paragraph(f"<b>Identified Skills:</b> {_esc(', '.join(all_skills[:40]))}", styles["body"])
            )
        for edu in resume_analysis.get("education", [])[:3]:
            story.append(
                Paragraph(
                    f"• <b>{_esc(edu.get('degree'))}</b> — {_esc(edu.get('institution'))} "
                    f"({_esc(edu.get('graduation_year'))})",
                    styles["bullet"],
                )
            )
    else:
        story.append(Paragraph("<i>Pending — Resume analysis has not been run yet.</i>", styles["small"]))

    # 2. Estimated ATS Compatibility Score
    story.append(Paragraph("2. Estimated ATS Compatibility Score", styles["section"]))
    if ats_result:
        disc_box = Table(
            [[Paragraph(f"<b>Disclaimer:</b> {_esc(ats_result.get('disclaimer', ''))}", styles["warn"])]],
            colWidths=[usable_width],
        )
        disc_box.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, -1), WARN_BG),
                    ("BOX", (0, 0), (-1, -1), 0.5, colors.HexColor("#F59E0B")),
                    ("LEFTPADDING", (0, 0), (-1, -1), 8),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(disc_box)
        story.append(Spacer(1, 6))

        rows = [["Category", "Score", "Max", "Transparent Calculation Basis"]]
        cat_scores = ats_result.get("category_scores", {})
        weights = ats_result.get("weights", {})
        notes = ats_result.get("category_notes", {})
        for key, label in ATS_CATEGORY_LABELS.items():
            rows.append(
                [
                    label,
                    f"{cat_scores.get(key, 0):.1f}",
                    str(weights.get(key, 0)),
                    Paragraph(_esc(notes.get(key, "")), styles["small"]),
                ]
            )
        rows.append(["TOTAL ESTIMATED SCORE", f"{ats_result.get('total_score', 0):.1f}", "100", ""])

        score_tbl = Table(rows, colWidths=[1.85 * inch, 0.6 * inch, 0.5 * inch, usable_width - 2.95 * inch])
        score_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), PRIMARY_PURPLE),
                    ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTNAME", (0, -1), (-1, -1), "Helvetica-Bold"),
                    ("BACKGROUND", (0, -1), (-1, -1), LIGHT_BG),
                    ("FONTSIZE", (0, 0), (-1, -1), 8.2),
                    ("ALIGN", (1, 0), (2, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "TOP"),
                    ("GRID", (0, 0), (-1, -1), 0.4, BORDER_COLOR),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.append(score_tbl)
        story.append(Spacer(1, 6))

        exact_list = ats_result.get("exact_matches", ats_result.get("matching_skills", []))
        related_list = ats_result.get("related_skills", [])
        story.append(
            Paragraph(
                f"<b>Exact Skill Matches ({len(exact_list)}):</b> {_esc(', '.join(exact_list) or 'None')}",
                styles["body"],
            )
        )
        story.append(
            Paragraph(
                f"<b>Related / Adjacent Skills ({len(related_list)}):</b> {_esc(', '.join(related_list) or 'None')}",
                styles["body"],
            )
        )
        story.append(
            Paragraph(
                f"<b>Missing Skills ({len(ats_result.get('missing_skills', []))}):</b> "
                f"{_esc(', '.join(ats_result.get('missing_skills', [])) or 'None')}",
                styles["body"],
            )
        )
        interp = ats_result.get("interpretation") or {}
        if interp.get("improvement_suggestions"):
            story.append(Paragraph("Resume Improvement Suggestions", styles["subsection"]))
            for tip in interp["improvement_suggestions"][:6]:
                story.append(Paragraph(f"• {_esc(tip)}", styles["bullet"]))
    else:
        story.append(Paragraph("<i>Pending — ATS compatibility scoring has not been run yet.</i>", styles["small"]))

    # 3. Resume Guidance & Recommended Future Projects
    story.append(Paragraph("3. Resume Guidance & Project Recommendations", styles["section"]))
    if project_recommendations:
        existing_hl = project_recommendations.get("existing_projects_to_highlight", [])
        if existing_hl:
            story.append(Paragraph("Existing Resume Projects to Prioritize", styles["subsection"]))
            for ex in existing_hl[:4]:
                story.append(
                    Paragraph(
                        f"• <b>{_esc(ex.get('project_title'))}</b> [Existing]: {_esc(ex.get('why_highlight'))}",
                        styles["bullet"],
                    )
                )

        story.append(
            Paragraph(
                f"<i>{_esc(project_recommendations.get('honesty_notice', ''))}</i>",
                styles["small"],
            )
        )
        for idx, proj in enumerate(project_recommendations.get("recommended_projects", [])[:5], start=1):
            story.append(
                Paragraph(
                    f"{idx}. {_esc(proj.get('title'))} [{_esc(proj.get('difficulty'))}] — "
                    f"<i>Suggested Future Project (Do Not List as Completed)</i>",
                    styles["subsection"],
                )
            )
            story.append(Paragraph(f"<b>Problem:</b> {_esc(proj.get('problem_statement'))}", styles["body"]))
            if proj.get("jd_gaps_addressed"):
                story.append(
                    Paragraph(
                        f"<b>JD Gaps Addressed:</b> {_esc(', '.join(proj['jd_gaps_addressed']))}",
                        styles["body"],
                    )
                )
            story.append(
                Paragraph(
                    f"<b>Tech Stack:</b> {_esc(', '.join(proj.get('technologies_required', [])))}",
                    styles["body"],
                )
            )
            story.append(
                Paragraph(
                    f"<b>Post-Completion Resume Bullet:</b> {_esc(proj.get('resume_description_template'))}",
                    styles["small"],
                )
            )

        learning = project_recommendations.get("missing_skills_to_learn", [])
        if learning:
            story.append(Paragraph("Missing Skills Learning Roadmap", styles["subsection"]))
            for item in learning[:8]:
                story.append(
                    Paragraph(
                        f"• <b>{_esc(item.get('skill'))}</b> ({_esc(item.get('priority'))}): "
                        f"{_esc(item.get('recommended_action'))}",
                        styles["bullet"],
                    )
                )
    else:
        story.append(Paragraph("<i>Pending — Project recommendations have not been generated yet.</i>", styles["small"]))

    # 4. Company Hiring Research & Estimated Interview Rounds
    story.append(Paragraph("4. Company Research & Estimated Interview Rounds", styles["section"]))
    if company_research:
        story.append(
            Paragraph(
                f"<b>Data Source Label:</b> {_esc(company_research.get('information_source'))}  |  "
                f"<b>Confidence:</b> {_esc(company_research.get('confidence_level'))}  |  "
                f"<b>Research Date:</b> {_esc(company_research.get('research_date', 'N/A'))}",
                styles["body"],
            )
        )
        story.append(Paragraph(_esc(company_research.get("overview", "")), styles["body"]))
        if company_research.get("transparency_note"):
            story.append(Paragraph(_esc(company_research["transparency_note"]), styles["small"]))
        sources = company_research.get("sources") or []
        if sources:
            story.append(Paragraph("Cited Public Sources", styles["subsection"]))
            for src in sources[:6]:
                story.append(
                    Paragraph(f"• {_esc(src.get('title'))}: {_esc(src.get('url'))}", styles["small"])
                )
    else:
        story.append(Paragraph("<i>Pending — Company hiring research has not been run yet.</i>", styles["small"]))

    if interview_rounds and interview_rounds.get("rounds"):
        for rnd in interview_rounds.get("rounds", []):
            story.append(
                Paragraph(
                    f"Round {rnd.get('round_number')}: {_esc(rnd.get('round_name'))} "
                    f"({_esc(rnd.get('difficulty_level'))} | {_esc(rnd.get('source_basis'))})",
                    styles["subsection"],
                )
            )
            story.append(Paragraph(f"<b>Purpose:</b> {_esc(rnd.get('purpose'))}", styles["body"]))
            story.append(
                Paragraph(f"<b>Topics:</b> {_esc(', '.join(rnd.get('important_topics', [])))}", styles["body"])
            )
            story.append(Paragraph(f"<b>Strategy:</b> {_esc(rnd.get('preparation_strategy'))}", styles["small"]))
    elif company_research:
        story.append(Paragraph("<i>Pending — Interview rounds have not been predicted yet.</i>", styles["small"]))

    # 5. Personalized Interview Questions (Top Highlights)
    story.append(Paragraph("5. Personalized Interview Questions (Highlights)", styles["section"]))
    if interview_questions and interview_questions.get("questions"):
        for q in interview_questions["questions"][:15]:
            story.append(
                Paragraph(
                    f"• <b>[{_esc(q.get('category'))} | {_esc(q.get('difficulty'))}]</b> "
                    f"{_esc(q.get('question'))}",
                    styles["bullet"],
                )
            )
        total_q = len(interview_questions["questions"])
        if total_q > 15:
            story.append(
                Paragraph(
                    f"...and {total_q - 15} additional questions available inside the interactive dashboard.",
                    styles["small"],
                )
            )
    else:
        story.append(Paragraph("<i>Pending — Interview question bank has not been generated yet.</i>", styles["small"]))

    # 6. Mock Interview Performance
    story.append(Paragraph("6. Mock Interview Performance", styles["section"]))
    if mock_history:
        story.append(
            Paragraph(
                f"<b>Questions Answered:</b> {mock_stats['count']}  |  "
                f"<b>Average Score:</b> {mock_stats['average_display']}",
                styles["body"],
            )
        )
        if mock_summary:
            story.append(Paragraph(_esc(mock_summary.get("overall_verdict", "")), styles["body"]))
            for step in mock_summary.get("recommended_next_steps", [])[:5]:
                story.append(Paragraph(f"• {_esc(step)}", styles["bullet"]))
    else:
        story.append(Paragraph("<i>Pending — No mock interview attempts recorded in this session yet.</i>", styles["small"]))

    # 7. Overall Job Readiness Assessment
    story.append(Paragraph("7. Overall Job Readiness Assessment", styles["section"]))
    readiness_parts: list[str] = []
    if ats_result:
        readiness_parts.append(
            f"Estimated resume compatibility is {ats_result['total_score']:.1f}/100 ({ats_result.get('fit_label', '')})."
        )
    if mock_stats["count"] > 0:
        readiness_parts.append(
            f"Mock interview performance averaged {mock_stats['average_display']} across {mock_stats['count']} question(s)."
        )
    readiness_parts.append(
        f"Report completeness is {completeness['completed']}/{completeness['total']} sections ({completeness['percent']}%)."
    )

    story.append(Paragraph(_esc(" ".join(readiness_parts)), styles["body"]))
    story.append(HRFlowable(width="100%", thickness=0.6, color=BORDER_COLOR, spaceBefore=8, spaceAfter=6))
    story.append(
        Paragraph(
            "Reminder: ATS scores are transparent estimates, future recommended projects must not be "
            "listed as completed experience, and unverified hiring stages are labeled as industry estimates.",
            styles["small"],
        )
    )

    doc.build(story, onFirstPage=_add_footer, onLaterPages=_add_footer)
    return target_path
