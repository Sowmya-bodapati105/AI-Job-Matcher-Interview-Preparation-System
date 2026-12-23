"""Unit & integration tests for AI Job Matcher modules (offline, deterministic)."""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from reportlab.pdfgen import canvas

# Ensure project root is importable
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config import ATS_WEIGHTS, QUESTION_CATEGORIES
from database.db_connection import init_database
from database.db_operations import (
    create_or_update_session,
    delete_all_data,
    delete_session,
    list_sessions,
    load_full_session,
    save_ats_score,
    save_company_research,
    save_interview_questions,
    save_mock_interview_attempt,
    save_mock_summary,
    save_project_recommendations,
    save_resume_analysis,
)
from modules.answer_evaluator import evaluate_interview_answer, generate_mock_interview_summary
from modules.ats_scorer import calculate_ats_score
from modules.company_research import research_company_hiring
from modules.interview_predictor import predict_interview_rounds
from modules.project_recommender import generate_project_guidance
from modules.question_generator import generate_interview_questions
from modules.report_generator import generate_final_pdf_report
from modules.resume_analyzer import analyze_resume, compute_experience_breakdown
from modules.resume_parser import parse_resume_pdf
from modules.skill_extractor import canonicalize_skill, compare_skills, extract_jd_keywords, extract_known_skills
from utils.helpers import (
    clean_text,
    compute_mock_stats,
    compute_report_completeness,
    extract_json_from_text,
    parse_skills_input,
    validate_job_inputs,
    validate_uploaded_pdf,
)

SAMPLE_RESUME_TEXT = """
Aarav Sharma
Email: aarav.sharma@example.com | Phone: +91 9876543210 | Bengaluru, India

Summary
Computer Science graduate passionate about Python, Machine Learning, and Generative AI systems.

Education
B.Tech in Computer Science and Engineering, XYZ Institute of Technology, 2025, CGPA: 8.6/10

Technical Skills
Programming: Python, SQL, C++
Frameworks & Tools: Pandas, NumPy, Scikit-learn, PyTorch, LangChain, FAISS, Streamlit, FastAPI, Git

Projects
1. AI PDF Chatbot using RAG
Built a retrieval-augmented chatbot using Python, LangChain, FAISS, and Streamlit to answer questions from uploaded PDF documents with source citations.

2. Student Performance Predictor
Developed a regression and classification pipeline using Pandas, NumPy, and Scikit-learn with interactive Plotly visualizations.

Internships
Machine Learning Intern, Demo Analytics Pvt Ltd (May 2024 - Aug 2024)
- Built preprocessing scripts in Python and SQL for tabular datasets.
- Evaluated ML models using cross-validation and accuracy metrics.
""".strip()

SAMPLE_JD = """
We are hiring a GenAI Engineer (Fresher / Entry-Level) to design and build LLM-powered applications.
Requirements:
- Strong proficiency in Python and SQL.
- Hands-on experience with Generative AI, LLMs, RAG, LangChain, and Vector Databases (FAISS or Pinecone).
- Experience building APIs with FastAPI and prototypes with Streamlit.
- Familiarity with Docker, AWS, and MLOps is a strong plus.
- Bachelor's degree in Computer Science, AI, Data Science, or related field.
""".strip()

SAMPLE_RESUME_ANALYSIS = {
    "candidate_name": "Aarav Sharma",
    "email": "aarav.sharma@example.com",
    "phone": "+91 9876543210",
    "location": "Bengaluru, India",
    "links": [],
    "candidate_profile_summary": "Computer Science graduate experienced in Python, ML, and RAG projects.",
    "education": [
        {
            "degree": "B.Tech in Computer Science and Engineering",
            "institution": "XYZ Institute of Technology",
            "graduation_year": "2025",
            "score_or_gpa": "8.6/10",
            "details": "",
        }
    ],
    "technical_skills": ["Machine Learning", "Generative AI", "RAG", "Vector Databases"],
    "programming_languages": ["Python", "SQL", "C++"],
    "frameworks_and_tools": ["Pandas", "NumPy", "Scikit-learn", "PyTorch", "LangChain", "FAISS", "Streamlit", "FastAPI", "Git"],
    "work_experience": [
        {
            "role": "Machine Learning Intern",
            "company": "Demo Analytics Pvt Ltd",
            "duration": "May 2024 - Aug 2024",
            "is_internship": True,
            "highlights": ["Built Python and SQL preprocessing pipelines."],
            "technologies": ["Python", "SQL"],
        }
    ],
    "projects": [
        {
            "title": "AI PDF Chatbot using RAG",
            "project_type": "Personal",
            "description": "RAG chatbot over PDF documents using LangChain, FAISS, and Streamlit.",
            "technologies": ["Python", "LangChain", "FAISS", "Streamlit"],
            "highlights": ["Implemented vector search and source citations."],
        },
        {
            "title": "Student Performance Predictor",
            "project_type": "Academic",
            "description": "ML pipeline with Pandas, NumPy, and Scikit-learn.",
            "technologies": ["Python", "Pandas", "NumPy", "Scikit-learn"],
            "highlights": ["Built interactive dashboards."],
        },
    ],
    "certifications": [],
    "achievements": [],
    "estimated_years_experience": 0.3,
    "all_skills_flat": [
        "Python", "SQL", "C++", "Pandas", "NumPy", "Scikit-learn", "PyTorch",
        "LangChain", "FAISS", "Streamlit", "FastAPI", "Git", "Machine Learning",
        "Generative AI", "RAG", "Vector Databases",
    ],
}


def _create_sample_pdf(path: Path, text: str) -> bytes:
    c = canvas.Canvas(str(path))
    y = 780
    for line in text.splitlines():
        c.drawString(50, y, line[:95])
        y -= 16
        if y < 60:
            c.showPage()
            y = 780
    c.save()
    return path.read_bytes()


def test_helpers_validation_and_json_parsing():
    assert clean_text("Hello\x00  world\r\n\r\n\r\ntest") == "Hello world\n\ntest"
    assert parse_skills_input("Python, SQL; FastAPI\npython") == ["Python", "SQL", "FastAPI"]

    ok, _ = validate_uploaded_pdf("resume.pdf", b"%PDF-1.4 sample bytes")
    assert ok is True
    ok_bad, msg = validate_uploaded_pdf("resume.docx", b"abc")
    assert ok_bad is False and "PDF" in msg

    ok_inputs, errs = validate_job_inputs("Acme", "GenAI Engineer", SAMPLE_JD, "Fresher", SAMPLE_RESUME_TEXT)
    assert ok_inputs is True and errs == []

    ok_short, errs_short = validate_job_inputs("A", "X", "short", "", "too short")
    assert ok_short is False and len(errs_short) >= 4

    parsed = extract_json_from_text("Here is JSON:\n```json\n{\"score\": 85, \"ok\": true}\n```")
    assert parsed == {"score": 85, "ok": True}


def test_resume_parser_pdf_roundtrip(tmp_path: Path):
    pdf_bytes = _create_sample_pdf(tmp_path / "sample_resume.pdf", SAMPLE_RESUME_TEXT)
    parsed = parse_resume_pdf(pdf_bytes, "sample_resume.pdf")
    assert parsed["page_count"] >= 1
    assert "Aarav Sharma" in parsed["text"]
    assert "Python" in parsed["text"]

    bad_pdf_raised = False
    try:
        parse_resume_pdf(b"not a pdf", "bad.pdf")
    except ValueError:
        bad_pdf_raised = True
    assert bad_pdf_raised, "Expected ValueError for invalid PDF bytes"


def test_skill_extractor_and_matching_offline():
    # Synonym normalization prevents false misses
    assert canonicalize_skill("sklearn") == "Scikit-learn"
    assert canonicalize_skill("postgres") == "SQL"
    assert canonicalize_skill("gen ai") == "Generative AI"
    assert canonicalize_skill("k8s") == "Kubernetes"

    skills = extract_known_skills(SAMPLE_JD)
    assert "Python" in skills
    assert "SQL" in skills
    assert "RAG" in skills

    # Non-skill keywords MUST exclude already-scored technical skills (zero double counting)
    kws = extract_jd_keywords(SAMPLE_JD, exclude_skills=skills)
    assert len(kws) > 0
    assert "python" not in {k.lower() for k in kws}
    assert "sql" not in {k.lower() for k in kws}

    comp = compare_skills(
        SAMPLE_RESUME_TEXT,
        SAMPLE_RESUME_ANALYSIS,
        SAMPLE_JD,
        "postgres, sklearn, Docker, AWS, ChromaDB",
        use_embeddings=False,
    )
    # Exact or equivalent hit counts postgres->SQL, sklearn->Scikit-learn (never marked missing!)
    matched_exact_or_equiv = set(comp["exact_matches"]) | set(comp["equivalent_matches"])
    assert "SQL" in matched_exact_or_equiv
    assert "Scikit-learn" in matched_exact_or_equiv
    assert "Docker" in comp["missing_skills"]
    assert "AWS" in comp["missing_skills"]
    # All 4 tiers must be strictly disjoint
    e_set = set(comp["exact_matches"])
    eq_set = set(comp["equivalent_matches"])
    r_set = set(comp["related_skills"])
    m_set = set(comp["missing_skills"])
    assert e_set.isdisjoint(eq_set)
    assert e_set.isdisjoint(r_set)
    assert eq_set.isdisjoint(r_set)
    assert (e_set | eq_set | r_set).isdisjoint(m_set)


def test_six_ats_scenarios():
    # Scenario 1 & 4: Metrum AI strong fresher match + optional/preferred skills
    metrum_jd = (
        "Company: Metrum AI\n"
        "Position: AI Engineering Intern\n"
        "Requirements:\n"
        "- 2026 graduates or 2027 final-semester students.\n"
        "- B.Tech / BE / M.Tech / M.Sc / MCA in CS, AI/ML, ECE or related fields.\n"
        "- Strong Python fundamentals.\n"
        "- AI Agents, LLMs, Linux, Kubernetes or GPUs are advantages."
    )
    metrum_resume_text = (
        "Ananya Rao | ananya@example.com | +91 9876543210\n"
        "B.Tech Artificial Intelligence and Data Science (2022-2026)\n"
        "Skills: Python, SQL, Machine Learning, NLP, LangChain, RAG, Ollama, Llama 3.2, FAISS, "
        "Hugging Face Embeddings, Prompt Engineering.\n"
        "Internship: AI/ML Intern, Nova AI Labs (May 2025 - Oct 2025)\n"
        "Projects: PDF-based Question Answering System using Python, LangChain, RAG, Ollama, Llama 3.2, "
        "FAISS, and Hugging Face Embeddings to retrieve relevant passages and answer user questions."
    )
    metrum_ra = {
        "email": "ananya@example.com",
        "phone": "+91 9876543210",
        "education": [{"degree": "B.Tech Artificial Intelligence and Data Science", "institution": "Tech U", "graduation_year": "2026"}],
        "technical_skills": ["Machine Learning", "NLP", "RAG", "Prompt Engineering"],
        "programming_languages": ["Python", "SQL"],
        "frameworks_and_tools": ["LangChain", "Ollama", "Llama 3.2", "FAISS", "Hugging Face Embeddings"],
        "work_experience": [{"role": "AI/ML Intern", "company": "Nova AI Labs", "duration": "May 2025 - Oct 2025", "is_internship": True}],
        "projects": [{
            "title": "PDF-based Question Answering System",
            "description": "Built a PDF Question Answering System using RAG, LangChain, FAISS, Ollama, Llama 3.2, and Hugging Face Embeddings.",
            "technologies": ["Python", "LangChain", "FAISS", "Ollama", "Llama 3.2", "Hugging Face Embeddings", "RAG"],
            "highlights": ["Implemented semantic retrieval and local LLM generation for PDFs."],
        }],
        "all_skills_flat": ["Python", "SQL", "Machine Learning", "NLP", "LangChain", "RAG", "Ollama", "Llama 3.2", "FAISS", "Hugging Face Embeddings", "Prompt Engineering"],
    }
    s1 = calculate_ats_score(
        resume_text=metrum_resume_text,
        resume_analysis=metrum_ra,
        company_name="Metrum AI",
        job_role="AI Engineering Intern",
        job_description=metrum_jd,
        experience_level="Fresher",
        use_embeddings=False,
        use_gemini_interpretation=False,
    )
    assert s1["category_scores"]["education_requirements"] == 10.0, f"B.Tech in OR-list should earn 10/10: {s1['category_scores']}"
    assert "Python" in s1["exact_matches"]
    assert "LLMs" in s1["equivalent_matches"]
    assert "Kubernetes" in s1["missing_preferred_skills"]
    assert "Kubernetes" not in s1["missing_mandatory_skills"]
    assert 65 <= s1["total_score"] <= 95, f"Expected fair strong score, got {s1['total_score']}"

    # Scenario 2: Partial match (Python + basic ML, missing Docker, FastAPI, Kubernetes, RAG)
    partial_jd = (
        "Requirements:\n"
        "- Strong Python, SQL, FastAPI, Docker, and RAG experience.\n"
        "- Build LLM-powered APIs and deploy containerized services.\n"
        "- Kubernetes is a plus."
    )
    partial_ra = {
        "email": "dev@example.com",
        "phone": "+91 9000000001",
        "education": [{"degree": "B.Tech Computer Science", "institution": "College"}],
        "programming_languages": ["Python", "SQL"],
        "technical_skills": ["Machine Learning"],
        "frameworks_and_tools": ["Pandas", "NumPy"],
        "work_experience": [],
        "projects": [{"title": "House Price Model", "description": "Built regression model with Pandas and NumPy.", "technologies": ["Python", "Pandas", "NumPy"], "highlights": ["Evaluated error metrics."]}],
        "all_skills_flat": ["Python", "SQL", "Machine Learning", "Pandas", "NumPy"],
    }
    s2 = calculate_ats_score(
        resume_text="B.Tech Computer Science. Python, SQL, Machine Learning, Pandas, NumPy. House Price Model. dev@example.com +91 9000000001",
        resume_analysis=partial_ra,
        company_name="Cloud AI",
        job_role="GenAI Engineer",
        job_description=partial_jd,
        experience_level="Fresher",
        use_embeddings=False,
        use_gemini_interpretation=False,
    )
    assert "Docker" in s2["missing_mandatory_skills"]
    assert "Kubernetes" in s2["missing_preferred_skills"]
    assert 25 <= s2["total_score"] < s1["total_score"]

    # Scenario 3: Very few relevant skills (unrelated domain resume)
    weak_ra = {
        "email": "sales@example.com",
        "phone": "+91 9000000002",
        "education": [{"degree": "B.A. History", "institution": "Arts College"}],
        "programming_languages": [],
        "technical_skills": ["Cold Calling", "Sales"],
        "frameworks_and_tools": ["CRM"],
        "work_experience": [],
        "projects": [],
        "all_skills_flat": ["Cold Calling", "Sales", "CRM"],
    }
    s3 = calculate_ats_score(
        resume_text="B.A. History graduate skilled in Cold Calling, Sales, and CRM management. sales@example.com +91 9000000002",
        resume_analysis=weak_ra,
        company_name="Cloud AI",
        job_role="GenAI Engineer",
        job_description=partial_jd,
        experience_level="Fresher",
        use_embeddings=False,
        use_gemini_interpretation=False,
    )
    assert s3["total_score"] < 35, f"Unrelated resume should score low, got {s3['total_score']}"
    assert s3["category_scores"]["project_experience"] == 0.0

    # Scenario 5: Synonyms instead of exact JD terms (Vector Search -> FAISS, LLMs -> Llama 3.2, LLM App Dev -> PDF QA)
    syn_jd = "Required: Python, Vector Search, LLMs, RAG, LLM Application Development."
    syn_comp = compare_skills(
        metrum_resume_text,
        metrum_ra,
        syn_jd,
        use_embeddings=False,
    )
    assert "Python" in syn_comp["exact_matches"]
    assert "Vector Search" in syn_comp["equivalent_matches"]
    assert "LLMs" in syn_comp["equivalent_matches"]
    assert "LLM Application Development" in syn_comp["equivalent_matches"]
    assert syn_comp["missing_mandatory_skills"] == []

    # Scenario 6: Different/creative project title vs title-only anti-gaming check
    alt_ra = {
        **metrum_ra,
        "projects": [
            {
                "title": "DocuSense",  # unrelated creative name!
                "description": "Implemented semantic retrieval over enterprise PDFs using Python, LangChain, FAISS, Ollama, Llama 3.2, and RAG.",
                "technologies": ["Python", "LangChain", "FAISS", "Ollama", "Llama 3.2", "RAG"],
                "highlights": ["Built local LLM question answering pipeline."],
            },
            {
                "title": "AI Engineering RAG LLM Python Agent",  # keyword-stuffed title ONLY, zero substance!
                "description": "",
                "technologies": [],
                "highlights": [],
            },
        ],
    }
    s6 = calculate_ats_score(
        resume_text=metrum_resume_text,
        resume_analysis=alt_ra,
        company_name="Metrum AI",
        job_role="AI Engineering Intern",
        job_description=metrum_jd,
        experience_level="Fresher",
        use_embeddings=False,
        use_gemini_interpretation=False,
    )
    eval_by_title = {p["title"]: p for p in s6["project_evaluations"]}
    assert eval_by_title["DocuSense"]["relevance_score"] > eval_by_title["AI Engineering RAG LLM Python Agent"]["relevance_score"]

    # Ensure all scores remain strictly in [0, 100]
    for s in (s1, s2, s3, s6):
        assert 0.0 <= s["total_score"] <= 100.0


def test_experience_breakdown_date_math_and_separation():
    resume_data = {
        "work_experience": [
            {
                "role": "ML Intern",
                "company": "Alpha Labs",
                "duration": "May 2024 - Aug 2024",
                "start_date": "May 2024",
                "end_date": "Aug 2024",
                "employment_type": "internship",
                "is_internship": True,
            },
            {
                "role": "Data Intern",
                "company": "Beta Co",
                "duration": "Jul 2024 - Sep 2024",  # overlaps Jul & Aug with Alpha Labs!
                "start_date": "Jul 2024",
                "end_date": "Sep 2024",
                "employment_type": "internship",
                "is_internship": True,
            },
            {
                "role": "Software Engineer",
                "company": "Gamma Tech",
                "duration": "Jan 2023 - Dec 2023",
                "start_date": "Jan 2023",
                "end_date": "Dec 2023",
                "employment_type": "full_time",
                "is_internship": False,
            },
            {
                "role": "Final Year Capstone Academic Project",
                "company": "",
                "duration": "Jan 2022 - May 2022",
                "employment_type": "full_time",
            },
        ],
        "projects": [{"title": "RAG Bot"}],
    }
    bd = compute_experience_breakdown(resume_data)
    # Full-time = 12 months (1.0 yr)
    assert bd["full_time_months"] == 12
    assert bd["full_time_years"] == 1.0
    # Overlapping internships May-Aug + Jul-Sep merge to May-Sep = 5 months (NOT 7!)
    assert bd["internship_months"] == 5
    # Academic project + regular project excluded from work exp
    assert bd["project_count_excluded"] == 2
    assert len(bd["excluded_academic_entries"]) == 1


def test_report_completeness_and_mock_stats():
    empty_comp = compute_report_completeness()
    assert empty_comp["completed"] == 0
    assert empty_comp["total"] == 8
    assert "Interview Rounds" in empty_comp["pending_names"]

    empty_stats = compute_mock_stats([])
    assert empty_stats["average_display"] == "Pending"
    assert empty_stats["count"] == 0

    stats = compute_mock_stats([
        {"category": "Python", "score": 8},
        {"category": "Python", "score": 6},
        {"category": "SQL", "score": 9},
    ])
    assert stats["count"] == 3
    assert stats["category_averages"]["Python"] == 7.0
    assert stats["category_averages"]["SQL"] == 9.0


def test_ats_scorer_deterministic_bounds():
    assert sum(ATS_WEIGHTS.values()) == 100
    result = calculate_ats_score(
        resume_text=SAMPLE_RESUME_TEXT,
        resume_analysis=SAMPLE_RESUME_ANALYSIS,
        company_name="Acme AI",
        job_role="GenAI Engineer",
        job_description=SAMPLE_JD,
        experience_level="Fresher",
        required_skills_input="Python, RAG, Docker",
        use_embeddings=False,
        use_gemini_interpretation=False,
    )
    assert 0 <= result["total_score"] <= 100
    assert abs(sum(result["category_scores"].values()) - result["total_score"]) < 0.2
    assert "proprietary" in result["disclaimer"].lower()
    assert "Python" in result["matching_skills"]
    assert "Docker" in result["missing_skills"]


def test_gemini_dependent_modules_with_mocks():
    with patch("modules.resume_analyzer.generate_structured_json", return_value=dict(SAMPLE_RESUME_ANALYSIS)):
        ra = analyze_resume(SAMPLE_RESUME_TEXT)
        assert ra["candidate_name"] == "Aarav Sharma"
        assert "Python" in ra["all_skills_flat"]

    mock_guidance = {
        "recommended_projects": [
            {
                "title": "Multi-Agent Research Assistant",
                "status": "Draft",
                "relevance_to_role": "Strong GenAI fit",
                "problem_statement": "Automate cited research",
                "technologies_required": ["Python", "LangGraph"],
                "skills_demonstrated": ["Agentic AI"],
                "main_features": ["Search", "Synthesis"],
                "difficulty": "Intermediate",
                "resume_description_template": "Built a multi-agent research tool.",
            }
        ],
        "existing_projects_to_highlight": [],
        "project_priority_order": [],
        "technical_skills_to_emphasize": ["Python", "RAG"],
        "missing_skills_to_learn": [{"skill": "Docker", "priority": "High", "recommended_action": "Containerize FastAPI app"}],
        "resume_bullet_improvements": [],
    }
    with patch("modules.project_recommender.generate_structured_json", return_value=mock_guidance):
        pg = generate_project_guidance(
            resume_analysis=SAMPLE_RESUME_ANALYSIS,
            company_name="Acme AI",
            job_role="GenAI Engineer",
            job_description=SAMPLE_JD,
            experience_level="Fresher",
            matching_skills=["Python"],
            missing_skills=["Docker"],
        )
        assert "Do Not List as Completed" in pg["recommended_projects"][0]["status"]
        assert "after building" in pg["recommended_projects"][0]["resume_description_template"].lower()

    mock_research = {
        "company_name": "Unknown Startup",
        "job_role": "GenAI Engineer",
        "information_source": "",
        "confidence_level": "Low",
        "overview": "Industry estimate.",
        "common_recruitment_stages": ["Screening", "Technical", "HR"],
        "technical_assessment_patterns": ["Python & RAG"],
        "coding_assessment_details": "Standard DSA",
        "hr_interview_stage": "Culture fit",
        "managerial_interview_stage": "Project deep dive",
        "role_specific_topics": ["RAG"],
        "estimated_round_count": "3-4 rounds",
        "verified_facts": [],
        "ai_inferences": ["Likely Python coding round."],
        "transparency_note": "",
    }
    with (
        patch("modules.company_research.generate_grounded_search_text", return_value=("", [], False)),
        patch("modules.company_research.generate_structured_json", return_value=mock_research),
    ):
        cr = research_company_hiring(
            company_name="Unknown Startup",
            job_role="GenAI Engineer",
            experience_level="Fresher",
        )
        assert cr["used_web_grounding"] is False
        assert "Industry-Based Estimate" in cr["information_source"]

    mock_rounds = {
        "estimated_total_rounds": 2,
        "prediction_basis": "",
        "summary": "2 sample rounds",
        "rounds": [
            {
                "round_number": 1,
                "round_name": "Technical Round",
                "source_basis": "",
                "purpose": "Assess Python & ML",
                "possible_questions": ["What is RAG?"],
                "important_topics": ["Python", "RAG"],
                "difficulty_level": "Medium",
                "preparation_strategy": "Review fundamentals",
                "confidence_level": "Medium",
            }
        ],
    }
    with patch("modules.interview_predictor.generate_structured_json", return_value=mock_rounds):
        ir = predict_interview_rounds(
            company_name="Unknown Startup",
            job_role="GenAI Engineer",
            experience_level="Fresher",
            job_description=SAMPLE_JD,
            company_research=cr,
        )
        assert ir["rounds"][0]["source_basis"] == "AI-Generated Industry Estimate"

    mock_qbank = {
        "questions": [
            {
                "category": cat,
                "question": f"Sample question for {cat}?",
                "difficulty": "Medium",
                "relevance_priority": "High",
                "expected_answer": "Structured answer",
                "explanation": "Concept explanation",
                "related_concept": cat,
                "follow_up_questions": ["Follow up?"],
            }
            for cat in QUESTION_CATEGORIES
        ],
        "prioritization_notes": "Tailored to GenAI Engineer.",
    }
    with patch("modules.question_generator.generate_structured_json", return_value=mock_qbank):
        qb = generate_interview_questions(
            company_name="Acme AI",
            job_role="GenAI Engineer",
            experience_level="Fresher",
            job_description=SAMPLE_JD,
            resume_analysis=SAMPLE_RESUME_ANALYSIS,
            interview_rounds=ir,
            questions_per_category=1,
        )
        assert qb["total_questions"] == 10
        assert set(qb["by_category"].keys()) == set(QUESTION_CATEGORIES)

    mock_eval = {
        "score": 8,
        "technical_accuracy_score": 8,
        "technical_accuracy_feedback": "Accurate",
        "conceptual_understanding_score": 8,
        "conceptual_understanding_feedback": "Clear",
        "strengths": ["Clear RAG pipeline explanation"],
        "missing_concepts": ["Reranking"],
        "improved_answer": "Model answer",
        "follow_up_questions": ["How would you evaluate faithfulness?"],
        "overall_feedback": "Strong answer.",
    }
    with patch("modules.answer_evaluator.generate_structured_json", return_value=mock_eval):
        ev = evaluate_interview_answer(
            company_name="Acme AI",
            job_role="GenAI Engineer",
            experience_level="Fresher",
            category="RAG and LLM Questions",
            question="Explain RAG.",
            candidate_answer="RAG retrieves relevant chunks and passes them as context to the LLM.",
        )
        assert ev["score"] == 8

    mock_summary = {
        "overall_verdict": "Strong candidate readiness.",
        "strongest_areas": ["RAG"],
        "areas_to_improve": ["Reranking"],
        "recommended_next_steps": ["Practice evaluation metrics"],
        "confidence_note": "Good progress.",
    }
    with patch("modules.answer_evaluator.generate_structured_json", return_value=mock_summary):
        ms = generate_mock_interview_summary(
            company_name="Acme AI",
            job_role="GenAI Engineer",
            experience_level="Fresher",
            mock_history=[{"category": "RAG and LLM Questions", "question": "Explain RAG.", "score": 8, "evaluation": ev}],
        )
        assert ms["average_score"] == 8.0


def test_gemini_fallback_on_503():
    from types import SimpleNamespace
    from utils.gemini_client import generate_structured_json

    called_models: list[str] = []

    def fake_generate_content(*, model, contents, config):
        called_models.append(model)
        if model == "gemini-3.6-flash":
            raise RuntimeError("503 UNAVAILABLE. This model is currently experiencing high demand.")
        return SimpleNamespace(text='{"status": "ok"}')

    fake_client = SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate_content))
    fake_types = SimpleNamespace(GenerateContentConfig=lambda **kwargs: kwargs)

    with (
        patch("utils.gemini_client._create_client", return_value=(fake_client, fake_types)),
        patch("utils.gemini_client.time.sleep", return_value=None),
    ):
        res = generate_structured_json(
            "Return status ok",
            {"type": "OBJECT", "properties": {"status": {"type": "STRING"}}},
            model="gemini-3.6-flash",
            max_retries=1,
        )
    assert res == {"status": "ok"}
    assert "gemini-3.6-flash" in called_models
    assert "gemini-3.5-flash-lite" in called_models


def test_sqlite_crud_and_pdf_report_generation(tmp_path: Path):
    db_file = tmp_path / "test_job_matcher.db"
    init_database(db_file)

    sid = create_or_update_session(
        company_name="Acme AI",
        job_role="GenAI Engineer",
        experience_level="Fresher",
        job_description=SAMPLE_JD,
        resume_filename="sample.pdf",
        resume_text=SAMPLE_RESUME_TEXT,
        candidate_name="Aarav Sharma",
        db_path=db_file,
    )
    ats = calculate_ats_score(
        resume_text=SAMPLE_RESUME_TEXT,
        resume_analysis=SAMPLE_RESUME_ANALYSIS,
        company_name="Acme AI",
        job_role="GenAI Engineer",
        job_description=SAMPLE_JD,
        experience_level="Fresher",
        use_embeddings=False,
        use_gemini_interpretation=False,
    )

    save_resume_analysis(sid, SAMPLE_RESUME_ANALYSIS, "Aarav Sharma", db_path=db_file)
    save_ats_score(sid, ats, db_path=db_file)
    save_project_recommendations(sid, {"recommended_projects": [], "honesty_notice": "Do not list future projects."}, db_path=db_file)
    save_company_research(sid, {"information_source": "Industry Estimate", "confidence_level": "Low", "overview": "Test"}, {"rounds": []}, db_path=db_file)
    save_interview_questions(sid, {"questions": [{"category": "Python Technical Questions", "difficulty": "Easy", "question": "What are generators?"}]}, db_path=db_file)
    save_mock_interview_attempt(
        sid,
        category="Python Technical Questions",
        question="What are generators?",
        expected_answer="Lazy iterators using yield.",
        candidate_answer="Functions using yield to produce items lazily.",
        evaluation={"score": 9},
        db_path=db_file,
    )
    save_mock_summary(sid, average_score=9.0, total_questions=1, summary={"overall_verdict": "Excellent", "average_score": 9.0, "total_questions": 1}, db_path=db_file)

    sessions = list_sessions(db_path=db_file)
    assert len(sessions) == 1
    assert sessions[0]["ats_score"] == ats["total_score"]

    loaded = load_full_session(sid, db_path=db_file)
    assert loaded is not None
    assert loaded["mock_history"][0]["score"] == 9.0

    # Ensure API keys are never stored anywhere in schema
    assert "api_key" not in loaded["session"]

    pdf_path = generate_final_pdf_report(
        session_info=loaded["session"],
        resume_analysis=loaded["resume_analysis"],
        ats_result=loaded["ats_result"],
        project_recommendations=loaded["project_recommendations"],
        company_research=loaded["company_research"],
        interview_rounds=loaded["interview_rounds"],
        interview_questions=loaded["interview_questions"],
        mock_history=loaded["mock_history"],
        mock_summary=loaded["mock_summary"],
        output_path=tmp_path / "report.pdf",
    )
    assert pdf_path.exists()
    assert pdf_path.read_bytes().startswith(b"%PDF")

    assert delete_session(sid, db_path=db_file) is True
    assert list_sessions(db_path=db_file) == []
    delete_all_data(db_path=db_file)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td)
        test_helpers_validation_and_json_parsing()
        print("PASS: test_helpers_validation_and_json_parsing")
        test_resume_parser_pdf_roundtrip(tmp)
        print("PASS: test_resume_parser_pdf_roundtrip")
        test_skill_extractor_and_matching_offline()
        print("PASS: test_skill_extractor_and_matching_offline")
        test_six_ats_scenarios()
        print("PASS: test_six_ats_scenarios")
        test_experience_breakdown_date_math_and_separation()
        print("PASS: test_experience_breakdown_date_math_and_separation")
        test_report_completeness_and_mock_stats()
        print("PASS: test_report_completeness_and_mock_stats")
        test_ats_scorer_deterministic_bounds()
        print("PASS: test_ats_scorer_deterministic_bounds")
        test_gemini_dependent_modules_with_mocks()
        print("PASS: test_gemini_dependent_modules_with_mocks")
        test_gemini_fallback_on_503()
        print("PASS: test_gemini_fallback_on_503")
        test_sqlite_crud_and_pdf_report_generation(tmp_path=tmp)
        print("PASS: test_sqlite_crud_and_pdf_report_generation")
    print("\nALL 10 TEST SUITES PASSED!")
