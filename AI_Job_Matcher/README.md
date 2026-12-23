# AI Job Matcher & Interview Preparation System

An end-to-end Generative AI career platform powered by the **Google Gemini API (`google-genai` SDK)**, **Sentence Transformers + FAISS**, **PyPDF**, **SQLite**, **Plotly**, **ReportLab**, and **Streamlit**.

Built for **freshers and experienced candidates** to analyze resumes objectively, compute a transparent 100-point estimated ATS compatibility score, identify skill gaps, get honest role-specific future project recommendations, research company hiring processes, predict interview rounds, practice with a 10-category question bank and AI mock interviewer, and export a polished PDF Job Readiness Report.

---

## Key Features

1. **Home Dashboard & Input Validation** — Upload a PDF resume, specify company name, role, experience level (`Fresher`, `1–3 years`, `3–5 years`, `5+ years`), optional required skills, and full job description with full pre-flight validation.
2. **Grounded Resume Analyzer** — Extracts PDF text via `PyPDF` and converts it into structured JSON using Gemini schema-constrained output (`response_schema`). **Never fabricates** qualifications, skills, projects, or metrics absent from the resume.
3. **Transparent 100-Point ATS Scorer** — Deterministic Python scoring model (no black-box LLM arithmetic!) combined with Gemini semantic interpretation:
   - Technical Skills Match: **30 pts**
   - Job Description Keyword Match: **20 pts**
   - Relevant Project Experience: **20 pts**
   - Experience Requirements: **15 pts**
   - Education Requirements: **10 pts**
   - Resume Structure & Readability: **5 pts**
   > *Clearly labeled as an estimated compatibility score — not a company's proprietary ATS score.*
4. **Resume Guidance & Project Recommendations** — Strictly separates **existing resume projects** from **suggested future portfolio projects**. Recommends role-specific projects (e.g., RAG PDF Chatbot, Multi-Agent Research Assistant, Document Intelligence System) with tech stack, features, difficulty, and post-completion bullet templates, plus honest phrasing upgrades for existing bullets.
5. **Company Research & Interview Round Prediction** — Uses a **two-step Google Search grounding pipeline** (Search tool first, structured JSON extraction second) when available. Clearly separates verified public sources from AI-generated industry estimates — never fabricates company-specific hiring claims.
6. **10-Category Personalized Interview Question Generator** — Tailored questions across Python, SQL, Machine Learning, Deep Learning, Generative AI, RAG & LLMs, Coding, Project-Based, HR, and Managerial categories with difficulty, expected answers, explanations, related concepts, and follow-ups.
7. **Interactive AI Mock Interview Simulator** — One question at a time with 0–10 scoring, technical accuracy & conceptual depth evaluation, missing concepts, improved model answer, follow-up questions, progress tracking, and an end-of-session performance report.
8. **Downloadable PDF Final Job Readiness Report** — Export a branded purple-and-blue ReportLab PDF consolidating every section.
9. **Local SQLite Persistence & Privacy Controls** — Saves candidate sessions, ATS scores, research, questions, and mock interview history locally in SQLite with one-click session deletion and full data wipe. **API keys are never stored in the database.**

---

## Architecture Overview

```text
User (Streamlit Dashboard — app.py)
   │
   ├── 1. Input & Validation ──► modules/resume_parser.py (PyPDF)
   ├── 2. Grounded Extraction ─► modules/resume_analyzer.py (Gemini JSON Schema)
   ├── 3. Skill & Vector Match ► modules/skill_extractor.py (Lexicon + Sentence Transformers + FAISS)
   ├── 4. 100-pt ATS Scoring ──► modules/ats_scorer.py (Deterministic Python + Gemini Interpretation)
   ├── 5. Resume Guidance ─────► modules/project_recommender.py (Existing vs Future Projects)
   ├── 6. Company Research ────► modules/company_research.py (2-Step Google Search Grounding)
   ├── 7. Round Prediction ────► modules/interview_predictor.py (Source-Labeled Estimates)
   ├── 8. Question Generator ──► modules/question_generator.py (10 Targeted Categories)
   ├── 9. Mock Interviewer ────► modules/answer_evaluator.py (0–10 Rubric + Summary Report)
   └── 10. Final PDF Export ───► modules/report_generator.py (ReportLab PDF)
                                        │
        Shared Utilities (utils/) ◄─────┴─────► SQLite Database (database/)
        - gemini_client.py (google-genai SDK, retries, backoff, model listing)
        - prompt_templates.py (grounded anti-hallucination prompts)
        - helpers.py (validation, JSON recovery, text cleaning)
```

---

## Why Each Technology Is Used

| Technology | Role in System |
| :--- | :--- |
| **Python 3.10+** | Core backend language with rich AI/ML and PDF ecosystem |
| **Google Gemini API (`google-genai`)** | Official modern SDK for structured JSON outputs, reasoning, evaluation, and Search grounding |
| **Streamlit** | Rapid, interactive, responsive dashboard UI with purple-blue custom CSS |
| **PyPDF** | Reliable text extraction from uploaded text-based PDF resumes |
| **Sentence Transformers** | Dense semantic embeddings (`all-MiniLM-L6-v2`) to match conceptually similar skills & projects |
| **FAISS (`faiss-cpu`)** | Fast cosine-similarity vector indexing (`IndexFlatIP`) for semantic skill & project matching |
| **SQLite** | Zero-config local relational DB for session history and mock attempts (no API keys stored) |
| **Pandas & NumPy** | Tabular analytics, category averages, and vector array operations |
| **Plotly** | Interactive ATS gauge, breakdown bars, and mock interview score visualizations |
| **ReportLab** | Programmatic generation of polished, downloadable PDF job readiness reports |
| **python-dotenv** | Securely loads `GEMINI_API_KEY` and `GEMINI_MODEL` from `.env` outside source code |

---

## Project Folder Structure

```text
AI_Job_Matcher/
├── app.py                        # Main Streamlit dashboard (8 views)
├── config.py                     # Centralized config, ATS weights & model defaults
├── requirements.txt              # Python dependencies
├── .env                          # Local API key config (gitignored — NEVER commit)
├── .env.example                  # Safe environment template for GitHub
├── .gitignore                    # Blocks .env, SQLite DB, venv, generated PDFs
├── modules/
│   ├── resume_parser.py
│   ├── resume_analyzer.py
│   ├── skill_extractor.py
│   ├── ats_scorer.py
│   ├── project_recommender.py
│   ├── company_research.py
│   ├── interview_predictor.py
│   ├── question_generator.py
│   ├── answer_evaluator.py
│   └── report_generator.py
├── database/
│   ├── db_connection.py
│   └── db_operations.py
├── utils/
│   ├── gemini_client.py
│   ├── prompt_templates.py
│   └── helpers.py
├── assets/
│   └── style.css                 # Custom purple & blue theme
├── reports/                      # Exported PDF reports (gitignored)
├── tests/
│   └── test_modules.py           # Automated unit & integration tests
└── README.md
```

---

## Running Locally on Windows 11

### 1. Open Terminal in the Project Directory

```powershell
cd "d:\gen Ai project\AI_Job_Matcher"
```

### 2. Create & Activate a Virtual Environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

> If PowerShell blocks activation, run once: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

### 3. Install Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. Configure Your Gemini API Key

1. Get a key from [Google AI Studio](https://aistudio.google.com/apikey).
2. Open `.env` (or copy `.env.example` to `.env`):

```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
GEMINI_MODEL=gemini-3.6-flash
```

*(You can also switch models or enter a session-only key directly in the app sidebar under **Gemini API & Model Settings**.)*

### 5. Run the Application

```powershell
streamlit run app.py
```

Your browser will open automatically at `http://localhost:8501`.

### 6. Run Automated Tests

```powershell
pytest -v
```

---

## GitHub Setup & Security Checklist

1. Confirm `.env` and `data/*.db` are **ignored** before committing:
   ```powershell
   git init
   git status
   ```
   Verify `.env`, `data/`, and `reports/*.pdf` do **not** appear in untracked files.
2. Push to your GitHub repository:
   ```powershell
   git add .
   git commit -m "Initial commit: AI Job Matcher & Interview Preparation System"
   git branch -M main
   git remote add origin https://github.com/<your-username>/AI-Job-Matcher.git
   git push -u origin main
   ```

## Deployment on Streamlit Community Cloud

1. Push the repository to GitHub (without `.env`).
2. Visit [share.streamlit.io](https://share.streamlit.io) and connect your repo.
3. Set the main file path to `app.py`.
4. Under **Advanced Settings → Secrets**, add:
   ```toml
   GEMINI_API_KEY = "your_actual_gemini_api_key_here"
   GEMINI_MODEL = "gemini-3.6-flash"
   ```
5. Click **Deploy**.

> **Note:** On Streamlit Community Cloud, local SQLite storage resets when the container restarts. For multi-user cloud persistence, swap `database/db_connection.py` to PostgreSQL or Supabase.

---

## Security & Integrity Principles

- **Zero hardcoded secrets:** `GEMINI_API_KEY` is read exclusively from `.env` or session-only sidebar input and is **never** written to SQLite or logs.
- **No fabricated resume data:** Resume analysis extracts only factual content present in the uploaded PDF.
- **Honest ATS score:** Transparent deterministic weights clearly labeled as an estimate.
- **Project integrity:** Future recommended projects are explicitly flagged *not to be listed as completed experience*.
- **Research transparency:** Verified public web grounding sources are clearly separated from AI-generated industry estimates.
