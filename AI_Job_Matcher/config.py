"""Centralized configuration for AI Job Matcher & Interview Preparation System."""

from __future__ import annotations

import os
from pathlib import Path
from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")

# Application metadata
APP_NAME = "AI Job Matcher & Interview Preparation System"
APP_SHORT_NAME = "AI Job Matcher"
APP_VERSION = "1.0.0"

# Directories
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
ASSETS_DIR = BASE_DIR / "assets"
DATABASE_PATH = DATA_DIR / "job_matcher.db"

for directory in (DATA_DIR, REPORTS_DIR, ASSETS_DIR):
    directory.mkdir(parents=True, exist_ok=True)

# Gemini API configuration (never hardcode API keys)
DEFAULT_GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.6-flash").strip() or "gemini-3.6-flash"
AVAILABLE_GEMINI_MODELS = [
    "gemini-3.6-flash",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-2.5-flash",
]
# Automatic fallback chain when a model returns transient 503 / 429 overload errors
GEMINI_FALLBACK_MODELS = [
    m.strip()
    for m in os.getenv(
        "GEMINI_FALLBACK_MODELS",
        "gemini-3.5-flash-lite,gemini-3.8-flash,gemini-3.6-flash,gemini-2.5-flash",
    ).split(",")
    if m.strip()
]
GEMINI_TEMPERATURE = float(os.getenv("GEMINI_TEMPERATURE", "0.2"))
GEMINI_MAX_RETRIES = int(os.getenv("GEMINI_MAX_RETRIES", "2"))
GEMINI_RETRY_BASE_SECONDS = float(os.getenv("GEMINI_RETRY_BASE_SECONDS", "1.5"))
GEMINI_TIMEOUT_SECONDS = int(os.getenv("GEMINI_TIMEOUT_SECONDS", "60"))

# Embeddings configuration
EMBEDDING_MODEL_NAME = os.getenv(
    "EMBEDDING_MODEL_NAME", "sentence-transformers/all-MiniLM-L6-v2"
)
SEMANTIC_SIMILARITY_THRESHOLD = float(os.getenv("SEMANTIC_SIMILARITY_THRESHOLD", "0.62"))

# Upload & validation limits
MAX_PDF_SIZE_MB = 10
MIN_RESUME_TEXT_LENGTH = 80
MAX_RESUME_TEXT_CHARS = 30000
MAX_JD_TEXT_CHARS = 20000

# Experience levels
EXPERIENCE_LEVELS = [
    "Fresher",
    "1–3 years",
    "3–5 years",
    "5+ years",
]

# Transparent 100-point ATS scoring weights
ATS_WEIGHTS = {
    "technical_skills": 30,
    "keyword_match": 20,
    "project_experience": 20,
    "experience_requirements": 15,
    "education_requirements": 10,
    "structure_readability": 5,
}
assert sum(ATS_WEIGHTS.values()) == 100, "ATS weights must sum to 100."

# Single source of truth for ATS category display labels (used by UI and PDF report)
ATS_CATEGORY_LABELS = {
    "technical_skills": "Technical Skills Match",
    "keyword_match": "JD Keyword Match",
    "project_experience": "Relevant Project Experience",
    "experience_requirements": "Experience Requirements",
    "education_requirements": "Education Requirements",
    "structure_readability": "Resume Structure & Readability",
}

# Transparent skill match credit multipliers (exact > equivalent > related > missing)
EXACT_SKILL_CREDIT = 1.00
EQUIVALENT_SKILL_CREDIT = 0.90
RELATED_SKILL_CREDIT = 0.50

# Weighting between mandatory vs preferred technical skills inside the 30-pt Technical Skills bucket
MANDATORY_SKILL_SHARE = 0.78
PREFERRED_SKILL_SHARE = 0.22

# Interview question categories (exact 10 required categories)
QUESTION_CATEGORIES = [
    "Python Technical Questions",
    "SQL Questions",
    "Machine Learning Questions",
    "Deep Learning Questions",
    "Generative AI Questions",
    "RAG and LLM Questions",
    "Coding Questions",
    "Project-Based Questions",
    "HR Questions",
    "Managerial Questions",
]


def get_gemini_api_key(override_key: str | None = None) -> str:
    """Return Gemini API key from explicit override or environment variable."""
    if override_key and override_key.strip():
        return override_key.strip()
    return os.getenv("GEMINI_API_KEY", "").strip()
