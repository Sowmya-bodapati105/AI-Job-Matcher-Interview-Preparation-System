"""Skill extraction, canonicalization, JD requirement classification & semantic matching.

Implements a 4-tier evidence-backed skill matching model (strictly disjoint, no double counting):
1. exact_matches      — exact canonical skill present verbatim in resume       (1.00 credit)
2. equivalent_matches — synonym/alias or proven tool equivalent in resume      (0.90 credit)
3. related_skills     — semantically adjacent/loosely related skill            (0.50 credit)
4. missing_skills     — split into missing_mandatory_skills & missing_preferred_skills (0.00)

Also classifies raw job description text into structured requirements:
- mandatory_skills
- preferred_skills
- mandatory_qualifications
- responsibilities
- education_requirements (handles OR-lists like "B.Tech / BE / M.Tech / M.Sc / MCA")
- experience_requirements
- domain_keywords (clean technical/role phrases only — excludes boilerplate & generic words)
"""

from __future__ import annotations

import logging
import re
from functools import lru_cache
from typing import Any

import numpy as np

from config import EMBEDDING_MODEL_NAME, SEMANTIC_SIMILARITY_THRESHOLD
from utils.helpers import deduplicate_strings, normalize_skill_token, parse_skills_input

logger = logging.getLogger(__name__)

# Curated technical skill taxonomy.
# Deliberately excludes overly broad generic words (e.g., "classification", "regression")
# so loose references never over-claim unrelated ML technologies.
SKILL_ALIASES: dict[str, list[str]] = {
    # Programming languages
    "Python": ["python", "python3", "python 3", "python programming"],
    "SQL": ["sql", "mysql", "postgresql", "postgres", "sqlite", "t-sql", "pl/sql", "mssql", "mariadb"],
    "Java": ["java", "java 8", "java 11", "java 17"],
    "C++": ["c++", "cpp", "c plus plus"],
    "C#": ["c#", "csharp", "c sharp", ".net", "dotnet"],
    "C": ["c programming", "ansi c"],
    "JavaScript": ["javascript", "js", "es6", "ecmascript"],
    "TypeScript": ["typescript", "ts"],
    "Go": ["golang", "go lang"],
    "R": ["r programming", "rstudio", "r-lang"],
    "Scala": ["scala"],
    "HTML/CSS": ["html", "css", "html5", "css3"],
    # Data & Analytics
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Scikit-learn": ["scikit-learn", "sklearn", "sk-learn", "scikit learn"],
    "SciPy": ["scipy"],
    "Matplotlib": ["matplotlib"],
    "Seaborn": ["seaborn"],
    "Plotly": ["plotly"],
    "Statistics": ["statistics", "probability", "hypothesis testing", "a/b testing", "bayesian", "statistical modeling"],
    "Data Visualization": ["data visualization", "data viz", "power bi", "powerbi", "tableau", "looker", "qlik"],
    "Excel": ["excel", "microsoft excel", "ms excel", "spreadsheets", "pivot tables"],
    "Time Series": ["time series", "time-series", "forecasting", "arima", "prophet"],
    "ETL / Data Pipelines": ["etl", "data pipeline", "data pipelines", "elt", "data engineering"],
    "Feature Engineering": ["feature engineering", "feature selection"],
    # ML / DL / AI
    "Machine Learning": ["machine learning", "ml", "ai/ml", "ml/ai", "supervised learning", "unsupervised learning"],
    "Deep Learning": ["deep learning", "dl", "neural network", "neural networks", "cnn", "rnn", "lstm", "gru"],
    "NLP": ["nlp", "natural language processing", "text mining", "spacy", "nltk", "text classification", "ner"],
    "Computer Vision": ["computer vision", "opencv", "object detection", "image segmentation", "yolo"],
    "PyTorch": ["pytorch", "torch"],
    "TensorFlow": ["tensorflow", "tf"],
    "Keras": ["keras"],
    "Transformers": ["transformers", "hugging face", "huggingface", "hf transformers", "bert"],
    # GenAI / LLM Stack
    "Generative AI": ["generative ai", "genai", "gen ai", "generative-ai"],
    "LLMs": [
        "llm",
        "llms",
        "large language model",
        "large language models",
        "foundation model",
        "foundation models",
        "gpt",
        "gpt-4",
        "gpt-4o",
        "llama",
        "llama 2",
        "llama 3",
        "llama 3.1",
        "llama 3.2",
        "mistral",
        "claude",
        "gemini",
        "ollama",
        "vllm",
        "local llm",
    ],
    "LLM Application Development": [
        "llm application",
        "llm applications",
        "llm application development",
        "llm-powered",
        "question answering system",
        "qa system",
        "pdf chatbot",
        "ai chatbot",
        "chatbot using rag",
    ],
    "RAG": ["rag", "retrieval augmented generation", "retrieval-augmented generation", "retrieval augmented"],
    "LangChain": ["langchain", "lang chain"],
    "LlamaIndex": ["llamaindex", "llama index", "llama-index"],
    "LangGraph": ["langgraph", "lang graph"],
    "Prompt Engineering": ["prompt engineering", "prompt design", "few-shot", "zero-shot", "chain of thought", "chain-of-thought"],
    "Fine-tuning": ["fine-tuning", "fine tuning", "finetuning", "lora", "qlora", "peft", "rlhf"],
    "AI Agents": ["ai agent", "ai agents", "multi-agent", "agentic ai", "agentic", "crewai", "autogen", "tool calling", "function calling"],
    "Embeddings": ["embeddings", "embedding", "word embeddings", "text embeddings", "sentence transformers", "sentence-transformers", "hugging face embeddings", "huggingface embeddings"],
    "Vector Search": [
        "vector search",
        "vector database",
        "vector databases",
        "vector db",
        "vector store",
        "semantic search",
        "similarity search",
        "faiss",
        "pinecone",
        "chroma",
        "chromadb",
        "weaviate",
        "qdrant",
        "milvus",
        "pgvector",
    ],
    "LLM Evaluation": ["llm evaluation", "ragas", "trulens", "hallucination evaluation", "guardrails"],
    "OpenAI API": ["openai", "openai api", "chatgpt api"],
    "Gemini API": ["gemini api", "google-genai", "google genai", "google gemini"],
    # Backend, API & UI
    "FastAPI": ["fastapi", "fast api"],
    "Flask": ["flask"],
    "Django": ["django"],
    "Node.js": ["node.js", "nodejs", "express.js", "expressjs"],
    "React": ["react", "react.js", "reactjs", "next.js", "nextjs"],
    "Streamlit": ["streamlit"],
    "Gradio": ["gradio"],
    "REST API": ["rest api", "restful", "restful api", "rest apis", "api development", "http api"],
    "GraphQL": ["graphql"],
    "Microservices": ["microservices", "microservice"],
    "Pydantic": ["pydantic"],
    "SQLAlchemy": ["sqlalchemy", "orm"],
    # DevOps, Cloud, Systems & Hardware
    "Docker": ["docker", "containerization", "containers", "dockerfile"],
    "Kubernetes": ["kubernetes", "k8s", "helm"],
    "Linux": ["linux", "unix", "bash", "shell scripting", "ubuntu"],
    "GPUs / CUDA": ["gpu", "gpus", "cuda", "gpu acceleration", "nvidia gpu", "tensorrt", "rocm"],
    "Git": ["git", "github", "gitlab", "bitbucket", "version control"],
    "CI/CD": ["ci/cd", "cicd", "github actions", "jenkins", "gitlab ci", "continuous integration"],
    "AWS": ["aws", "amazon web services", "sagemaker", "bedrock", "ec2", "s3", "aws lambda"],
    "GCP": ["gcp", "google cloud", "google cloud platform", "vertex ai", "bigquery"],
    "Azure": ["azure", "microsoft azure", "azure openai", "azure ml"],
    "MLOps": ["mlops", "mlflow", "kubeflow", "weights & biases", "wandb", "dvc", "model deployment", "model monitoring"],
    "Apache Spark": ["spark", "pyspark", "apache spark"],
    "Airflow": ["airflow", "apache airflow"],
    "Kafka": ["kafka", "apache kafka"],
    "MongoDB": ["mongodb", "mongo", "nosql"],
    "Redis": ["redis"],
    "Data Structures & Algorithms": ["dsa", "data structures", "algorithms", "data structures and algorithms"],
    "Unit Testing": ["pytest", "unittest", "unit testing", "automated testing", "tdd"],
    "Agile / Scrum": ["agile", "scrum", "kanban", "jira"],
}

# Explicit equivalent-evidence rules: (canonical JD skill, resume regex evidence pattern, human label)
# These award EQUIVALENT credit (0.90) with clear, auditable resume evidence — never invented.
EQUIVALENT_EVIDENCE_RULES: list[tuple[str, str, str]] = [
    ("LLMs", r"\b(llama\s*\d(?:\.\d)?|ollama|gpt-?4[o]?|mistral|claude|gemini|vllm)\b", "LLM runtime/model used"),
    ("Vector Search", r"\b(faiss|pinecone|chroma(?:db)?|weaviate|qdrant|milvus|pgvector)\b", "Vector store/index used"),
    ("RAG", r"\b(retrieval[- ]augmented generation|pdf[- ]based question answering|rag pipeline|document qa)\b", "RAG/doc-QA workflow built"),
    ("LLM Application Development", r"\b(pdf[- ]based question answering|question answering system|rag chatbot|ai chatbot|langchain|llamaindex)\b", "LLM app built/framework used"),
    ("Machine Learning", r"\b(scikit[- ]?learn|sklearn|xgboost|lightgbm|catboost|random forest)\b", "ML library/model used"),
    ("Embeddings", r"\b(hugging\s*face embeddings|sentence[- ]transformers|text embeddings|openai embeddings)\b", "Embedding model used"),
    ("Deep Learning", r"\b(pytorch|tensorflow|keras|transformer architecture|cnn|lstm)\b", "DL framework/architecture used"),
    ("NLP", r"\b(spacy|nltk|transformers|hugging\s*face|bert|text mining|named entity recognition)\b", "NLP library/model used"),
    ("SQL", r"\b(postgresql|postgres|mysql|sqlite|mssql|mariadb|pl/sql|t-sql)\b", "SQL dialect/DBMS used"),
    ("Kubernetes", r"\b(k8s|helm)\b", "Kubernetes tooling"),
    ("Docker", r"\b(dockerfile|docker compose|containerization)\b", "Containerization tooling"),
    ("CI/CD", r"\b(github actions|jenkins|gitlab ci|azure devops)\b", "CI/CD tool"),
    ("Git", r"\b(github|gitlab|bitbucket|version control)\b", "Git platform/VCS"),
]

# Strictly curated adjacent/related families (award RELATED credit 0.50, NEVER full credit!)
RELATED_SKILL_GROUPS: list[set[str]] = [
    {"Vector Search", "Embeddings", "RAG"},
    {"LangChain", "LlamaIndex", "LangGraph", "AI Agents"},
    {"OpenAI API", "Gemini API", "LLMs", "Generative AI"},
    {"LLM Application Development", "RAG", "LangChain", "Prompt Engineering"},
    {"PyTorch", "TensorFlow", "Keras", "Deep Learning"},
    {"FastAPI", "Flask", "Django", "REST API"},
    {"Streamlit", "Gradio"},
    {"AWS", "GCP", "Azure"},
    {"Docker", "Kubernetes", "CI/CD"},
    {"Pandas", "NumPy", "SciPy"},
    {"Matplotlib", "Seaborn", "Plotly", "Data Visualization"},
    {"NLP", "Transformers", "LLMs"},
    {"MLOps", "Docker", "CI/CD"},
    {"Machine Learning", "Deep Learning", "Statistics"},
]

# Preferred / optional phrasing markers in JD lines/clauses
_PREFERRED_MARKERS = re.compile(
    r"\b("
    r"preferred|nice to have|nice-to-have|good to have|good-to-have|"
    r"bonus|plus|advantage|advantages|optional|desirable|"
    r"added advantage|is a plus|are a plus|are advantages|is an advantage|"
    r"exposure to|familiarity with .* (?:is a plus|preferred|advantage)"
    r")\b",
    re.IGNORECASE,
)

# Degree markers used to separate education clauses from domain keywords
_DEGREE_TOKENS = {
    "b.tech", "btech", "be", "b.e", "b.s", "bs", "bsc", "b.sc", "bca", "bachelor", "bachelors",
    "m.tech", "mtech", "me", "m.e", "m.s", "ms", "msc", "m.sc", "mca", "master", "masters", "phd",
    "ece", "eee", "cse", "cs", "it", "diploma", "graduate", "graduates", "semester", "final-semester",
}

# Stopwords + recruitment boilerplate excluded from domain keywords
STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "has", "he",
    "in", "is", "it", "its", "of", "on", "that", "the", "to", "was", "were",
    "will", "with", "you", "your", "our", "we", "they", "their", "this", "these",
    "those", "or", "but", "not", "can", "may", "must", "should", "would", "could",
    "have", "had", "do", "does", "did", "who", "whom", "which", "what", "when",
    "where", "why", "how", "all", "any", "both", "each", "more", "most", "other",
    "some", "such", "no", "nor", "only", "own", "same", "so", "than", "too",
    "very", "about", "into", "over", "after", "under", "between", "through",
    "including", "using", "used", "work", "working", "team", "role", "company",
    "position", "title", "job", "location", "candidate", "candidates", "student",
    "students", "graduate", "graduates", "semester", "final", "final-semester",
    "experience", "years", "year", "strong", "good", "excellent", "solid",
    "ability", "skills", "skill", "knowledge", "understanding", "fundamentals",
    "fundamental", "required", "requirement", "requirements", "preferred",
    "advantage", "advantages", "bonus", "plus", "optional", "desirable", "nice",
    "responsibilities", "responsibility", "qualifications", "qualification",
    "degree", "bachelor", "master", "field", "fields", "related", "etc", "like",
    "build", "building", "develop", "developing", "design", "looking", "join",
    "help", "across", "within", "well", "also", "new", "make", "based", "high",
    "level", "hands", "end", "fresher", "entry", "familiarity", "proficiency",
    "great", "passionate", "apply", "opportunity", "intern", "internship",
    "engineer", "engineering", "developer", "batch", "year", "eligibility",
    "eligible", "pursuing", "completed", "stream", "branch", "equivalent",
}

# Meaningful multi-word domain phrases worth tracking as JD keywords when present
_DOMAIN_PHRASES: list[tuple[str, str]] = [
    ("AI/ML", r"\bai\s*/\s*ml\b|\bartificial intelligence\b"),
    ("Data Science", r"\bdata science\b"),
    ("LLM Applications", r"\bllm[- ]powered\b|\bllm applications?\b|\bgenai applications?\b"),
    ("Model Deployment", r"\bmodel deployment\b|\bserving\b|\binference\b"),
    ("API Development", r"\bapi development\b|\bbuild(?:ing)? apis?\b|\bbackend apis?\b"),
    ("System Design", r"\bsystem design\b|\bscalable architecture\b"),
    ("Data Pipelines", r"\bdata pipelines?\b|\betl\b|\bdata preprocessing\b"),
    ("Model Evaluation", r"\bmodel evaluation\b|\bevaluation metrics?\b|\bbenchmarking\b"),
    ("Distributed Systems", r"\bdistributed systems?\b"),
    ("Cloud Platforms", r"\bcloud platforms?\b|\bcloud computing\b"),
    ("GPU Acceleration", r"\bgpu(?:s)?\b|\bcuda\b|\bgpu acceleration\b"),
    ("Research & Prototyping", r"\bprototyp(?:e|ing)\b|\bexperimentation\b|\bresearch\b"),
    ("Production ML", r"\bproduction\b|\bdeploy(?:ing|ment)\b"),
    ("Problem Solving", r"\bproblem[- ]solving\b|\banalytical\b"),
    ("Software Engineering", r"\bsoftware engineering\b|\bclean code\b|\bcode quality\b"),
]

# Build reverse lookup map: normalized alias -> canonical skill name
_ALIAS_TO_CANONICAL: dict[str, str] = {}
for _canonical, _aliases in SKILL_ALIASES.items():
    _ALIAS_TO_CANONICAL[normalize_skill_token(_canonical)] = _canonical
    for _alias in _aliases:
        _ALIAS_TO_CANONICAL[normalize_skill_token(_alias)] = _canonical


def _alias_matches_text(alias: str, lowered_text: str) -> bool:
    """Safely check whether a skill alias appears as a standalone token in text."""
    alias_l = alias.lower().strip()
    if not alias_l:
        return False
    pattern = rf"(?<![a-z0-9]){re.escape(alias_l)}(?![a-z0-9])"
    return bool(re.search(pattern, lowered_text))


def _find_matching_alias(aliases: list[str], lowered_text: str) -> str | None:
    """Return the exact text snippet/alias matched inside lowered_text, if any."""
    for alias in sorted(aliases, key=len, reverse=True):
        alias_l = alias.lower().strip()
        if not alias_l:
            continue
        m = re.search(rf"(?<![a-z0-9]){re.escape(alias_l)}(?![a-z0-9])", lowered_text)
        if m:
            return m.group(0)
    return None


def canonicalize_skill(skill: str) -> str:
    """Map a raw skill string or synonym to its canonical name (or clean trimmed input)."""
    cleaned = (skill or "").strip()
    if not cleaned:
        return ""
    norm = normalize_skill_token(cleaned)
    return _ALIAS_TO_CANONICAL.get(norm, cleaned)


def extract_known_skills(text: str) -> list[str]:
    """Deterministically extract canonical technical skills from free text."""
    if not text:
        return []
    lowered = f" {text.lower()} "
    found: list[str] = []
    for canonical, aliases in SKILL_ALIASES.items():
        if any(_alias_matches_text(alias, lowered) for alias in aliases):
            found.append(canonical)
    return deduplicate_strings(found)


def _split_jd_clauses(job_description: str) -> list[str]:
    """Split a JD into meaningful line/sentence clauses while preserving bullets."""
    raw_lines = re.split(r"[\n;•]+", job_description or "")
    clauses: list[str] = []
    for line in raw_lines:
        cleaned = re.sub(r"^[\-\*\d\.\)\s]+", "", line).strip()
        if not cleaned:
            continue
        # Further split multi-sentence lines cleanly without breaking B.Tech / M.Sc / 3.2
        subparts = re.split(r"(?<![A-Z]\.)(?<!\d)\.(?:\s+|$)", cleaned)
        for sp in subparts:
            sp_c = sp.strip(" .")
            if len(sp_c) >= 4:
                clauses.append(sp_c)
    return clauses


def extract_jd_requirements(
    job_description: str,
    required_skills_input: str = "",
    company_name: str = "",
) -> dict[str, Any]:
    """Classify a job description into structured, noise-free requirement buckets."""
    clauses = _split_jd_clauses(job_description)

    mandatory_skills: list[str] = [
        canonicalize_skill(s) for s in parse_skills_input(required_skills_input)
    ]
    preferred_skills: list[str] = []
    mandatory_qualifications: list[str] = []
    responsibilities: list[str] = []
    education_requirements: list[str] = []
    experience_requirements: list[str] = []

    in_preferred_section = False
    in_resp_section = False

    for clause in clauses:
        lower = clause.lower()

        # Track section headers
        if re.match(r"^(preferred|nice to have|good to have|bonus|optional|advantages?)\b", lower):
            in_preferred_section = True
            in_resp_section = False
        elif re.match(r"^(responsibilities|what you(?:'ll| will) do|duties|role overview)\b", lower):
            in_resp_section = True
            in_preferred_section = False
        elif re.match(r"^(requirements?|mandatory|must have|qualifications?|required skills?)\b", lower):
            in_preferred_section = False
            in_resp_section = False

        is_preferred = in_preferred_section or bool(_PREFERRED_MARKERS.search(clause))

        # Education detection
        if re.search(r"\b(b\.?tech|b\.?e\.?|m\.?tech|m\.?sc|m\.?s\.?|mca|bca|bachelor|master|phd|graduate|final[- ]semester|degree)\b", lower):
            education_requirements.append(clause)

        # Experience detection
        if re.search(r"\b(\d+\s*(?:\+|to|-|–)\s*(?:\d+\s*)?years?|fresher|entry[- ]level|intern(?:ship)?|prior experience)\b", lower):
            experience_requirements.append(clause)

        # Responsibilities detection
        if in_resp_section or re.match(
            r"^(design|build|develop|implement|deploy|optimize|evaluate|collaborate|maintain|research|create|lead|write|train|fine-tune)\b",
            lower,
        ):
            responsibilities.append(clause)
        elif not is_preferred and re.search(
            r"\b(must|required|strong|proficient|proficiency|hands[- ]on|graduate|b\.?tech|degree|experience)\b",
            lower,
        ):
            mandatory_qualifications.append(clause)

        # Extract skills on this clause and classify mandatory vs preferred
        clause_skills = extract_known_skills(clause)
        for skill in clause_skills:
            if is_preferred:
                preferred_skills.append(skill)
            else:
                mandatory_skills.append(skill)

    # Deduplicate cleanly; if a skill is explicitly required in ANY mandatory clause, keep it mandatory
    mandatory_skills = deduplicate_strings(mandatory_skills)
    mandatory_norm = {normalize_skill_token(s) for s in mandatory_skills}
    preferred_skills = [
        s for s in deduplicate_strings(preferred_skills) if normalize_skill_token(s) not in mandatory_norm
    ]

    # Build clean domain keywords (meaningful concepts only — zero boilerplate / zero degree noise!)
    domain_keywords: list[str] = []
    jd_lower = f" {(job_description or '').lower()} "
    for label, pattern in _DOMAIN_PHRASES:
        if re.search(pattern, jd_lower):
            domain_keywords.append(label)

    # Add concise non-skill technical terms from JD clauses (excluding company name, degrees, stopwords)
    company_tokens = {normalize_skill_token(t) for t in re.split(r"\W+", company_name or "") if t}
    excluded_skill_tokens = _skill_alias_norm_set(mandatory_skills + preferred_skills)

    # Add mandatory/preferred core skills' conceptual phrases only if NOT already counted in skills
    tokens = re.findall(r"[A-Za-z][A-Za-z0-9+#\-]{2,}", job_description or "")
    freq: dict[str, int] = {}
    display_map: dict[str, str] = {}
    for tok in tokens:
        norm = normalize_skill_token(tok.strip("-"))
        if len(norm) < 3 or norm.isdigit():
            continue
        if norm in STOPWORDS or norm in _DEGREE_TOKENS or norm in company_tokens:
            continue
        if norm in excluded_skill_tokens:
            continue
        # Skip single word if it maps directly to an already-counted canonical skill
        canon_tok = _ALIAS_TO_CANONICAL.get(norm)
        if canon_tok and normalize_skill_token(canon_tok) in excluded_skill_tokens:
            continue
        freq[norm] = freq.get(norm, 0) + 1
        if norm not in display_map:
            display_map[norm] = tok.strip("-")

    ranked_terms = sorted(freq.items(), key=lambda kv: (kv[1], len(kv[0])), reverse=True)
    for norm, count in ranked_terms:
        # Keep only repeated terms or capitalized/acronym technical terms (reduces random prose noise)
        disp = display_map[norm]
        if count >= 2 or (disp.isupper() and 2 <= len(disp) <= 6) or any(ch.isdigit() for ch in disp):
            if norm not in {normalize_skill_token(d) for d in domain_keywords}:
                domain_keywords.append(disp)
        if len(domain_keywords) >= 18:
            break

    # Build a clean boilerplate-free requirements summary for semantic project comparison
    focus_lines = responsibilities + mandatory_qualifications
    if not focus_lines:
        focus_lines = [
            c for c in clauses
            if not re.search(r"^(company|position|location|about us)\s*:", c.lower())
        ]
    clean_jd_focus = " ".join(focus_lines).strip()
    if mandatory_skills or preferred_skills:
        clean_jd_focus = (
            f"{clean_jd_focus} "
            f"Skills: {', '.join(mandatory_skills + preferred_skills)}"
        ).strip()

    return {
        "mandatory_skills": mandatory_skills,
        "preferred_skills": preferred_skills,
        "all_skills": deduplicate_strings(mandatory_skills + preferred_skills),
        "mandatory_qualifications": deduplicate_strings(mandatory_qualifications)[:10],
        "responsibilities": deduplicate_strings(responsibilities)[:12],
        "education_requirements": deduplicate_strings(education_requirements)[:6],
        "experience_requirements": deduplicate_strings(experience_requirements)[:6],
        "domain_keywords": deduplicate_strings(domain_keywords)[:18],
        "clean_jd_focus": clean_jd_focus or (job_description or ""),
    }


def _skill_alias_norm_set(skills: list[str]) -> set[str]:
    """Return normalized tokens for canonical skills AND all their aliases."""
    tokens: set[str] = set()
    for skill in skills:
        canon = canonicalize_skill(skill)
        tokens.add(normalize_skill_token(skill))
        tokens.add(normalize_skill_token(canon))
        for alias in SKILL_ALIASES.get(canon, []):
            tokens.add(normalize_skill_token(alias))
    return tokens


def extract_jd_keywords(
    job_description: str,
    *,
    exclude_skills: list[str] | None = None,
    company_name: str = "",
    max_keywords: int = 18,
) -> list[str]:
    """Extract clean, non-overlapping domain keywords from a job description."""
    reqs = extract_jd_requirements(job_description, company_name=company_name)
    excluded = _skill_alias_norm_set(exclude_skills or [])
    result: list[str] = []
    for kw in reqs["domain_keywords"]:
        nk = normalize_skill_token(kw)
        if nk not in excluded:
            result.append(kw)
        if len(result) >= max_keywords:
            break
    return deduplicate_strings(result)


@lru_cache(maxsize=1)
def _load_embedding_model(model_name: str = EMBEDDING_MODEL_NAME):
    """Lazily load SentenceTransformer model once per process (returns None if unavailable)."""
    try:
        from sentence_transformers import SentenceTransformer

        return SentenceTransformer(model_name)
    except Exception as exc:
        logger.warning("SentenceTransformer '%s' unavailable: %s", model_name, exc)
        return None


def compute_semantic_similarity_faiss(
    source_texts: list[str],
    target_texts: list[str],
    *,
    model_name: str = EMBEDDING_MODEL_NAME,
    use_embeddings: bool = True,
) -> tuple[list[tuple[int, float]], str]:
    """Match each target text to its closest source text using FAISS IndexFlatIP."""
    if not source_texts or not target_texts:
        return [(-1, 0.0) for _ in target_texts], "none"

    if use_embeddings:
        model = _load_embedding_model(model_name)
        if model is not None:
            try:
                import faiss

                src_emb = np.asarray(
                    model.encode(source_texts, convert_to_numpy=True, normalize_embeddings=True),
                    dtype=np.float32,
                )
                tgt_emb = np.asarray(
                    model.encode(target_texts, convert_to_numpy=True, normalize_embeddings=True),
                    dtype=np.float32,
                )
                index = faiss.IndexFlatIP(src_emb.shape[1])
                index.add(src_emb)
                scores, indices = index.search(tgt_emb, 1)
                matches = [(int(indices[i][0]), float(scores[i][0])) for i in range(len(target_texts))]
                return matches, f"FAISS + {model_name}"
            except Exception as exc:
                logger.warning("FAISS embedding match failed, falling back to taxonomy/lexical: %s", exc)

    # Deterministic offline fallback using related skill families + token overlap
    matches_fb: list[tuple[int, float]] = []
    canon_sources = [canonicalize_skill(s) for s in source_texts]
    norm_sources = [normalize_skill_token(s) for s in canon_sources]

    for tgt in target_texts:
        ct = canonicalize_skill(tgt)
        nt = normalize_skill_token(ct)
        tgt_tokens = set(nt.split())
        best_idx = -1
        best_score = 0.0

        for idx, (cs, ns) in enumerate(zip(canon_sources, norm_sources)):
            if nt == ns:
                best_idx, best_score = idx, 1.0
                break
            if any(ct in grp and cs in grp for grp in RELATED_SKILL_GROUPS):
                score = 0.70
            elif nt and ns and (nt in ns or ns in nt) and min(len(nt), len(ns)) >= 4:
                score = 0.72
            else:
                src_tokens = set(ns.split())
                union = tgt_tokens | src_tokens
                score = (len(tgt_tokens & src_tokens) / len(union)) if union else 0.0
            if score > best_score:
                best_score = score
                best_idx = idx
        matches_fb.append((best_idx, float(best_score)))

    return matches_fb, "Taxonomy + Lexical Fallback"


def compute_document_similarity(
    text_a: str,
    text_b: str,
    *,
    model_name: str = EMBEDDING_MODEL_NAME,
    use_embeddings: bool = True,
) -> tuple[float, str]:
    """Compute cosine similarity between two texts (e.g., individual project vs JD focus)."""
    if not text_a or not text_b:
        return 0.0, "none"

    if use_embeddings:
        model = _load_embedding_model(model_name)
        if model is not None:
            try:
                import faiss

                emb_a = np.asarray(
                    model.encode([text_a[:4000]], convert_to_numpy=True, normalize_embeddings=True),
                    dtype=np.float32,
                )
                emb_b = np.asarray(
                    model.encode([text_b[:4000]], convert_to_numpy=True, normalize_embeddings=True),
                    dtype=np.float32,
                )
                index = faiss.IndexFlatIP(emb_a.shape[1])
                index.add(emb_a)
                scores, _ = index.search(emb_b, 1)
                return float(max(0.0, min(1.0, scores[0][0]))), f"FAISS + {model_name}"
            except Exception as exc:
                logger.warning("Document FAISS similarity failed: %s", exc)

    tokens_a = {t for t in normalize_skill_token(text_a).split() if len(t) > 2 and t not in STOPWORDS}
    tokens_b = {t for t in normalize_skill_token(text_b).split() if len(t) > 2 and t not in STOPWORDS}
    if not tokens_a or not tokens_b:
        return 0.0, "Lexical Fallback"
    # Recall-oriented overlap normalized by smaller side so rich project isn't penalized by JD length
    denom = max(1, min(len(tokens_a), len(tokens_b)))
    overlap = len(tokens_a & tokens_b) / denom
    return float(min(1.0, overlap)), "Lexical Fallback"


def _match_single_skill(
    req_skill: str,
    raw_resume_lower: str,
    candidate_canon_norm: set[str],
    candidate_raw_list: list[str],
) -> tuple[str, str]:
    """Classify a target skill as ('exact', evidence), ('equivalent', evidence), or ('unmatched', '')."""
    canon_req = canonicalize_skill(req_skill)
    norm_req = normalize_skill_token(canon_req)

    # 1. Exact literal presence of canonical skill name in resume text
    if _alias_matches_text(canon_req, raw_resume_lower):
        return "exact", f"Exact mention: '{canon_req}'"

    # Check exact raw skill in structured candidate list (case-insensitive)
    for raw_c in candidate_raw_list:
        if normalize_skill_token(raw_c) == norm_req:
            return "exact", f"Listed in resume skills: '{raw_c}'"

    # 2. Equivalent synonym / alias match (e.g., Llama 3.2 / Ollama -> LLMs, FAISS -> Vector Search)
    aliases = SKILL_ALIASES.get(canon_req, [])
    alias_hit = _find_matching_alias(aliases, raw_resume_lower)
    if alias_hit:
        return "equivalent", f"Equivalent evidence in resume: '{alias_hit}'"

    # 3. Canonicalized match from structured resume JSON
    if norm_req in candidate_canon_norm:
        return "equivalent", f"Canonicalized from resume skill list → '{canon_req}'"

    # 4. Curated equivalent evidence rules (tool/project proof -> JD concept)
    for rule_skill, pattern, label in EQUIVALENT_EVIDENCE_RULES:
        if normalize_skill_token(rule_skill) == norm_req:
            m = re.search(pattern, raw_resume_lower, flags=re.IGNORECASE)
            if m:
                return "equivalent", f"{label}: '{m.group(0)}'"

    return "unmatched", ""


def compare_skills(
    resume_text: str,
    resume_analysis: dict[str, Any] | None,
    job_description: str,
    required_skills_input: str = "",
    *,
    company_name: str = "",
    similarity_threshold: float = SEMANTIC_SIMILARITY_THRESHOLD,
    use_embeddings: bool = True,
) -> dict[str, Any]:
    """Compare candidate resume evidence against classified JD requirements.

    Returns 4 strictly disjoint buckets:
    - exact_matches
    - equivalent_matches  (plus equivalent_evidence list)
    - related_skills      (plus semantic_matches list)
    - missing_skills      (split into missing_mandatory_skills & missing_preferred_skills)
    """
    jd_reqs = extract_jd_requirements(
        job_description,
        required_skills_input=required_skills_input,
        company_name=company_name,
    )
    mandatory_targets = jd_reqs["mandatory_skills"]
    preferred_targets = jd_reqs["preferred_skills"]
    target_skills = jd_reqs["all_skills"]
    mandatory_norm = {normalize_skill_token(s) for s in mandatory_targets}

    # Build rich resume evidence corpus (raw text + structured skills + project titles/descriptions)
    raw_candidate_skills: list[str] = []
    project_evidence_parts: list[str] = []
    if resume_analysis:
        raw_candidate_skills.extend(resume_analysis.get("all_skills_flat", []))
        raw_candidate_skills.extend(resume_analysis.get("technical_skills", []))
        raw_candidate_skills.extend(resume_analysis.get("programming_languages", []))
        raw_candidate_skills.extend(resume_analysis.get("frameworks_and_tools", []))
        for proj in resume_analysis.get("projects", []):
            project_evidence_parts.append(
                f"{proj.get('title', '')} {proj.get('description', '')} "
                f"{' '.join(proj.get('technologies', []))} {' '.join(proj.get('highlights', []))}"
            )

    evidence_text = f"{resume_text}\n{' '.join(project_evidence_parts)}".strip()
    evidence_lower = f" {evidence_text.lower()} "

    raw_candidate_skills.extend(extract_known_skills(evidence_text))
    candidate_skills = deduplicate_strings([canonicalize_skill(s) for s in raw_candidate_skills])
    candidate_canon_norm = {normalize_skill_token(s) for s in candidate_skills}

    exact_matches: list[str] = []
    equivalent_matches: list[str] = []
    equivalent_evidence: list[dict[str, str]] = []
    exact_evidence: list[dict[str, str]] = []
    unmatched_targets: list[str] = []

    for req in target_skills:
        tier, evidence = _match_single_skill(req, evidence_lower, candidate_canon_norm, raw_candidate_skills)
        if tier == "exact":
            exact_matches.append(req)
            exact_evidence.append({"skill": req, "match_type": "Exact Match", "evidence": evidence})
        elif tier == "equivalent":
            equivalent_matches.append(req)
            equivalent_evidence.append({"skill": req, "match_type": "Equivalent Match", "evidence": evidence})
        else:
            unmatched_targets.append(req)

    # Tier 3: Semantic similarity for remaining unmatched skills (STRICTLY "Related Match" -> 0.50 credit)
    related_skills: list[str] = []
    related_matches: list[dict[str, Any]] = []
    missing_skills: list[str] = []
    method_used = "Canonical/Synonym + Equivalent Evidence"

    if unmatched_targets and candidate_skills:
        sim_results, sem_method = compute_semantic_similarity_faiss(
            candidate_skills, unmatched_targets, use_embeddings=use_embeddings
        )
        method_used = f"{method_used} + {sem_method}"
        # Use a disciplined threshold (>= 0.62) so loosely related skills don't inflate scores
        effective_threshold = max(0.62, similarity_threshold)
        for skill, (src_idx, score) in zip(unmatched_targets, sim_results):
            if src_idx != -1 and score >= effective_threshold:
                related_skills.append(skill)
                related_matches.append(
                    {
                        "required_skill": skill,
                        "matched_resume_skill": candidate_skills[src_idx],
                        "similarity": round(score, 3),
                        "match_type": "Related Match (Partial Credit)",
                    }
                )
            else:
                missing_skills.append(skill)
    else:
        missing_skills = list(unmatched_targets)

    # Split missing skills into mandatory vs preferred
    missing_mandatory_skills = [
        s for s in missing_skills if normalize_skill_token(s) in mandatory_norm
    ]
    missing_preferred_skills = [
        s for s in missing_skills if normalize_skill_token(s) not in mandatory_norm
    ]

    # Match clean non-skill domain keywords (semantic/synonym aware, zero garbage prose words)
    jd_keywords = jd_reqs["domain_keywords"]
    matched_keywords: list[str] = []
    missing_keywords: list[str] = []
    for kw in jd_keywords:
        matched_kw = False
        # Check phrase regex patterns first
        for label, pat in _DOMAIN_PHRASES:
            if label == kw and re.search(pat, evidence_lower):
                matched_kw = True
                break
        if not matched_kw and _alias_matches_text(kw, evidence_lower):
            matched_kw = True
        # Equivalent check for domain concepts (e.g. LLM Applications proven by RAG/PDF QA)
        if not matched_kw and kw == "LLM Applications":
            if re.search(r"\b(rag|langchain|llamaindex|ollama|llama\s*\d|question answering|chatbot)\b", evidence_lower):
                matched_kw = True
        if not matched_kw and kw == "AI/ML":
            if re.search(r"\b(machine learning|artificial intelligence|deep learning|ai/ml|ml/ai|nlp)\b", evidence_lower):
                matched_kw = True
        if not matched_kw and kw == "Data Pipelines":
            if re.search(r"\b(etl|preprocessing|data pipeline)\b", evidence_lower):
                matched_kw = True
        if not matched_kw and kw == "Model Evaluation":
            if re.search(r"\b(cross[- ]validation|f1|accuracy|rmse|auc|ragas|evaluation)\b", evidence_lower):
                matched_kw = True
        if not matched_kw and kw == "API Development":
            if re.search(r"\b(fastapi|flask|django|rest api|restful)\b", evidence_lower):
                matched_kw = True
        if matched_kw:
            matched_keywords.append(kw)
        else:
            missing_keywords.append(kw)

    exact_matches = deduplicate_strings(exact_matches)
    equivalent_matches = deduplicate_strings(equivalent_matches)
    related_skills = deduplicate_strings(related_skills)
    missing_skills = deduplicate_strings(missing_skills)
    matching_skills = deduplicate_strings(exact_matches + equivalent_matches + related_skills)

    return {
        "candidate_skills": candidate_skills,
        "required_skills": target_skills,
        "mandatory_skills": mandatory_targets,
        "preferred_skills": preferred_targets,
        "jd_requirements": jd_reqs,
        "exact_matches": exact_matches,
        "equivalent_matches": equivalent_matches,
        "related_skills": related_skills,
        "matching_skills": matching_skills,
        "missing_skills": missing_skills,
        "missing_mandatory_skills": deduplicate_strings(missing_mandatory_skills),
        "missing_preferred_skills": deduplicate_strings(missing_preferred_skills),
        "exact_evidence": exact_evidence,
        "equivalent_evidence": equivalent_evidence,
        "semantic_matches": related_matches,
        "jd_keywords": jd_keywords,
        "matched_keywords": deduplicate_strings(matched_keywords),
        "missing_keywords": deduplicate_strings(missing_keywords),
        "matching_method": method_used,
    }
