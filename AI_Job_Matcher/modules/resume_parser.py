"""PDF resume parsing and validation using PyPDF."""

from __future__ import annotations

import io
from typing import Any

from pypdf import PdfReader

from config import MAX_RESUME_TEXT_CHARS, MIN_RESUME_TEXT_LENGTH
from utils.helpers import clean_text, truncate_text, validate_uploaded_pdf


def parse_resume_pdf(file_bytes: bytes, file_name: str = "resume.pdf") -> dict[str, Any]:
    """Validate and extract clean text and metadata from a PDF resume.

    Returns:
        Dictionary with keys: text, page_count, char_count, word_count,
        file_name, truncated, warnings.
    Raises:
        ValueError: When validation fails or no readable text can be extracted.
    """
    is_valid, error_msg = validate_uploaded_pdf(file_name, file_bytes)
    if not is_valid:
        raise ValueError(error_msg)

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as exc:
        raise ValueError(f"Unable to read PDF file '{file_name}': {exc}") from exc

    if reader.is_encrypted:
        raise ValueError(
            "This PDF is password-protected/encrypted. Please upload an unlocked PDF resume."
        )

    page_count = len(reader.pages)
    if page_count == 0:
        raise ValueError("The uploaded PDF contains zero pages.")

    extracted_pages: list[str] = []
    warnings: list[str] = []
    for idx, page in enumerate(reader.pages, start=1):
        try:
            page_text = page.extract_text() or ""
            if page_text.strip():
                extracted_pages.append(page_text)
        except Exception as exc:
            warnings.append(f"Could not read page {idx}: {exc}")

    full_text = clean_text("\n\n".join(extracted_pages))
    if len(full_text) < MIN_RESUME_TEXT_LENGTH:
        raise ValueError(
            "Extracted text is too short to analyze. "
            "If your resume is a scanned image PDF, export it as a text-based PDF first."
        )

    truncated = False
    if len(full_text) > MAX_RESUME_TEXT_CHARS:
        full_text = truncate_text(full_text, MAX_RESUME_TEXT_CHARS)
        truncated = True
        warnings.append(
            f"Resume text was trimmed to {MAX_RESUME_TEXT_CHARS:,} characters for API efficiency."
        )

    return {
        "file_name": file_name,
        "text": full_text,
        "page_count": page_count,
        "char_count": len(full_text),
        "word_count": len(full_text.split()),
        "truncated": truncated,
        "warnings": warnings,
    }
