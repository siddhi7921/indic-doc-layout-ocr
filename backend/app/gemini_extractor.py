"""
Gemini API Multimodal Structured Extraction & Document Q&A Module.
Uses the official `google-genai` SDK with `GEMINI_API_KEY` from the environment.
"""

import json
import os
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field

DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"


class ExtractedField(BaseModel):
    key: str = Field(..., description="Field name or label extracted from the document")
    value: str = Field(..., description="Extracted value in the document's original script or translated if requested")
    confidence: str = Field(default="high", description="high, medium, or low")


class MultimodalExtractionResponse(BaseModel):
    filename: str
    model: str
    document_type: str
    detected_languages: List[str]
    summary: str
    key_values: List[ExtractedField]
    markdown_table: Optional[str] = None
    answer: Optional[str] = None
    raw_structured_data: Dict[str, Any] = Field(default_factory=dict)


class GeminiConfigError(RuntimeError):
    """Raised when GEMINI_API_KEY is missing from the environment."""


def is_gemini_configured() -> bool:
    return bool(os.getenv("GEMINI_API_KEY", "").strip())


def extract_with_gemini(
    image_bytes: bytes,
    mime_type: str,
    filename: str = "document.png",
    document_type: str = "auto",
    prompt: Optional[str] = None,
) -> MultimodalExtractionResponse:
    """
    Send a scanned document image directly to Gemini for multimodal structured
    extraction and optional question answering.
    """
    api_key = os.getenv("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise GeminiConfigError(
            "GEMINI_API_KEY is not configured. Set it in your environment to enable multimodal extraction."
        )

    from google import genai
    from google.genai import types

    model_name = os.getenv("GEMINI_MODEL", DEFAULT_GEMINI_MODEL).strip() or DEFAULT_GEMINI_MODEL
    client = genai.Client(api_key=api_key)

    system_instruction = (
        "You are an expert multilingual Document AI assistant specializing in "
        "Bengali, Hindi, and English scanned documents (newspapers, forms, invoices, "
        "academic papers, and government notices). Preserve original Indic script accurately. "
        "Return strictly valid JSON matching the requested schema."
    )

    user_parts = [
        f"Analyze this document image (hinted type: {document_type}).",
        "Extract:",
        "- document_type (classified type such as invoice, form, newspaper, receipt, academic_paper, notice, or other)",
        "- detected_languages (list of ISO codes or language names present, e.g. ['bn', 'en'])",
        "- summary (concise 1-3 sentence summary)",
        "- key_values (array of {key, value, confidence} objects for important fields)",
        "- markdown_table (Markdown table if tabular data is present, otherwise null)",
        "- raw_structured_data (any additional structured JSON object useful for downstream automation)",
    ]
    if prompt and prompt.strip():
        user_parts.append(
            f"Also answer this specific user question in the 'answer' field: {prompt.strip()}"
        )
    else:
        user_parts.append("Set 'answer' to null since no specific question was asked.")

    response = client.models.generate_content(
        model=model_name,
        contents=[
            types.Part.from_bytes(data=image_bytes, mime_type=mime_type),
            "\n".join(user_parts),
        ],
        config=types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            temperature=0.1,
        ),
    )

    raw_text = (response.text or "").strip()
    if not raw_text:
        raise ValueError("Gemini returned an empty response.")

    parsed = json.loads(raw_text)
    key_values_raw = parsed.get("key_values") or []
    key_values = [
        ExtractedField(
            key=str(item.get("key", "")),
            value=str(item.get("value", "")),
            confidence=str(item.get("confidence", "medium")),
        )
        for item in key_values_raw
        if isinstance(item, dict)
    ]

    return MultimodalExtractionResponse(
        filename=filename,
        model=model_name,
        document_type=str(parsed.get("document_type", document_type)),
        detected_languages=[str(lang) for lang in (parsed.get("detected_languages") or [])],
        summary=str(parsed.get("summary", "")),
        key_values=key_values,
        markdown_table=parsed.get("markdown_table"),
        answer=parsed.get("answer"),
        raw_structured_data=parsed.get("raw_structured_data")
        if isinstance(parsed.get("raw_structured_data"), dict)
        else {},
    )
