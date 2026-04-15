from __future__ import annotations

import json
import os
import re
from typing import Any, Final

import httpx

OPENAI_COMPAT_BASE_URL: Final[str] = os.getenv(
    "OPENAI_COMPAT_BASE_URL",
    "https://api.groq.com/openai/v1",
).rstrip("/")
OPENAI_COMPAT_API_KEY: Final[str] = os.getenv("OPENAI_COMPAT_API_KEY", "")
OPENAI_COMPAT_MODEL: Final[str] = os.getenv("OPENAI_COMPAT_MODEL", "llama-3.1-8b-instant")

_VALID_CATEGORIES: Final[tuple[str, ...]] = (
    "Wrongful Deletion",
    "Data Error",
    "Missing Voter",
)

_CLASSIFIER_PROMPT_PREFIX = """You are an election system classifier.

Classify the user complaint into ONE category:

* Wrongful Deletion
* Data Error
* Missing Voter

Rules:

* Return only category name
* No explanation

Text: """

_CLASSIFIER_PROMPT_SUFFIX = """

Return:
"""


def _build_prompt(user_input: str) -> str:
    return f"{_CLASSIFIER_PROMPT_PREFIX}{user_input}{_CLASSIFIER_PROMPT_SUFFIX}"


def _normalize_category(raw: str) -> str:
    text = raw.strip()
    if not text:
        return "Data Error"
    first_line = text.splitlines()[0].strip()
    for cat in _VALID_CATEGORIES:
        if first_line.lower() == cat.lower():
            return cat
    lowered = first_line.lower()
    for cat in _VALID_CATEGORIES:
        if cat.lower() in lowered:
            return cat
    for cat in _VALID_CATEGORIES:
        if re.search(rf"\b{re.escape(cat)}\b", text, flags=re.IGNORECASE):
            return cat
    return "Data Error"


def _heuristic_category(text: str) -> str:
    """Rule-based fallback when hosted LLM is unavailable."""
    lowered = text.lower()
    missing_keywords = ("missing", "not found", "name not in list", "absent", "deleted from list")
    deletion_keywords = ("wrongful deletion", "deleted", "remove", "removed", "strike off")
    data_error_keywords = ("wrong age", "wrong name", "wrong address", "incorrect", "data error", "spelling")

    if any(token in lowered for token in missing_keywords):
        return "Missing Voter"
    if any(token in lowered for token in deletion_keywords):
        return "Wrongful Deletion"
    if any(token in lowered for token in data_error_keywords):
        return "Data Error"
    return "Data Error"


def classify_objection(text: str) -> str:
    """
    Call hosted OpenAI-compatible model and return exactly one valid category.
    """
    prompt = _build_prompt(text)
    try:
        raw_reply = generate_with_llm(prompt=prompt, timeout_s=60.0, temperature=0.0)
    except RuntimeError as exc:
        # Keep the flow usable even if hosted LLM is unavailable or quota-limited.
        print(f"[nlp] Hosted classify fallback triggered: {exc}")
        return _heuristic_category(text)
    return _normalize_category(raw_reply)


def generate_with_llm(
    prompt: str,
    timeout_s: float = 180.0,
    temperature: float = 0.0,
    max_tokens: int = 1200,
) -> str:
    """Generic non-streaming text generation helper for OpenAI-compatible APIs."""
    if not OPENAI_COMPAT_API_KEY:
        raise RuntimeError("OPENAI_COMPAT_API_KEY is missing.")

    payload: dict[str, Any] = {
        "model": OPENAI_COMPAT_MODEL,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": temperature,
        "max_tokens": max_tokens,
    }
    headers = {
        "Authorization": f"Bearer {OPENAI_COMPAT_API_KEY}",
        "Content-Type": "application/json",
    }
    url = f"{OPENAI_COMPAT_BASE_URL}/chat/completions"
    try:
        with httpx.Client(timeout=timeout_s) as client:
            response = client.post(url, json=payload, headers=headers)
            response.raise_for_status()
            body = response.json()
    except httpx.HTTPError as exc:
        raise RuntimeError(f"Hosted LLM request failed: {exc}") from exc
    except json.JSONDecodeError as exc:
        raise RuntimeError("Hosted LLM returned invalid JSON") from exc

    try:
        choices = body.get("choices", [])
        message = choices[0].get("message", {}) if choices else {}
        content = message.get("content", "")
    except (AttributeError, IndexError, KeyError) as exc:
        raise RuntimeError("Hosted LLM response shape is invalid") from exc
    return str(content).strip()


def generate_with_ollama(
    prompt: str,
    timeout_s: float = 180.0,
    options: dict[str, Any] | None = None,
) -> str:
    """
    Backward-compatible alias that routes to hosted LLM.
    """
    temperature = 0.0
    max_tokens = 1200
    if options:
        if "temperature" in options:
            try:
                temperature = float(options["temperature"])
            except (TypeError, ValueError):
                temperature = 0.0
        if "num_predict" in options:
            try:
                max_tokens = int(options["num_predict"])
            except (TypeError, ValueError):
                max_tokens = 1200
    return generate_with_llm(
        prompt=prompt,
        timeout_s=timeout_s,
        temperature=temperature,
        max_tokens=max_tokens,
    )


def _first_json_array_block(text: str) -> str:
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start == -1 or end == -1 or end < start:
        raise RuntimeError("Hosted LLM did not return a JSON array.")
    return cleaned[start : end + 1]


def extract_voter_rows_from_text(pdf_text: str, header_hint: str = "") -> list[dict[str, str]]:
    """
    Extract rows from one text chunk using a compact, low-token hosted LLM prompt.
    """
    prompt = f"""Extract voter rows from Marathi election text.
Return ONLY JSON array. No markdown. No explanation.

Output keys exactly:
serial_no, house_no, name, relative_name, gender, age, voter_id

Map Marathi headers like:
SRNO., घर क्रमांक, मतदार चे पूर्णनांव, नाते नातेवाईक चे पूर्णनांव, लिंग, वय, ओळख पत्र क्रमांक

Rules:
- Keep Marathi text unchanged.
- One object per voter row.
- If value missing, use "".
- Skip non-row lines.

HEADER_HINT: {header_hint}
TEXT:
{pdf_text}
"""
    raw = generate_with_ollama(
        prompt,
        timeout_s=180.0,
        options={
            "temperature": 0,
            "top_p": 0.1,
            "num_predict": 1200,
            "num_ctx": 4096,
        },
    )
    block = _first_json_array_block(raw)
    try:
        parsed = json.loads(block)
    except json.JSONDecodeError as exc:
        raise RuntimeError("Failed to parse hosted LLM JSON rows.") from exc
    if not isinstance(parsed, list):
        raise RuntimeError("Hosted LLM output was not a list.")
    rows: list[dict[str, str]] = []
    allowed = ("serial_no", "house_no", "name", "relative_name", "gender", "age", "voter_id")
    for item in parsed:
        if not isinstance(item, dict):
            continue
        row: dict[str, str] = {}
        for key in allowed:
            row[key] = "" if item.get(key) is None else str(item.get(key)).strip()
        if any(row.values()):
            rows.append(row)
    return rows


def extract_voter_rows_from_pages(
    page_texts: list[str],
    header_hint: str = "",
) -> list[dict[str, str]]:
    """
    Extract all rows page-by-page to keep token usage low and stable.
    """
    all_rows: list[dict[str, str]] = []
    for page_text in page_texts:
        text = page_text.strip()
        if not text:
            continue
        rows = extract_voter_rows_from_text(text, header_hint=header_hint)
        all_rows.extend(rows)
    return all_rows
