"""
LLM pipeline for Excel → form schema.

Priority order per sheet:
  1. Gemini     (GEMINI_API_KEY) — direct Google API
  2. OpenRouter (OPENROUTER_API_KEY) — free models via openrouter.ai
  3. Rule-based heuristic            — if both LLMs fail

Quota strategy:
  - Disk cache keyed by file MD5 (instant demo reloads)
  - 13s delay between sheets (stays under free-tier rate limits)
"""

import hashlib
import json
import logging
import os
import time
from pathlib import Path
from typing import Callable

from google import genai
from google.genai import types
from openai import OpenAI

from heuristic_interpreter import build_heuristic_data_table, build_heuristic_schema
from sheet_classifier import is_job_reference_sheet

logger = logging.getLogger(__name__)

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
# Comma-separated fallback chain — fast free models first, one attempt each
_DEFAULT_OPENROUTER_MODELS = (
    "liquid/lfm-2.5-1.2b-instruct:free,"
    "google/gemma-4-26b-a4b-it:free,"
    "nvidia/nemotron-nano-9b-v2:free"
)
GEMINI_MAX_RETRIES = int(os.getenv("GEMINI_MAX_RETRIES", "1"))
MAX_OUTPUT_TOKENS = int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", "8192"))
MAX_OUTPUT_TOKENS_DATA_TABLE = int(os.getenv("LLM_DATA_TABLE_MAX_TOKENS", "4096"))
MAX_ROWS_TO_LLM = int(os.getenv("GEMINI_MAX_ROWS", "50"))
MAX_ROWS_DATA_TABLE = int(os.getenv("LLM_DATA_TABLE_SAMPLE_ROWS", "2"))
# Wide compensation grids — rule-based parser is faster and more accurate than free LLMs
DATA_TABLE_SKIP_OPENROUTER_COLS = int(os.getenv("LLM_DATA_TABLE_SKIP_OPENROUTER_COLS", "15"))
DELAY_BETWEEN_SHEETS = int(os.getenv("GEMINI_SHEET_DELAY_SECONDS", "13"))

CACHE_DIR = os.path.join(os.path.dirname(__file__), "cache")
os.makedirs(CACHE_DIR, exist_ok=True)

_gemini_client: genai.Client | None = None
_openrouter_client: OpenAI | None = None

PROMPTS_DIR = Path(__file__).parent / "prompts"

_DATA_TABLE_COMPACT_SUFFIX = (
    "\n\nIMPORTANT: Output COMPACT valid JSON only. "
    "The \"columns\" array MUST have one entry per header label listed above — same count, same order. "
    "Set \"rows\": [] — do NOT include data rows. "
    "Use id col_1, col_2, ... matching header order. Finish the JSON — close all brackets."
)

_QUESTION_FORM_COMPACT_SUFFIX = (
    "\n\nIMPORTANT: Output COMPACT valid JSON only. "
    "Maximum 15 questions. Omit empty 'default' values. "
    "Do NOT create one question per job-code row. "
    "Finish the JSON — close all brackets."
)


def _openrouter_models() -> list[str]:
    """Ordered OpenRouter model slugs — tried one at a time on failure."""
    raw = os.getenv("OPENROUTER_MODELS") or os.getenv("OPENROUTER_MODEL") or _DEFAULT_OPENROUTER_MODELS
    return [m.strip() for m in raw.split(",") if m.strip()]


# --- Disk cache ---

def get_cache_path(file_path: str) -> str:
    with open(file_path, "rb") as f:
        file_hash = hashlib.md5(f.read()).hexdigest()[:10]
    return os.path.join(CACHE_DIR, f"{file_hash}.json")


def count_questions(result: dict) -> int:
    return sum(
        len(s.get("questions", []))
        for s in result.get("question_form_sections", [])
    )


def count_table_columns(result: dict) -> int:
    return sum(
        len(t.get("columns", []))
        for t in result.get("data_table_sections", [])
    )


def is_cache_usable(result: dict) -> bool:
    """Reject empty/useless cached results (e.g. Gemini returned 0 questions)."""
    return count_questions(result) > 0 or count_table_columns(result) > 0


def load_from_cache(file_path: str) -> dict | None:
    cache_path = get_cache_path(file_path)
    if not os.path.exists(cache_path):
        return None

    with open(cache_path, encoding="utf-8") as f:
        data = json.load(f)

    if not is_cache_usable(data):
        logger.warning("[CACHE STALE] Ignoring empty cache %s — will reprocess", cache_path)
        os.remove(cache_path)
        return None

    logger.info("[CACHE HIT] Loading from %s", cache_path)
    data["_from_cache"] = True
    return data


def save_to_cache(file_path: str, result: dict) -> None:
    if not is_cache_usable(result):
        logger.info("[CACHE SKIP] No questions or table columns detected — not caching")
        return

    all_sections = (
        result.get("question_form_sections", [])
        + result.get("data_table_sections", [])
    )
    has_llm = any(s.get("_source") in ("gemini", "openrouter", "openai") for s in all_sections)
    if not has_llm and result.get("warnings"):
        logger.info("[CACHE SKIP] Heuristic-only result — not caching (re-upload will retry LLM)")
        return

    cache_path = get_cache_path(file_path)
    to_save = {k: v for k, v in result.items() if not k.startswith("_")}
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(to_save, f, indent=2)
    logger.info("[CACHE SAVED] %s", cache_path)


def _get_gemini_client() -> genai.Client:
    global _gemini_client
    if _gemini_client is None:
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not set")
        _gemini_client = genai.Client(api_key=api_key)
    return _gemini_client


def _get_openrouter_client() -> OpenAI | None:
    global _openrouter_client
    if _openrouter_client is None:
        api_key = os.getenv("OPENROUTER_API_KEY")
        if not api_key:
            return None
        _openrouter_client = OpenAI(
            base_url=OPENROUTER_BASE_URL,
            api_key=api_key,
        )
    return _openrouter_client


def _load_prompt(prompt_type: str) -> str:
    path = PROMPTS_DIR / f"{prompt_type}.txt"
    return path.read_text(encoding="utf-8")


def _build_user_message(extracted: dict, prompt_type: str) -> str:
    sheet_name = extracted["sheet_name"]
    column_headers = extracted.get("column_headers", {})
    rows = extracted.get("rows", [])

    col_header_str = ", ".join(
        f"col_{k}={v}" for k, v in column_headers.items()
    ) if column_headers else "none detected"

    row_limit = MAX_ROWS_DATA_TABLE if prompt_type == "data_table" else MAX_ROWS_TO_LLM
    rows_str = "\n".join(
        f"Row {r['row']}: {r['cells']}" for r in rows[:row_limit]
    )
    if len(rows) > row_limit:
        rows_str += f"\n... ({len(rows) - row_limit} more rows omitted)"

    if prompt_type == "question_form":
        return (
            f"Sheet name: {sheet_name}\n"
            f"Column headers: {col_header_str}\n\n"
            f"Raw rows:\n{rows_str}"
        )
    header_labels = [
        str(v).strip() for v in column_headers.values() if str(v).strip()
    ]
    header_block = (
        f"Header labels ({len(header_labels)} columns):\n"
        + "\n".join(f"  col_{i + 1}: {label}" for i, label in enumerate(header_labels))
        if header_labels
        else f"Column headers detected: {col_header_str}"
    )
    return (
        f"Table name: {sheet_name}\n"
        f"{header_block}\n\n"
        f"Sample rows (for type inference only):\n{rows_str}"
    )


def _strip_markdown_fences(raw_text: str) -> str:
    text = raw_text.strip()
    if text.startswith("```"):
        lines = text.split("\n")
        text = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])
    return text.strip()


class AllLLMsFailed(Exception):
    """Raised when Gemini and OpenRouter both fail for the same sheet."""

    def __init__(self, gemini_err: Exception | None, openrouter_err: Exception):
        self.gemini_err = gemini_err
        self.openrouter_err = openrouter_err
        super().__init__(str(openrouter_err))


def _short_error(err: Exception | None) -> str:
    if err is None:
        return "unknown error"
    msg = str(err)
    if "insufficient_quota" in msg:
        return "OpenAI/OpenRouter quota exhausted — check billing or daily free limit (50/day)"
    if "incomplete data table" in msg.lower():
        return msg[:120]
    if "truncated" in msg.lower() or "Expecting value" in msg or "Unterminated" in msg:
        return "Response cut off mid-JSON (sheet too large)"
    if "RESOURCE_EXHAUSTED" in msg or ("429" in msg and "generativelanguage" in msg.lower()):
        return "Gemini rate limit (~5 requests/min on free tier)"
    if "429" in msg and ":free" in msg:
        return "OpenRouter free tier limit (20/min, 50/day) — wait or add credits"
    if "429" in msg:
        return "API rate limit — wait a minute and retry"
    if "503" in msg or "UNAVAILABLE" in msg:
        return "Model servers busy — try again in a few minutes"
    if "GEMINI_API_KEY" in msg:
        return "GEMINI_API_KEY not set"
    if "OPENROUTER_API_KEY" in msg:
        return "OPENROUTER_API_KEY not set"
    if "no endpoints found" in msg.lower() or "unavailable for free" in msg.lower():
        return "OpenRouter model unavailable — update OPENROUTER_MODELS in .env"
    return msg[:200]


def _compact_suffix(prompt_type: str) -> str:
    return _DATA_TABLE_COMPACT_SUFFIX if prompt_type == "data_table" else _QUESTION_FORM_COMPACT_SUFFIX


def _heuristic_column_count(extracted: dict) -> int:
    return len(build_heuristic_data_table(extracted).get("columns", []))


def _skip_openrouter_for_sheet(extracted: dict, prompt_type: str) -> bool:
    """Wide data tables: go straight to heuristic after Gemini — free LLMs truncate."""
    if prompt_type != "data_table":
        return False
    return _heuristic_column_count(extracted) >= DATA_TABLE_SKIP_OPENROUTER_COLS


def _is_usable_data_table_schema(schema: dict, extracted: dict) -> bool:
    """Reject partial LLM output — must capture most detected header columns."""
    cols = len(schema.get("columns", []))
    if cols == 0:
        return False
    expected = _heuristic_column_count(extracted)
    if expected == 0:
        return True
    minimum = max(3, int(expected * 0.75))
    return cols >= minimum


def _merge_data_table_rows(schema: dict, extracted: dict) -> dict:
    """Fill row data from heuristic parser when LLM returned columns only."""
    if schema.get("rows"):
        return schema
    heuristic = build_heuristic_data_table(extracted)
    schema["rows"] = heuristic.get("rows", [])
    return schema


def _finalize_data_table_schema(schema: dict, extracted: dict, sheet_name: str) -> dict:
    if not _is_usable_data_table_schema(schema, extracted):
        expected = _heuristic_column_count(extracted)
        got = len(schema.get("columns", []))
        raise ValueError(
            f"Incomplete data table for '{sheet_name}': "
            f"{got} columns parsed, ~{expected} expected from header"
        )
    return _merge_data_table_rows(schema, extracted)


def _looks_truncated_json(raw: str) -> bool:
    text = raw.strip()
    if not text:
        return True
    if not text.endswith("}"):
        return True
    return text.count("{") != text.count("}") or text.count("[") != text.count("]")


def _call_gemini(
    system_prompt: str,
    user_message: str,
    max_output_tokens: int | None = None,
) -> str:
    client = _get_gemini_client()
    tokens = max_output_tokens or MAX_OUTPUT_TOKENS
    last_error: Exception | None = None

    for attempt in range(GEMINI_MAX_RETRIES):
        try:
            response = client.models.generate_content(
                model=GEMINI_MODEL,
                contents=user_message,
                config=types.GenerateContentConfig(
                    system_instruction=system_prompt,
                    response_mime_type="application/json",
                    temperature=0.1,
                    max_output_tokens=tokens,
                ),
            )
            text = _strip_markdown_fences(response.text or "")
            if text:
                return text
            last_error = ValueError(f"Empty response from {GEMINI_MODEL}")
        except Exception as e:
            last_error = e
            logger.warning("Gemini failed (attempt %d): %s", attempt + 1, _short_error(e))
            break

    raise last_error or ValueError("Gemini request failed")


def _openrouter_headers() -> dict[str, str]:
    headers: dict[str, str] = {}
    app_url = os.getenv("OPENROUTER_APP_URL", "http://localhost:8000")
    app_name = os.getenv("OPENROUTER_APP_NAME", "Survey Form Builder")
    if app_url:
        headers["HTTP-Referer"] = app_url
    if app_name:
        headers["X-OpenRouter-Title"] = app_name
    return headers


def _call_openrouter(
    system_prompt: str,
    user_message: str,
    model: str,
    *,
    prompt_type: str = "question_form",
    compact: bool = False,
) -> str:
    """Single OpenRouter attempt — no retries (caller tries next model)."""
    client = _get_openrouter_client()
    if client is None:
        raise ValueError("OPENROUTER_API_KEY not set — OpenRouter fallback unavailable")

    system = system_prompt + (_compact_suffix(prompt_type) if compact else "")
    max_tokens = MAX_OUTPUT_TOKENS_DATA_TABLE if prompt_type == "data_table" else MAX_OUTPUT_TOKENS
    extra_headers = _openrouter_headers()
    header_kw = {"extra_headers": extra_headers} if extra_headers else {}

    messages = [
        {"role": "system", "content": system},
        {"role": "user", "content": user_message},
    ]

    try:
        response = client.chat.completions.create(
            **header_kw,
            model=model,
            temperature=0.1,
            response_format={"type": "json_object"},
            messages=messages,
            max_completion_tokens=max_tokens,
        )
    except Exception as json_mode_err:
        if "response_format" not in str(json_mode_err).lower():
            raise
        response = client.chat.completions.create(
            **header_kw,
            model=model,
            temperature=0.1,
            messages=messages,
            max_completion_tokens=max_tokens,
        )

    raw = response.choices[0].message.content or ""
    return _strip_markdown_fences(raw)


def _try_openrouter_chain(
    system_prompt: str,
    user_message: str,
    sheet_name: str,
    prompt_type: str,
    extracted: dict,
) -> tuple[dict, str]:
    """Try each OpenRouter model once; data tables use compact columns-only mode."""
    models = _openrouter_models()
    if not models:
        raise ValueError("No OpenRouter models configured")

    last_err: Exception | None = None
    compact_first = prompt_type == "data_table"

    for model in models:
        logger.info("OpenRouter trying %s for '%s'", model, sheet_name)
        try:
            raw_text = _call_openrouter(
                system_prompt,
                user_message,
                model,
                prompt_type=prompt_type,
                compact=compact_first,
            )
            schema = _parse_llm_json(raw_text, sheet_name)
            if _looks_truncated_json(raw_text):
                raise ValueError("truncated")
            if prompt_type == "data_table":
                schema = _finalize_data_table_schema(schema, extracted, sheet_name)
            return schema, model
        except Exception as e:
            last_err = e
            logger.warning(
                "OpenRouter %s failed for '%s': %s — next model",
                model,
                sheet_name,
                _short_error(e),
            )

    raise last_err or ValueError("All OpenRouter models failed")


def _parse_llm_json(raw_text: str, sheet_name: str) -> dict:
    try:
        parsed = json.loads(raw_text)
        if isinstance(parsed, list) and parsed and isinstance(parsed[0], dict):
            return parsed[0]
        if not isinstance(parsed, dict):
            raise ValueError(f"Expected JSON object for sheet '{sheet_name}', got {type(parsed).__name__}")
        return parsed
    except json.JSONDecodeError as e:
        truncated = _looks_truncated_json(raw_text)
        kind = "truncated" if truncated else "invalid"
        raise ValueError(
            f"LLM returned {kind} JSON for sheet '{sheet_name}': {e}\n\n"
            f"Raw output:\n{raw_text[:500]}"
        ) from e


def interpret_sheet(extracted: dict, prompt_type: str = "question_form") -> dict:
    """
    Try Gemini → OpenRouter (if Gemini fails) → raises so caller uses heuristic.
    Returns parsed JSON schema dict with _source = 'gemini' | 'openrouter'.
    """
    system_prompt = _load_prompt(prompt_type)
    user_message = _build_user_message(extracted, prompt_type)
    sheet_name = extracted["sheet_name"]

    # --- Try Gemini (single attempt — fail fast to OpenRouter) ---
    gemini_err: Exception | None = None
    try:
        raw_text = _call_gemini(system_prompt, user_message)
        if _looks_truncated_json(raw_text):
            raise ValueError("truncated")
        schema = _parse_llm_json(raw_text, sheet_name)
        schema["_source"] = "gemini"
        if prompt_type == "data_table":
            schema = _finalize_data_table_schema(schema, extracted, sheet_name)
        return schema
    except Exception as e:
        gemini_err = e

    if _skip_openrouter_for_sheet(extracted, prompt_type):
        col_count = _heuristic_column_count(extracted)
        logger.info(
            "Sheet '%s' has %d columns — skipping OpenRouter, using rule-based parser",
            sheet_name,
            col_count,
        )
        raise AllLLMsFailed(
            gemini_err,
            ValueError(f"Wide data table ({col_count} columns) — heuristic parser"),
        )

    logger.warning(
        "Gemini failed for '%s' (%s) — trying OpenRouter chain",
        sheet_name,
        _short_error(gemini_err),
    )

    # --- Try OpenRouter models (one attempt each, fast models first) ---
    try:
        schema, model_used = _try_openrouter_chain(
            system_prompt, user_message, sheet_name, prompt_type, extracted,
        )
        schema["_source"] = "openrouter"
        schema["_openrouter_model"] = model_used
        logger.info("OpenRouter succeeded for '%s' via %s", sheet_name, model_used)
        return schema
    except Exception as openrouter_err:
        logger.warning("OpenRouter chain failed for '%s': %s", sheet_name, openrouter_err)
        raise AllLLMsFailed(gemini_err, openrouter_err) from openrouter_err


def _interpret_with_fallback(extracted: dict, prompt_type: str) -> tuple[dict, list[dict]]:
    """
    Try Gemini first; on failure use heuristic parser for question_form sheets.
    Returns (schema, warnings).
    """
    sheet_name = extracted["sheet_name"]
    warnings: list[dict] = []

    try:
        schema = interpret_sheet(extracted, prompt_type=prompt_type)
        schema["_sheet_name"] = sheet_name

        # Gemini returned valid JSON but found no questions
        if prompt_type == "question_form" and not schema.get("questions"):
            # Known job listing — skip silently
            if is_job_reference_sheet(extracted):
                logger.info("Gemini: '%s' is a job listing — skipping", sheet_name)
                warnings.append({
                    "sheet": sheet_name,
                    "level": "info",
                    "message": "Job listing reference sheet — skipped (not a survey form).",
                })
                return None, warnings

            # Not a job listing but Gemini found nothing — fall through to heuristic
            logger.info("Gemini returned 0 questions for '%s' — trying heuristic", sheet_name)
            raise ValueError(f"Gemini returned 0 questions for '{sheet_name}'")

        return schema, warnings
    except AllLLMsFailed as both_err:
        llm_err = both_err
        fail_reason = (
            f"Gemini: {_short_error(both_err.gemini_err)}. "
            f"OpenRouter: {_short_error(both_err.openrouter_err)}."
        )
        logger.info("Heuristic fallback for '%s' — %s", sheet_name, fail_reason)
    except Exception as llm_err:
        fail_reason = _short_error(llm_err)
        logger.info("Heuristic fallback for '%s': %s", sheet_name, fail_reason)

    if prompt_type == "question_form":
        if is_job_reference_sheet(extracted):
            warnings.append({
                "sheet": sheet_name,
                "level": "info",
                "message": "Job listing reference sheet — skipped (not a survey form).",
            })
            return None, warnings

        schema = build_heuristic_schema(extracted)
        schema["_sheet_name"] = sheet_name
        count = len(schema.get("questions", []))
        unit = "questions"
    elif prompt_type == "data_table":
        schema = build_heuristic_data_table(extracted)
        schema["_sheet_name"] = sheet_name
        count = len(schema.get("columns", []))
        unit = "columns"
    else:
        raise llm_err

    used_heuristic_fast = (
        prompt_type == "data_table"
        and _heuristic_column_count(extracted) >= DATA_TABLE_SKIP_OPENROUTER_COLS
    )
    if used_heuristic_fast:
        message = (
            f"Wide data table ({count} {unit}) — used fast rule-based parser "
            f"(Gemini: {_short_error(llm_err.gemini_err) if isinstance(llm_err, AllLLMsFailed) else _short_error(llm_err)})."
        )
    else:
        message = (
            f"Gemini and OpenRouter failed — used rule-based parser "
            f"({count} {unit} detected). {fail_reason}"
        )
    warnings.append({
        "sheet": sheet_name,
        "level": "info" if used_heuristic_fast else "warning",
        "message": message,
    })
    return schema, warnings


def _wait_between_sheets(delay: int, on_progress: Callable | None, is_last: bool) -> None:
    if is_last or delay <= 0:
        return
    for remaining in range(delay, 0, -1):
        if on_progress:
            on_progress({"type": "waiting", "seconds": remaining})
        time.sleep(1)


def interpret_workbook(
    extracted_by_type: dict,
    on_progress: Callable | None = None,
    delay_between_sheets: int | None = None,
) -> dict:
    """
    Interpret all sheets sequentially with delay to respect Gemini rate limits.
    Question-form sheets first, then data-table sheets.
    """
    delay = delay_between_sheets if delay_between_sheets is not None else DELAY_BETWEEN_SHEETS

    result: dict = {
        "question_form_sections": [],
        "data_table_sections": [],
        "errors": [],
        "warnings": [],
        "extraction_summary": [],
    }

    all_sheets: list[tuple[dict, str]] = [
        (e, "question_form") for e in extracted_by_type.get("question_form", [])
    ] + [
        (e, "data_table") for e in extracted_by_type.get("data_table", [])
    ]

    total = len(all_sheets)

    for i, (extracted, prompt_type) in enumerate(all_sheets):
        sheet_name = extracted["sheet_name"]
        is_last = i == total - 1

        if on_progress:
            on_progress({
                "type": "processing",
                "sheet": sheet_name,
                "index": i,
                "total": total,
            })

        try:
            schema, warnings = _interpret_with_fallback(extracted, prompt_type)
            result["warnings"].extend(warnings)

            if schema is None:
                result["extraction_summary"].append({
                    "sheet": sheet_name,
                    "type": prompt_type,
                    "rows_extracted": len(extracted.get("rows", [])),
                    "questions_detected": 0,
                    "source": "skipped_reference",
                })
                if on_progress:
                    on_progress({
                        "type": "done",
                        "sheet": sheet_name,
                        "status": "skipped",
                        "source": "reference",
                    })
                _wait_between_sheets(delay, on_progress, is_last)
                continue

            if prompt_type == "question_form":
                result["question_form_sections"].append(schema)
                result["extraction_summary"].append({
                    "sheet": sheet_name,
                    "type": "question_form",
                    "rows_extracted": len(extracted.get("rows", [])),
                    "questions_detected": len(schema.get("questions", [])),
                    "source": schema.get("_source", "unknown"),
                })
            else:
                result["data_table_sections"].append(schema)
                result["extraction_summary"].append({
                    "sheet": sheet_name,
                    "type": "data_table",
                    "rows_extracted": len(extracted.get("rows", [])),
                    "columns_detected": len(schema.get("columns", [])),
                    "data_rows_detected": len(schema.get("rows", [])),
                    "source": schema.get("_source", "unknown"),
                })

            if on_progress:
                source = schema.get("_source", "unknown")
                status = "fallback" if source == "heuristic" else "success"
                on_progress({
                    "type": "done",
                    "sheet": sheet_name,
                    "status": status,
                    "source": source,
                })

        except Exception as e:
            result["errors"].append({
                "sheet": sheet_name,
                "level": "error",
                "message": str(e),
            })
            result["extraction_summary"].append({
                "sheet": sheet_name,
                "type": prompt_type,
                "rows_extracted": len(extracted.get("rows", [])),
                "questions_detected": 0,
                "source": "failed",
            })
            if on_progress:
                on_progress({
                    "type": "done",
                    "sheet": sheet_name,
                    "status": "error",
                    "reason": str(e)[:200],
                })

        _wait_between_sheets(delay, on_progress, is_last)

    return result
