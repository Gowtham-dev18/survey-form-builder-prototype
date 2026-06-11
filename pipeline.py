"""
End-to-end Excel → schema pipeline with disk cache and progress events.
"""

import logging
import os

from sheet_classifier import (
    classify_workbook,
    is_data_table_sheet,
    is_question_form_sheet,
    reclassify_extracted,
)
from row_extractor import extract_sheet_by_name, extract_workbook
from workbook_loader import get_sheet_names
from llm_interpreter import (
    count_questions,
    interpret_workbook,
    load_from_cache,
    save_to_cache,
)

logger = logging.getLogger(__name__)


def process_excel_file(file_path: str, on_progress=None) -> dict:
    """
    Full pipeline: cache check → classify → extract → interpret → cache save.
    Optional on_progress(event_dict) callback for SSE streaming.
    """
    cached = load_from_cache(file_path)
    if cached:
        logger.info("[CACHE HIT] %s", file_path)
        if on_progress:
            on_progress({"type": "cache_hit", "message": "Loaded from cache"})
        return cached

    if on_progress:
        on_progress({"type": "start", "message": "Reading Excel workbook..."})

    sheet_names = get_sheet_names(file_path)

    sheet_types = classify_workbook(sheet_names)
    extracted = extract_workbook(file_path, sheet_types)
    extracted, sheet_types = reclassify_extracted(extracted, sheet_types)

    question_count = len(extracted.get("question_form", []))
    table_count = len(extracted.get("data_table", []))
    total = question_count + table_count

    # Second pass: tabs named Sheet1 / misclassified reference may still be survey forms
    if total == 0:
        for name in sheet_names:
            if sheet_types.get(name) == "calculator":
                continue
            if name in [s["sheet_name"] for s in extracted.get("question_form", [])]:
                continue
            if name in [s["sheet_name"] for s in extracted.get("data_table", [])]:
                continue
            try:
                sheet_data = extract_sheet_by_name(file_path, name)
            except ValueError:
                continue
            if is_question_form_sheet(sheet_data):
                logger.info("Content reclassified '%s' as question_form", name)
                extracted.setdefault("question_form", []).append(sheet_data)
                sheet_types[name] = "question_form"
            elif is_data_table_sheet(sheet_data):
                logger.info("Content reclassified '%s' as data_table", name)
                extracted.setdefault("data_table", []).append(sheet_data)
                sheet_types[name] = "data_table"

        question_count = len(extracted.get("question_form", []))
        table_count = len(extracted.get("data_table", []))
        total = question_count + table_count

    if total == 0:
        ref_sheets = [n for n, t in sheet_types.items() if t == "reference"]
        schema = {
            "question_form_sections": [],
            "data_table_sections": [],
            "errors": [],
            "warnings": [{
                "sheet": "workbook",
                "level": "warning",
                "message": (
                    "No survey question sheets found in this file. "
                    "It may only contain job listings or reference sheets "
                    f"({', '.join(ref_sheets) or 'check sheet names'}). "
                    "Upload the full survey workbook (e.g. Basic Information, "
                    "Salary Administration, Variable Pay, Benefits) or use demo data."
                ),
            }],
            "extraction_summary": [],
            "sheet_classifications": sheet_types,
            "_from_cache": False,
        }
        logger.warning("No processable sheets in workbook")
        return schema

    if on_progress:
        on_progress({"type": "start", "total": total, "message": f"Processing {total} sheets..."})

    schema = interpret_workbook(extracted, on_progress=on_progress)
    schema["sheet_classifications"] = sheet_types
    schema["_from_cache"] = False

    # Drop empty sections Gemini couldn't map
    schema["question_form_sections"] = [
        s for s in schema.get("question_form_sections", [])
        if s.get("questions")
    ]

    if count_questions(schema) == 0 and not schema.get("data_table_sections"):
        schema.setdefault("warnings", []).append({
            "sheet": "workbook",
            "level": "warning",
            "message": (
                "Could not detect any survey questions in this file. "
                "Try the full INVISTA survey workbook or use 'Try with demo data'."
            ),
        })

    save_to_cache(file_path, schema)

    q_sections = len(schema.get("question_form_sections", []))
    q_total = sum(len(s.get("questions", [])) for s in schema.get("question_form_sections", []))
    t_sections = len(schema.get("data_table_sections", []))
    t_cols = sum(len(t.get("columns", [])) for t in schema.get("data_table_sections", []))
    logger.info(
        "Pipeline complete: %d question sections (%d questions), "
        "%d data tables (%d columns), %d warnings",
        q_sections,
        q_total,
        t_sections,
        t_cols,
        len(schema.get("warnings", [])),
    )

    return schema
