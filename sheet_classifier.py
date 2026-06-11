"""
Classifies each sheet in a workbook into one of:
  question_form  — interactive Q&A survey (primary target)
  data_table     — numeric compensation data grid
  reference      — instructions, job listings, cover pages
  calculator     — calculation worksheets (skip)
"""

import re

REFERENCE_KEYWORDS = [
    "instructions", "jobs", "general instructions", "data form instructions",
    "exempt jobs", "non-exempt admin jobs", "non-exempt (hrly)",
]
QUESTION_FORM_NAME_KEYWORDS = [
    "basic information", "salary administration", "variable pay",
    "misc. practices", "benefits", "2025 benefits",
]
CALCULATOR_KEYWORDS = [
    "gross pay", "worksheet", "ot over"
]
DATA_TABLE_KEYWORDS = [
    "data form", "progression rates", "operator pay", "supervisor pay",
]


def classify_sheet(sheet_name: str) -> str:
    name = sheet_name.lower().strip()

    for kw in CALCULATOR_KEYWORDS:
        if kw in name:
            return "calculator"

    for kw in QUESTION_FORM_NAME_KEYWORDS:
        if kw in name:
            return "question_form"

    for kw in REFERENCE_KEYWORDS:
        if kw in name:
            return "reference"

    # Cover/contact tabs without survey section names are reference-only
    if "cover" in name and "contact" in name:
        return "reference"

    for kw in DATA_TABLE_KEYWORDS:
        if kw in name:
            return "data_table"

    return "question_form"


def classify_workbook(sheet_names: list[str]) -> dict[str, str]:
    return {name: classify_sheet(name) for name in sheet_names}


# Content signals for job-code reference sheets (not fillable survey forms)
_JOB_REFERENCE_SIGNALS = [
    "positions (",
    " jobs)",
    " jobs (",
    "exempt jobs",
    "administration positions",
    "hourly) opr",
    "report bonus",
]
_QUESTION_FORM_CONTENT_SIGNALS = [
    "basic information worksheet",
    "please enter your answers in column",
    "salary administration",
    "variable pay",
    "misc. practices",
    "2025 benefits",
    "company information:",
    "survey completed by",
]
_PAY_DATA_SIGNALS = [
    "avg", "base pay", "lowest", "highest", "bonus", "range min", "# ee",
    "actual base pay", "salary (wage) range", "incentive", "flsa", "job code",
    "number of ee", "average base", "range minimum", "range maximum",
]
_JOB_COUNT_RE = re.compile(r"\(\d+\s*jobs?\)", re.I)
_JOB_CODE_RE = re.compile(r"^\d{3,5}$")

_DATA_TABLE_CONTENT_SIGNALS = [
    "actual base pay", "salary (wage) range", "flsa", "incentive opportunity",
    "number of ee", "range minimum", "range maximum", "data form instructions",
    "scg compensation survey", "data as of",
]


def is_question_form_sheet(extracted: dict) -> bool:
    """
    Detect fillable survey worksheets from cell content (works when tab is named Sheet1).
    e.g. Basic Information — vertical labels in col D, answers in col E.
    """
    if is_data_table_sheet(extracted):
        return False

    rows = extracted.get("rows", [])[:50]
    blob = " ".join(str(c) for r in rows for c in r.get("cells", [])).lower()

    if any(signal in blob for signal in _QUESTION_FORM_CONTENT_SIGNALS):
        return True

    # Header row with Answers / Comments columns
    for row in rows[:20]:
        cells = [str(c).strip().lower() for c in row.get("cells", [])]
        if "answers" in cells and "comments" in cells:
            return True

    # Numbered section blocks: B=1, C="Company Information:"
    for row in rows[:30]:
        cells = row.get("cells", [])
        if len(cells) >= 3:
            section_num = str(cells[1]).strip()
            section_title = str(cells[2]).strip().lower()
            if section_num == "1" and (
                "company information" in section_title
                or "reporting data" in section_title
            ):
                return True

    return False


def is_job_reference_sheet(extracted: dict) -> bool:
    """
    Detect job-listing reference sheets from row content.
    e.g. 'NON-EXEMPT ADMINISTRATION POSITIONS (13 Jobs)' with job codes — not a Q&A form.
    """
    if is_question_form_sheet(extracted):
        return False

    rows = extracted.get("rows", [])[:30]
    blob = " ".join(str(c) for r in rows for c in r.get("cells", [])).lower()

    # Pay data grids stay as data_table even if they mention jobs
    if any(signal in blob for signal in _PAY_DATA_SIGNALS):
        return False

    if any(signal in blob for signal in _JOB_REFERENCE_SIGNALS):
        return True

    if _JOB_COUNT_RE.search(blob):
        return True

    # Many rows with 3–5 digit job codes (e.g. 1101, 1102) → job listing
    code_rows = sum(
        1 for r in rows
        if any(_JOB_CODE_RE.match(str(c).strip()) for c in r.get("cells", []))
    )
    if code_rows >= 4:
        return True

    return False


def is_data_table_sheet(extracted: dict) -> bool:
    """Detect compensation data-grid sheets from content when sheet name is generic."""
    rows = extracted.get("rows", [])[:20]
    blob = " ".join(str(c) for r in rows for c in r.get("cells", [])).lower()
    return any(signal in blob for signal in _DATA_TABLE_CONTENT_SIGNALS)


def reclassify_extracted(
    extracted: dict[str, list],
    sheet_types: dict[str, str],
) -> tuple[dict[str, list], dict[str, str]]:
    """
    Move misclassified sheets to the right bucket based on content.
    - Job listings → reference (skip)
    - Compensation grids mistaken for question_form → data_table
    """
    kept_questions: list[dict] = []
    for sheet in extracted.get("question_form", []):
        name = sheet["sheet_name"]
        if is_question_form_sheet(sheet):
            sheet_types[name] = "question_form"
            kept_questions.append(sheet)
        elif is_job_reference_sheet(sheet):
            sheet_types[name] = "reference"
        elif is_data_table_sheet(sheet):
            sheet_types[name] = "data_table"
            extracted.setdefault("data_table", []).append(sheet)
        else:
            kept_questions.append(sheet)
    extracted["question_form"] = kept_questions
    return extracted, sheet_types
