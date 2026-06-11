"""
Extracts raw row data from an Excel worksheet via openpyxl.
Produces the structured dict that gets passed to the LLM.
"""

from openpyxl.utils import get_column_letter

from workbook_loader import safe_load_workbook

GROUP_HINT_KEYWORDS = ["non-exempt", "exempt", "hourly", "admin", "operations", "comments"]
END_MARKERS = ["end of", "end worksheet", "© compensation resources"]


def _cell_value(cell) -> str:
    """Return cell value as a clean string, empty string if None."""
    v = cell.value
    if v is None:
        return ""
    return str(v).strip()


def _is_end_marker(row_cells: list[str]) -> bool:
    joined = " ".join(row_cells).lower()
    return any(marker in joined for marker in END_MARKERS)


def _detect_column_headers(ws) -> dict[str, str]:
    """
    Scan the first 15 rows for a row that looks like column headers
    (contains 2+ cells matching group hint keywords).
    Returns {col_letter: header_label}.
    """
    headers: dict[str, str] = {}
    for row in ws.iter_rows(min_row=1, max_row=15):
        row_vals = [_cell_value(c) for c in row]
        matches = sum(
            1 for v in row_vals
            if any(kw in v.lower() for kw in GROUP_HINT_KEYWORDS)
        )
        if matches >= 2:
            for cell in row:
                val = _cell_value(cell)
                if val and any(kw in val.lower() for kw in GROUP_HINT_KEYWORDS):
                    headers[get_column_letter(cell.column)] = val
            break
    return headers


def extract_sheet(ws) -> dict:
    """
    Extract all meaningful rows from a worksheet.
    Returns:
        {
          "sheet_name": str,
          "column_headers": {"D": "Non-Exempt (Hourly) Ops", ...},
          "rows": [{"row": int, "cells": [str, ...]}]
        }
    """
    column_headers = _detect_column_headers(ws)
    rows_out = []

    for row in ws.iter_rows():
        cells = [_cell_value(c) for c in row]
        # Skip entirely empty rows
        if all(v == "" for v in cells):
            continue
        # Stop at end-of-worksheet markers
        if _is_end_marker(cells):
            break
        rows_out.append({"row": row[0].row, "cells": cells})

    return {
        "sheet_name": ws.title,
        "column_headers": column_headers,
        "rows": rows_out,
    }


def extract_sheet_by_name(file_path: str, sheet_name: str) -> dict:
    """Extract one worksheet by tab name."""
    wb = safe_load_workbook(file_path, data_only=True)
    try:
        if sheet_name not in wb.sheetnames:
            raise ValueError(f"Sheet '{sheet_name}' not found")
        return extract_sheet(wb[sheet_name])
    finally:
        wb.close()


def extract_workbook(file_path: str, sheet_types: dict[str, str]) -> dict[str, dict]:
    """
    Open the workbook and extract raw row data for each sheet,
    keyed by classification type.

    Returns:
        {
          "question_form": [extracted_sheet, ...],
          "data_table": [extracted_sheet, ...]
        }
    """
    wb = safe_load_workbook(file_path, data_only=True)
    try:
        result: dict[str, list] = {"question_form": [], "data_table": []}

        for sheet_name, sheet_type in sheet_types.items():
            if sheet_type not in ("question_form", "data_table"):
                continue
            if sheet_name not in wb.sheetnames:
                continue
            ws = wb[sheet_name]
            extracted = extract_sheet(ws)
            result[sheet_type].append(extracted)

        return result
    finally:
        wb.close()
