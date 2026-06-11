"""
Rule-based schema builder used when the LLM call fails.
Handles the common compensation-survey patterns from the INVISTA workbook.
"""

import re

YES_VALUES = {"yes", "y", "true", "1"}
DATE_HINT = re.compile(r"mm[-/]dd|date|yyyy", re.I)
NUMBER_HINT = re.compile(r"number of|how many|after ___|percentage|amount|count|years", re.I)


def _pad(cells: list, n: int = 8) -> list[str]:
    out = list(cells)
    while len(out) < n:
        out.append("")
    return out


def _is_yes(val: str) -> bool:
    return val.strip().lower() in YES_VALUES


def _infer_type(label: str, value: str = "") -> str:
    label_l = label.lower()
    if DATE_HINT.search(label):
        return "date"
    if NUMBER_HINT.search(label):
        return "number"
    if _is_yes(value) or label_l.startswith("do you ") or label_l.startswith("does "):
        return "yes_no"
    return "text"


def _groups_from_headers(column_headers: dict) -> list[str]:
    groups = []
    for val in column_headers.values():
        if val and "comment" not in val.lower():
            groups.append(val)
    return groups


def _label_from_row(cells: list[str]) -> str:
    """Pick the best label cell from a row (skip short markers like A/B/1/YES)."""
    candidates = []
    for i, c in enumerate(cells):
        c = c.strip()
        if not c:
            continue
        if len(c) == 1 and (c.isalpha() or c.isdigit()):
            continue
        if _is_yes(c):
            continue
        if re.match(r"^\d{1,2}/\d{1,2}", c):
            continue
        candidates.append((len(c), i, c))
    if not candidates:
        return ""
    candidates.sort(reverse=True)
    return candidates[0][2]


def _has_group_answers(cells: list[str], group_count: int) -> bool:
    """Check if row has YES values in employee-group columns (typically D/E/F)."""
    answer_cols = cells[3:3 + group_count] if group_count else []
    return any(_is_yes(v) for v in answer_cols) or any(v.strip() for v in answer_cols)


def build_heuristic_schema(extracted: dict) -> dict:
    sheet_name = extracted["sheet_name"]
    column_headers = extracted.get("column_headers", {})
    rows = extracted.get("rows", [])
    groups = _groups_from_headers(column_headers)

    questions = []
    q_idx = 0
    i = 0

    while i < len(rows):
        cells = _pad(rows[i]["cells"])
        col_a, col_b, col_c = cells[0], cells[1], cells[2]

        # Pattern: letter header in A + question in B  (e.g. A | Do you have a FORMAL program...)
        if len(col_a) == 1 and col_a.isalpha() and col_b:
            q_idx += 1
            header_label = col_b
            sub_fields = []
            numbered_subs = []
            j = i + 1

            while j < len(rows):
                sub = _pad(rows[j]["cells"])
                sa, sb, sc = sub[0], sub[1], sub[2]

                # Next letter section
                if len(sa) == 1 and sa.isalpha() and sb:
                    break

                # Numbered sub-question under this header (B=1,2,3 and C=label)
                if sb.isdigit() and sc:
                    sf_type = _infer_type(sc, sub[3] if len(sub) > 3 else "")
                    default = sub[3] if len(sub) > 3 and sub[3] and not _is_yes(sub[3]) else ""
                    numbered_subs.append({
                        "id": f"q{q_idx}_{sb}",
                        "label": sc,
                        "type": sf_type,
                        "default": default,
                    })
                    j += 1
                    continue

                # Checkbox sub-item (C=label, D/E/F may have YES)
                if not sa and not sb and sc:
                    sub_fields.append({
                        "id": f"q{q_idx}_sf{len(sub_fields)}",
                        "label": sc,
                        "type": "checkbox",
                    })
                    j += 1
                    continue

                # Row with only a label in C under an open header
                if sc and not sa and not sb:
                    sub_fields.append({
                        "id": f"q{q_idx}_sf{len(sub_fields)}",
                        "label": sc,
                        "type": "checkbox",
                    })
                    j += 1
                    continue

                break

            if sub_fields and groups:
                questions.append({
                    "id": f"q{q_idx}",
                    "label": header_label,
                    "type": "checkbox_multi_column",
                    "required": False,
                    "group_scoped": True,
                    "comment_field": "comment" in str(column_headers).lower(),
                    "sub_fields": sub_fields,
                })
            elif numbered_subs:
                questions.append({
                    "id": f"q{q_idx}",
                    "label": header_label,
                    "type": "text_group",
                    "required": False,
                    "group_scoped": False,
                    "comment_field": False,
                    "sub_fields": numbered_subs,
                })
            else:
                questions.append({
                    "id": f"q{q_idx}",
                    "label": header_label,
                    "type": _infer_type(header_label),
                    "required": False,
                    "group_scoped": False,
                    "comment_field": False,
                })

            i = j
            continue

        # Pattern: numbered section header (B=1, C=section title like "Company Information:")
        if col_b.isdigit() and col_c and not col_a:
            q_idx += 1
            section_label = col_c.rstrip(":")
            sub_fields = []
            j = i + 1

            while j < len(rows):
                sub = _pad(rows[j]["cells"])
                sa, sb, sc, sd = sub[0], sub[1], sub[2], sub[3] if len(sub) > 3 else ""

                if (len(sa) == 1 and sa.isalpha() and sb) or (sb.isdigit() and sc and not sa):
                    break

                # Sub-field: C=label, D=value
                if not sa and not sb and sc:
                    sub_fields.append({
                        "id": f"q{q_idx}_sf{len(sub_fields)}",
                        "label": sc,
                        "type": "text",
                        "default": sd,
                    })
                    j += 1
                    continue
                break

            if sub_fields:
                questions.append({
                    "id": f"q{q_idx}",
                    "label": section_label,
                    "type": "text_group",
                    "required": section_label.lower().startswith("company"),
                    "group_scoped": False,
                    "comment_field": False,
                    "sub_fields": sub_fields,
                })
            i = j
            continue

        # Single-row question
        label = _label_from_row(cells)
        if label and len(label) > 3:
            # Find answer value (first non-label non-empty cell after label column)
            value = ""
            for c in cells:
                c = c.strip()
                if c and c != label and not _is_yes(c):
                    value = c
                    break

            q_idx += 1
            q_type = _infer_type(label, value)

            # Row looks like a checkbox grid item when groups exist
            if groups and col_c and _has_group_answers(cells, len(groups)):
                questions.append({
                    "id": f"q{q_idx}",
                    "label": col_c,
                    "type": "yes_no",
                    "required": False,
                    "group_scoped": False,
                    "comment_field": False,
                    "default": "yes" if any(_is_yes(c) for c in cells[3:]) else "",
                })
            else:
                questions.append({
                    "id": f"q{q_idx}",
                    "label": label,
                    "type": q_type,
                    "required": False,
                    "group_scoped": False,
                    "comment_field": "comment" in label.lower(),
                    "default": value,
                })

        i += 1

    return {
        "section": sheet_name,
        "groups": groups,
        "questions": questions,
        "_source": "heuristic",
    }


def _infer_column_type(label: str) -> str:
    l = label.lower()
    if "%" in label or "percent" in l:
        return "percent"
    if any(k in l for k in ["bonus?", "y/n", "yes/no"]):
        return "yes_no"
    if any(k in l for k in ["# ee", "# of", "count", "number of", "avg", "average",
                             "min", "max", "pay", "lowest", "highest", "mid", "range"]):
        return "number"
    return "text"


def build_heuristic_data_table(extracted: dict) -> dict:
    """
    Build a compensation data-grid schema from extracted rows.
    Finds the header row, infers column types, and includes existing row data.
    """
    sheet_name = extracted["sheet_name"]
    rows = extracted.get("rows", [])

    if not rows:
        return {
            "table_name": sheet_name,
            "columns": [],
            "rows": [],
            "_source": "heuristic",
        }

    # Header row = row with the most non-empty cells (scan first 25 rows)
    header_idx = 0
    best_count = 0
    for i, row in enumerate(rows[:25]):
        count = sum(1 for c in row["cells"] if str(c).strip())
        if count > best_count and count >= 3:
            best_count = count
            header_idx = i

    header_cells = _pad(rows[header_idx]["cells"], 24)
    columns = []
    col_index_map: list[tuple[int, str]] = []  # (cell_index, col_id)

    for i, label in enumerate(header_cells):
        label = str(label).strip()
        if not label:
            continue
        col_id = f"col_{i}"
        columns.append({
            "id": col_id,
            "label": label,
            "type": _infer_column_type(label),
            "required": False,
            "width": "md",
        })
        col_index_map.append((i, col_id))

    data_rows = []
    for row in rows[header_idx + 1:]:
        cells = _pad(row["cells"], len(header_cells))
        if all(not str(c).strip() for c in cells):
            continue

        row_cells = {}
        for cell_idx, col_id in col_index_map:
            row_cells[col_id] = str(cells[cell_idx]).strip() if cell_idx < len(cells) else ""

        if any(row_cells.values()):
            data_rows.append({
                "id": f"row_{row['row']}",
                "cells": row_cells,
            })

    return {
        "table_name": sheet_name,
        "columns": columns,
        "rows": data_rows[:150],
        "_source": "heuristic",
    }
