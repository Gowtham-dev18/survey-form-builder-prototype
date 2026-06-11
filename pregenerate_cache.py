#!/usr/bin/env python3
"""
Pre-generate disk cache for an Excel file (run once before demo day).

Usage:
  cd backend
  source venv/bin/activate
  python pregenerate_cache.py path/to/2025SCG-01_INVISTA_orig_2.xlsx
"""

import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python pregenerate_cache.py <path-to.xlsx>")
        sys.exit(1)

    file_path = Path(sys.argv[1]).resolve()
    if not file_path.exists():
        print(f"File not found: {file_path}")
        sys.exit(1)

    from pipeline import process_excel_file
    from llm_interpreter import get_cache_path

    print(f"Processing: {file_path}")
    print(f"This will take ~{11 * 13 // 60} minutes on a cold run (13s delay between sheets).\n")

    result = process_excel_file(str(file_path))

    sections = len(result.get("question_form_sections", []))
    questions = sum(
        len(s.get("questions", [])) for s in result.get("question_form_sections", [])
    )
    cache_path = get_cache_path(str(file_path))

    print(f"\nDone.")
    print(f"  Sections : {sections}")
    print(f"  Questions: {questions}")
    print(f"  Cache    : {cache_path}")
    print(f"\nRe-uploading the same file will now load instantly.")


if __name__ == "__main__":
    main()
