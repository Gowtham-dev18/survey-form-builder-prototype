"""
Resilient Excel loading for legacy compensation survey workbooks.

Some INVISTA / Quorum exports ship with broken styles.xml that crashes openpyxl
(IndexError in cellStyleXfs). We recover by reading sheet names via zip/XML and
falling back to a minimal stylesheet when needed.
"""

import logging
import os
import tempfile
import zipfile
import xml.etree.ElementTree as ET

import openpyxl

logger = logging.getLogger(__name__)

_WORKBOOK_NS = {
    "main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
}

def _minimal_styles_xml(num_cell_xfs: int = 512) -> bytes:
    """Enough cellXfs entries so legacy sheets with high style_id values still load."""
    xf = '<xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0"/>'
    xfs = xf * num_cell_xfs
    return f"""<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<styleSheet xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main">
  <fonts count="1"><font><sz val="11"/><color theme="1"/><name val="Calibri"/><family val="2"/></font></fonts>
  <fills count="2"><fill><patternFill patternType="none"/></fill><fill><patternFill patternType="gray125"/></fill></fills>
  <borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>
  <cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
  <cellXfs count="{num_cell_xfs}">{xfs}</cellXfs>
  <cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
</styleSheet>""".encode()

_STYLE_ERRORS = (IndexError, KeyError, TypeError, ValueError)


def get_sheet_names(file_path: str) -> list[str]:
    """Read worksheet tab names without parsing styles.xml."""
    with zipfile.ZipFile(file_path, "r") as zf:
        with zf.open("xl/workbook.xml") as f:
            root = ET.parse(f).getroot()
    names: list[str] = []
    for sheet in root.findall(".//main:sheet", _WORKBOOK_NS):
        name = sheet.get("name")
        if name:
            names.append(name)
    return names


def _copy_with_minimal_styles(src_path: str) -> str:
    fd, dst = tempfile.mkstemp(suffix=".xlsx")
    os.close(fd)
    with zipfile.ZipFile(src_path, "r") as zin, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            data = zin.read(info.filename)
            if info.filename == "xl/styles.xml":
                data = _minimal_styles_xml()
            zout.writestr(info, data)
    return dst


def _cleanup_repair_temp(wb) -> None:
    path = getattr(wb, "_repair_temp_path", None)
    if path and os.path.exists(path):
        try:
            os.unlink(path)
        except OSError:
            pass
    wb._repair_temp_path = None


def safe_load_workbook(file_path: str, **kwargs):
    """
    Load an .xlsx workbook. On stylesheet parse errors, retries with data_only
    then a repaired copy of the file (minimal styles.xml).

    If a temp repaired file is used, it is deleted when wb.close() is called.
  """
    load_kwargs = {"keep_links": False}
    load_kwargs.update(kwargs)
    data_only = bool(load_kwargs.pop("data_only", False))
    read_only = bool(load_kwargs.pop("read_only", False))
    original_close = None

    for try_data_only in (data_only, True):
        try:
            wb = openpyxl.load_workbook(
                file_path,
                data_only=try_data_only,
                read_only=read_only,
                **load_kwargs,
            )
            wb._repair_temp_path = None
            return wb
        except _STYLE_ERRORS as e:
            logger.warning("openpyxl stylesheet error (%s), retrying load strategy", e)

    repaired_path = _copy_with_minimal_styles(file_path)
    logger.info("Loading workbook with repaired stylesheet: %s", os.path.basename(file_path))
    wb = openpyxl.load_workbook(
        repaired_path,
        data_only=True,
        keep_links=False,
        read_only=False,
    )
    wb._repair_temp_path = repaired_path
    original_close = wb.close

    def close_with_cleanup():
        if original_close:
            original_close()
        _cleanup_repair_temp(wb)

    wb.close = close_with_cleanup
    return wb
