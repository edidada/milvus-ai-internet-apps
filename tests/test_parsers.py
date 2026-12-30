from __future__ import annotations

import io
import zipfile

import pytest

from milvus_ai_apps.parsers import parse_document

DOCX_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
XLSX_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"


def _zip_bytes(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
        for name, content in files.items():
            archive.writestr(name, content)
    return buffer.getvalue()


def test_parse_html_extracts_headings_and_blocks_scripts() -> None:
    html = (
        "<html><body><h1>员工手册</h1>"
        "<script>alert('bad')</script>"
        "<p>报销流程 &amp; 审批</p>"
        "</body></html>"
    ).encode()
    text = parse_document("handbook.html", html)
    assert "# 员工手册" in text
    assert "报销流程 & 审批" in text
    assert "alert" not in text


def test_parse_docx_keeps_heading_styles() -> None:
    document_xml = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<w:document xmlns:w="{DOCX_NS}"><w:body>'
        "<w:p><w:pPr><w:pStyle w:val=\"Heading1\"/></w:pPr>"
        "<w:r><w:t>总则</w:t></w:r></w:p>"
        "<w:p><w:r><w:t>报销需提供发票。</w:t></w:r></w:p>"
        "</w:body></w:document>"
    )
    data = _zip_bytes({"word/document.xml": document_xml})
    text = parse_document("policy.docx", data)
    assert "# 总则" in text
    assert "报销需提供发票。" in text


def test_parse_xlsx_reads_shared_strings() -> None:
    shared = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<sst xmlns="{XLSX_NS}">'
        "<si><t>部门</t></si><si><t>预算</t></si></sst>"
    )
    sheet = (
        f'<?xml version="1.0" encoding="UTF-8"?>'
        f'<worksheet xmlns="{XLSX_NS}"><sheetData>'
        '<row r="1"><c r="A1" t="s"><v>0</v></c>'
        '<c r="B1" t="s"><v>1</v></c></row>'
        "</sheetData></worksheet>"
    )
    data = _zip_bytes({"xl/sharedStrings.xml": shared, "xl/worksheets/sheet1.xml": sheet})
    text = parse_document("budget.xlsx", data)
    assert "## Sheet 1" in text
    assert "部门\t预算" in text


def test_parse_document_rejects_unsupported_and_empty(tmp_path) -> None:
    with pytest.raises(ValueError, match="unsupported document type"):
        parse_document("payload.exe", b"data")
    with pytest.raises(ValueError, match="no extractable text"):
        parse_document("empty.txt", b"   ")
    with pytest.raises(ValueError, match="invalid PDF"):
        parse_document("broken.pdf", b"not a pdf")