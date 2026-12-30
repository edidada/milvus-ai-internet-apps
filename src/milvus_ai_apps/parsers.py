"""Document parsers for enterprise text, HTML, DOCX, XLSX and PDF uploads."""

from __future__ import annotations

import io
import re
import shutil
import subprocess
import tempfile
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from xml.etree import ElementTree

_DOCX_NS = {
    "w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main",
}
_XLSX_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
_BLANK_LINES_RE = re.compile(r"\n{3,}")
_OCR_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def _decode_text(data: bytes) -> str:
    try:
        return data.decode("utf-8-sig")
    except UnicodeDecodeError:
        try:
            return data.decode("gb18030")
        except UnicodeDecodeError as exc:
            raise ValueError("text file must be UTF-8 or GB18030 encoded") from exc


class _HTMLTextExtractor(HTMLParser):
    _BLOCK_TAGS = {
        "p",
        "div",
        "br",
        "li",
        "tr",
        "section",
        "article",
        "table",
        "ul",
        "ol",
    }
    _HEADING_TAGS = {"h1": 1, "h2": 2, "h3": 3, "h4": 4, "h5": 5, "h6": 6}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self._parts: list[str] = []
        self._skip_depth = 0

    def handle_starttag(self, tag: str, attrs) -> None:
        tag = tag.lower()
        if tag in {"script", "style", "noscript"}:
            self._skip_depth += 1
            return
        if tag in self._HEADING_TAGS:
            self._parts.append("\n" + "#" * self._HEADING_TAGS[tag] + " ")
        elif tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag in {"script", "style", "noscript"}:
            self._skip_depth = max(0, self._skip_depth - 1)
            return
        if tag in self._HEADING_TAGS or tag in self._BLOCK_TAGS:
            self._parts.append("\n")

    def handle_data(self, data: str) -> None:
        if self._skip_depth == 0:
            self._parts.append(data)

    def text(self) -> str:
        raw = "".join(self._parts)
        lines = [line.strip() for line in raw.splitlines()]
        return _BLANK_LINES_RE.sub("\n\n", "\n".join(line for line in lines if line)).strip()


def _parse_html(data: bytes) -> str:
    parser = _HTMLTextExtractor()
    parser.feed(_decode_text(data))
    parser.close()
    return parser.text()


def _parse_docx(data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            document_xml = archive.read("word/document.xml")
    except (KeyError, zipfile.BadZipFile) as exc:
        raise ValueError("invalid DOCX document") from exc
    try:
        root = ElementTree.fromstring(document_xml)
    except ElementTree.ParseError as exc:
        raise ValueError("invalid DOCX document XML") from exc
    w_ns = _DOCX_NS["w"]
    lines: list[str] = []
    for paragraph in root.findall(".//w:body//w:p", _DOCX_NS):
        parts: list[str] = []
        for node in paragraph.iter():
            if node.tag == f"{{{w_ns}}}t" and node.text:
                parts.append(node.text)
            elif node.tag == f"{{{w_ns}}}tab":
                parts.append("\t")
            elif node.tag == f"{{{w_ns}}}br":
                parts.append("\n")
        text = "".join(parts).strip()
        if not text:
            continue
        style_el = paragraph.find("./w:pPr/w:pStyle", _DOCX_NS)
        style = ""
        if style_el is not None:
            style = style_el.get(f"{{{w_ns}}}val", "")
        if style.lower().startswith("heading"):
            match = re.search(r"(\d+)", style)
            level = min(6, max(1, int(match.group(1)))) if match else 1
            text = f"{'#' * level} {text}"
        lines.append(text)
    return "\n".join(lines)


def _xlsx_shared_strings(archive: zipfile.ZipFile) -> list[str]:
    try:
        xml_bytes = archive.read("xl/sharedStrings.xml")
    except KeyError:
        return []
    try:
        root = ElementTree.fromstring(xml_bytes)
    except ElementTree.ParseError as exc:
        raise ValueError("invalid XLSX shared strings XML") from exc
    values: list[str] = []
    for item in root.findall(f"{{{_XLSX_NS}}}si"):
        values.append(
            "".join(node.text or "" for node in item.iter() if node.tag.endswith("}t"))
        )
    return values


def _parse_xlsx(data: bytes) -> str:
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            names = archive.namelist()
            shared = _xlsx_shared_strings(archive)
            sheet_paths = sorted(
                name
                for name in names
                if re.fullmatch(r"xl/worksheets/sheet\d+\.xml", name)
            )
            lines: list[str] = []
            for sheet_index, sheet_path in enumerate(sheet_paths, start=1):
                try:
                    root = ElementTree.fromstring(archive.read(sheet_path))
                except ElementTree.ParseError as exc:
                    raise ValueError("invalid XLSX worksheet XML") from exc
                lines.append(f"## Sheet {sheet_index}")
                for row in root.findall(f".//{{{_XLSX_NS}}}row"):
                    cells: list[str] = []
                    for cell in row.findall(f"{{{_XLSX_NS}}}c"):
                        cell_type = cell.get("t", "")
                        value = ""
                        if cell_type == "s":
                            raw = cell.find(f"{{{_XLSX_NS}}}v")
                            if raw is not None and raw.text is not None:
                                try:
                                    value = shared[int(raw.text)]
                                except (ValueError, IndexError):
                                    value = raw.text
                        elif cell_type == "inlineStr":
                            value = "".join(
                                node.text or ""
                                for node in cell.iter()
                                if node.tag.endswith("}t")
                            )
                        else:
                            raw = cell.find(f"{{{_XLSX_NS}}}v")
                            value = raw.text if raw is not None and raw.text else ""
                        cells.append(value.strip())
                    if any(cells):
                        lines.append("\t".join(cells))
    except zipfile.BadZipFile as exc:
        raise ValueError("invalid XLSX document") from exc
    return "\n".join(lines)


def _parse_pdf(data: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError as exc:  # pragma: no cover - pypdf is a runtime dependency
        raise ValueError("PDF parsing requires the pypdf package") from exc
    try:
        reader = PdfReader(io.BytesIO(data))
        if reader.is_encrypted:
            raise ValueError("encrypted PDF documents are not supported")
        pages: list[str] = []
        for page in reader.pages:
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(text)
    except ValueError:
        raise
    except Exception as exc:
        raise ValueError(f"invalid PDF document: {exc}") from exc
    return "\n\n".join(pages)


def _parse_image_ocr(data: bytes, ocr_lang: str, suffix: str) -> str:
    executable = shutil.which("tesseract")
    if not executable:
        raise ValueError("image OCR requires the tesseract executable")
    temp_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as handle:
            handle.write(data)
            temp_path = handle.name
        try:
            completed = subprocess.run(
                [executable, temp_path, "stdout", "-l", ocr_lang],
                capture_output=True,
                text=True,
                timeout=60,
                check=False,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise ValueError(f"OCR failed: {exc}") from exc
        finally:
            Path(temp_path).unlink(missing_ok=True)
    except OSError as exc:
        raise ValueError(f"OCR failed to prepare temporary file: {exc}") from exc
    if completed.returncode != 0:
        detail = completed.stderr.strip() or f"exit code {completed.returncode}"
        raise ValueError(f"OCR failed: {detail}")
    return completed.stdout.strip()


def parse_document(filename: str, data: bytes, *, ocr_lang: str = "eng") -> str:
    """Extract text from a document file based on its extension."""

    suffix = Path(filename).suffix.lower()
    if suffix in {".txt", ".md", ".markdown"}:
        text = _decode_text(data)
    elif suffix in {".html", ".htm"}:
        text = _parse_html(data)
    elif suffix == ".docx":
        text = _parse_docx(data)
    elif suffix == ".xlsx":
        text = _parse_xlsx(data)
    elif suffix == ".pdf":
        text = _parse_pdf(data)
    elif suffix in _OCR_SUFFIXES:
        text = _parse_image_ocr(data, ocr_lang, suffix)
    else:
        raise ValueError(f"unsupported document type: {suffix or 'unknown'}")
    if not text.strip():
        raise ValueError("document contains no extractable text")
    return text