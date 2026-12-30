"""Deterministic structure-aware text chunking for knowledge-base ingestion."""

from __future__ import annotations

import re
from dataclasses import dataclass

_SENTENCE_BOUNDARY = re.compile(r"(?<=[。！？!?；;])|(?<=\.)(?=\s)|(?<=\n)")
_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\uf900-\ufaff]")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")
_HEADING_RE = re.compile(r"^(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")


@dataclass(frozen=True, slots=True)
class TextChunk:
    index: int
    content: str
    section: str = ""


def _is_cjk(char: str) -> bool:
    return bool(_CJK_RE.match(char))


def _join(left: str, right: str) -> str:
    """Join two fragments without inserting spaces between CJK characters."""

    if not left:
        return right
    if not right:
        return left
    if _is_cjk(left[-1]) or _is_cjk(right[0]):
        return left + right
    return f"{left} {right}"


def _normalize(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").replace("\u3000", " ")
    lines = [_MULTI_SPACE_RE.sub(" ", line).strip() for line in text.split("\n")]
    return _MULTI_NEWLINE_RE.sub("\n\n", "\n".join(lines)).strip()


def _sentence_atoms(text: str) -> list[str]:
    atoms: list[str] = []
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if not paragraph:
            continue
        paragraph = paragraph.replace("\n", " ")
        for sentence in _SENTENCE_BOUNDARY.split(paragraph):
            sentence = sentence.strip()
            if sentence:
                atoms.append(sentence)
    return atoms


def _split_sections(text: str) -> list[tuple[str, str]]:
    """Split Markdown-like text into ``(section_path, body)`` pairs."""

    sections: list[tuple[str, str]] = []
    stack: list[tuple[int, str]] = []
    body: list[str] = []

    def flush() -> None:
        nonlocal body
        section_body = "\n".join(body).strip()
        if section_body:
            sections.append((" > ".join(item[1] for item in stack), section_body))
        body = []

    for line in text.split("\n"):
        match = _HEADING_RE.match(line.strip())
        if match:
            flush()
            level = len(match.group(1))
            heading = match.group(2).strip()
            while stack and stack[-1][0] >= level:
                stack.pop()
            stack.append((level, heading))
        else:
            body.append(line)
    flush()
    return sections


class TextChunker:
    """Split text into overlapping chunks bounded by ``chunk_size`` characters."""

    def __init__(self, chunk_size: int = 800, chunk_overlap: int = 120) -> None:
        if chunk_size <= 0:
            raise ValueError("chunk_size must be positive")
        if chunk_overlap < 0 or chunk_overlap >= chunk_size:
            raise ValueError("chunk_overlap must satisfy 0 <= chunk_overlap < chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

    def split(self, text: str) -> list[TextChunk]:
        normalized = _normalize(text)
        if not normalized:
            return []

        chunks: list[TextChunk] = []
        for section, body in _split_sections(normalized):
            for content in self._split_plain(body):
                chunks.append(
                    TextChunk(index=len(chunks), content=content, section=section)
                )
        return chunks

    def _split_plain(self, normalized: str) -> list[str]:
        contents: list[str] = []
        current = ""
        for atom in _sentence_atoms(normalized):
            if len(atom) > self.chunk_size:
                if current:
                    contents.append(current)
                    current = ""
                contents.extend(self._hard_split(atom))
                continue

            candidate = _join(current, atom)
            if len(candidate) <= self.chunk_size:
                current = candidate
                continue

            if current:
                contents.append(current)
                current = self._with_overlap(current, atom)
            else:
                current = atom

        if current:
            contents.append(current)
        return contents

    def _hard_split(self, atom: str) -> list[str]:
        step = self.chunk_size - self.chunk_overlap
        pieces: list[str] = []
        for start in range(0, len(atom), step):
            piece = atom[start : start + self.chunk_size].strip()
            if piece:
                pieces.append(piece)
            if start + self.chunk_size >= len(atom):
                break
        return pieces

    def _with_overlap(self, previous: str, atom: str) -> str:
        if self.chunk_overlap == 0:
            return atom
        allowed = self.chunk_size - len(atom) - 1
        if allowed <= 0:
            return atom
        overlap = previous[-min(self.chunk_overlap, allowed) :].strip()
        return _join(overlap, atom)