from pathlib import Path

import yaml

from app.models import Chunk


def parse_frontmatter(text: str) -> tuple[dict, str]:
    if not text.startswith("---"):
        return {}, text
    parts = text.split("---", 2)
    if len(parts) < 3:
        return {}, text
    metadata = yaml.safe_load(parts[1]) or {}
    if not isinstance(metadata, dict):
        metadata = {}
    return metadata, parts[2].lstrip("\n")


def split_sections(body: str) -> list[tuple[str, str]]:
    sections: list[tuple[str, str]] = []
    current_top: str | None = None
    current_sub: str | None = None
    buffer: list[str] = []

    def flush() -> None:
        nonlocal buffer
        content = "\n".join(buffer).strip()
        if not content:
            buffer = []
            return
        if current_sub:
            label = f"{current_top} > {current_sub}" if current_top else current_sub
        else:
            label = current_top or "概述"
        sections.append((label, content))
        buffer = []

    for line in body.splitlines():
        if line.startswith("## "):
            flush()
            current_top = line[3:].strip()
            current_sub = None
        elif line.startswith("### "):
            flush()
            current_sub = line[4:].strip()
        elif line.startswith("# "):
            # The H1 title is carried in front matter / chunk metadata.
            continue
        else:
            buffer.append(line)

    flush()
    if not sections and body.strip():
        sections.append(("正文", body.strip()))
    return sections


def split_text(text: str, max_chars: int = 600, overlap_chars: int = 80) -> list[str]:
    text = text.strip()
    if not text:
        return []
    if len(text) <= max_chars:
        return [text]

    pieces: list[str] = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            candidates = [
                text.rfind("\n", start, end),
                text.rfind("。", start, end),
                text.rfind("；", start, end),
                text.rfind("，", start, end),
            ]
            last_break = max(candidates)
            if last_break > start + max_chars // 2:
                end = last_break + 1
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap_chars, start + 1)
    return pieces


def chunk_document(
    doc_id: str,
    title: str,
    metadata: dict,
    body: str,
    max_chars: int = 600,
    overlap_chars: int = 80,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    index = 0
    for section, content in split_sections(body):
        for piece in split_text(content, max_chars=max_chars, overlap_chars=overlap_chars):
            chunks.append(
                Chunk(
                    chunk_id=f"{doc_id}::c{index:04d}",
                    doc_id=doc_id,
                    title=title,
                    section=section,
                    text=f"{section}\n{piece}",
                    effective_date=str(metadata.get("effective_date"))
                    if metadata.get("effective_date") is not None
                    else None,
                    audience=str(metadata.get("audience") or "customer"),
                    source_url=str(metadata.get("source_url"))
                    if metadata.get("source_url") is not None
                    else None,
                )
            )
            index += 1
    return chunks


def load_chunks(
    docs_dir: Path,
    max_chars: int = 600,
    overlap_chars: int = 80,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for path in sorted(Path(docs_dir).glob("*.md")):
        text = path.read_text(encoding="utf-8")
        metadata, body = parse_frontmatter(text)
        doc_id = str(metadata.get("doc_id") or path.stem)
        title = str(metadata.get("title") or doc_id)
        chunks.extend(
            chunk_document(
                doc_id=doc_id,
                title=title,
                metadata=metadata,
                body=body,
                max_chars=max_chars,
                overlap_chars=overlap_chars,
            )
        )
    return chunks
