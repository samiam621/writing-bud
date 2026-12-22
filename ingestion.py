"""Turns an uploaded file into clean, overlapping text chunks. Text only, no Gemini."""

import os
import re

import config

CHUNK_SIZE = config.CHUNK_SIZE
CHUNK_OVERLAP = config.CHUNK_OVERLAP


def read_file(path: str) -> str:
    """Plain text from a file, picking the reader by extension."""
    ext = os.path.splitext(path)[1].lower()

    if ext in (".txt", ".md"):
        with open(path, "r", encoding="utf-8") as f:
            return f.read()

    elif ext == ".pdf":
        from pypdf import PdfReader
        reader = PdfReader(path)
        return "\n".join(page.extract_text() or "" for page in reader.pages)

    elif ext == ".docx":
        import docx
        document = docx.Document(path)
        return "\n".join(paragraph.text for paragraph in document.paragraphs)

    else:
        raise ValueError(f"Unsupported file type: {ext}. Try .txt, .md, .pdf, or .docx")


def clean_text(text: str) -> str:

    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    # Keep at most one blank line: that's a paragraph boundary.
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def chunk_text(text: str) -> list[str]:
    """~CHUNK_SIZE-char windows; neighbors share CHUNK_OVERLAP chars so style isn't cut mid-sentence."""
    if not text:
        return []

    chunks = []
    start = 0
    step = CHUNK_SIZE - CHUNK_OVERLAP

    # Overlap >= size would make step <= 0 and loop forever.
    if step <= 0:
        raise ValueError("CHUNK_OVERLAP must be smaller than CHUNK_SIZE")

    while start < len(text):
        end = start + CHUNK_SIZE
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += step

    return chunks


def ingest(path: str) -> list[str]:
    """read -> clean -> chunk. The one function other files call."""
    raw = read_file(path)
    cleaned = clean_text(raw)
    chunks = chunk_text(cleaned)
    return chunks


# Manual check: `python ingestion.py`. No AI needed.
if __name__ == "__main__":
    sample_path = "sample.txt"
    with open(sample_path, "w", encoding="utf-8") as f:
        f.write(
            "The morning light spilled across the quiet kitchen. "
            "I never trust a recipe that doesn't ask you to taste as you go. "
            "Good writing, like good cooking, is mostly about paying attention. " * 10
        )

    result = ingest(sample_path)
    print(f"Produced {len(result)} chunks.\n")
    for i, chunk in enumerate(result):
        print(f"--- chunk {i} ({len(chunk)} chars) ---")
        print(chunk[:120], "...\n")

    os.remove(sample_path)
