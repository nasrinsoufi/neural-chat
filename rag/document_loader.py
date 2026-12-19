from pathlib import Path

import pymupdf


SUPPORTED_EXTENSIONS = {".pdf", ".txt"}


def load_document_pages(file_path: str | Path) -> list[dict]:
    """Extract text while preserving page numbers."""

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(f"Unsupported file format: {extension}")

    pages = []

    if extension == ".txt":
        text = path.read_text(encoding="utf-8").strip()

        if text:
            pages.append({
                "page": 1,
                "text": text,
            })

    else:
        with pymupdf.open(path) as document:
            for page_number, page in enumerate(document, start=1):
                text = page.get_text().strip()

                if text:
                    pages.append({
                        "page": page_number,
                        "text": text,
                    })

    if not pages:
        raise ValueError("Document contains no extractable text.")

    return pages


def load_document(file_path: str | Path) -> str:
    """Extract all document text as a single string."""

    pages = load_document_pages(file_path)

    return "\n".join(page["text"] for page in pages)