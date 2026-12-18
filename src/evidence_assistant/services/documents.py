from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from evidence_assistant.settings import get_settings

SUPPORTED_SUFFIXES = {".pdf", ".txt", ".md"}


def extract_pages(path: str) -> list[tuple[int | None, str]]:
    file_path = Path(path)
    if file_path.suffix.lower() not in SUPPORTED_SUFFIXES:
        raise ValueError("Supported file types are PDF, TXT, and Markdown.")
    if file_path.suffix.lower() == ".pdf":
        import fitz

        with fitz.open(file_path) as pdf:
            return [(index + 1, page.get_text("text")) for index, page in enumerate(pdf)]
    return [(None, file_path.read_text(encoding="utf-8", errors="replace"))]


def split_pages(pages: list[tuple[int | None, str]]) -> list[tuple[int | None, str]]:
    settings = get_settings()
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        add_start_index=True,
        strip_whitespace=True,
    )
    chunks: list[tuple[int | None, str]] = []
    for page_number, content in pages:
        for piece in splitter.split_text(content):
            if piece:
                chunks.append((page_number, piece))
    return chunks
