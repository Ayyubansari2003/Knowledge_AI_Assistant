import logging
import math
import os
from hashlib import sha256
from pathlib import Path
from time import perf_counter

import httpx
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from ollama import ResponseError

logger = logging.getLogger(__name__)

load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
VECTOR_DIR = Path(os.getenv("VECTOR_DIR", "vector_db"))
COLLECTION = os.getenv("CHROMA_COLLECTION", "knowledge_base")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
EMBEDDING_TIMEOUT_SECONDS = float(
    os.getenv("OLLAMA_EMBEDDING_TIMEOUT_SECONDS", "45")
)

if not math.isfinite(EMBEDDING_TIMEOUT_SECONDS) or EMBEDDING_TIMEOUT_SECONDS <= 0:
    raise ValueError("OLLAMA_EMBEDDING_TIMEOUT_SECONDS must be positive.")


def _chunk_ids(chunks: list[Document]) -> list[str]:
    page_chunk_counts: dict[tuple[str, str], int] = {}
    ids = []

    for chunk in chunks:
        source = str(chunk.metadata.get("source", ""))
        page = str(chunk.metadata.get("page", ""))
        page_key = (source, page)
        chunk_number = page_chunk_counts.get(page_key, 0)
        page_chunk_counts[page_key] = chunk_number + 1
        identity = f"{source}\0{page}\0{chunk_number}"
        ids.append(sha256(identity.encode("utf-8")).hexdigest())

    return ids


def main():
    started = perf_counter()
    if not DATA_DIR.exists():
        raise FileNotFoundError(
            f"PDF folder not found: {DATA_DIR.resolve()}"
        )

    pdf_files = list(DATA_DIR.rglob("*.pdf"))

    if not pdf_files:
        raise RuntimeError(
            f"No PDF files found inside {DATA_DIR.resolve()}"
        )

    logger.info("Found %d PDF files in %s.", len(pdf_files), DATA_DIR.resolve())

    extraction_started = perf_counter()
    logger.info("Extracting PDF pages.")
    loader = PyPDFDirectoryLoader(
        str(DATA_DIR),
        recursive=True
    )
    pages = loader.load()

    loaded_files = {
        Path(page.metadata["source"]).resolve()
        for page in pages
        if page.metadata.get("source")
    }
    files_without_pages = [
        pdf_file for pdf_file in pdf_files if pdf_file.resolve() not in loaded_files
    ]
    if files_without_pages:
        filenames = ", ".join(pdf_file.name for pdf_file in files_without_pages)
        raise RuntimeError(f"No pages were extracted from: {filenames}")

    pages = [
        page for page in pages
        if page.page_content.strip()
    ]

    if not pages:
        raise RuntimeError(
            "No selectable text was extracted. "
            "These PDFs may be scanned; OCR is needed."
        )

    pages_without_metadata = [
        page
        for page in pages
        if not page.metadata.get("source")
        or not isinstance(page.metadata.get("page"), int)
    ]
    if pages_without_metadata:
        raise RuntimeError("Extracted PDF pages are missing source or page metadata.")

    logger.info(
        "Extracted %d text-bearing pages from %d PDFs in %.2f seconds.",
        len(pages),
        len(loaded_files),
        perf_counter() - extraction_started,
    )

    logger.info("Splitting pages into text chunks.")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(pages)

    if not chunks:
        raise RuntimeError("No text chunks were created.")

    logger.info("Created %d chunks.", len(chunks))

    logger.info(
        "Embedding chunks with %s (timeout %.1f seconds).",
        EMBEDDING_MODEL,
        EMBEDDING_TIMEOUT_SECONDS,
    )
    embeddings = OllamaEmbeddings(
        model=EMBEDDING_MODEL,
        base_url=OLLAMA_BASE_URL,
        client_kwargs={"timeout": EMBEDDING_TIMEOUT_SECONDS},
    )

    VECTOR_DIR.mkdir(parents=True, exist_ok=True)
    vector_store = Chroma(
        embedding_function=embeddings,
        collection_name=COLLECTION,
        persist_directory=str(VECTOR_DIR)
    )

    indexing_started = perf_counter()
    try:
        vector_store.add_documents(documents=chunks, ids=_chunk_ids(chunks))
    except httpx.TimeoutException as error:
        logger.exception("Ollama timed out while embedding PDF chunks.")
        raise RuntimeError(
            "Ollama timed out while embedding PDF chunks. "
            "Check the embedding model and retry."
        ) from error
    except httpx.HTTPError as error:
        logger.exception("Could not reach Ollama while embedding PDF chunks.")
        raise RuntimeError(
            "Could not reach Ollama while embedding PDF chunks."
        ) from error
    except ResponseError as error:
        logger.exception("Ollama returned an error while embedding PDF chunks.")
        raise RuntimeError(
            f"Ollama could not embed the PDF chunks: {error.error}"
        ) from error

    logger.info(
        "Indexed %d chunks in %.2f seconds; total ingestion time %.2f seconds. "
        "Vector database: %s",
        len(chunks),
        perf_counter() - indexing_started,
        perf_counter() - started,
        VECTOR_DIR.resolve(),
    )


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    main()