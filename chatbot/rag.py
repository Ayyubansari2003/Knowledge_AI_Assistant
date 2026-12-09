import logging
import math
import os
from pathlib import Path
from time import perf_counter
from typing import Optional, TypedDict

import httpx
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from ollama import ResponseError

logger = logging.getLogger(__name__)

load_dotenv()

VECTOR_DIR = Path(os.getenv("VECTOR_DIR", "vector_db"))
COLLECTION = os.getenv("CHROMA_COLLECTION", "knowledge_base")
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "nomic-embed-text")
CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen2.5:3b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
TOP_K = int(os.getenv("TOP_K", "4"))
EMBEDDING_TIMEOUT_SECONDS = float(
    os.getenv("OLLAMA_EMBEDDING_TIMEOUT_SECONDS", "45")
)
CHAT_TIMEOUT_SECONDS = float(os.getenv("OLLAMA_CHAT_TIMEOUT_SECONDS", "120"))

if TOP_K < 1:
    raise ValueError("TOP_K must be a positive integer.")

if not math.isfinite(EMBEDDING_TIMEOUT_SECONDS) or EMBEDDING_TIMEOUT_SECONDS <= 0:
    raise ValueError("OLLAMA_EMBEDDING_TIMEOUT_SECONDS must be positive.")

if not math.isfinite(CHAT_TIMEOUT_SECONDS) or CHAT_TIMEOUT_SECONDS <= 0:
    raise ValueError("OLLAMA_CHAT_TIMEOUT_SECONDS must be positive.")


class Source(TypedDict):
    filename: str
    page: Optional[int]


class Answer(TypedDict):
    answer: str
    sources: list[Source]


def ask_question(question: str) -> Answer:
    question = question.strip()
    if not question:
        raise ValueError("Question must not be empty.")

    request_started = perf_counter()
    retrieval_started = perf_counter()
    logger.info("Starting RAG request (question_chars=%d)", len(question))

    try:
        embeddings = OllamaEmbeddings(
            model=EMBEDDING_MODEL,
            base_url=OLLAMA_BASE_URL,
            client_kwargs={"timeout": EMBEDDING_TIMEOUT_SECONDS},
        )
        vector_store = Chroma(
            embedding_function=embeddings,
            collection_name=COLLECTION,
            persist_directory=str(VECTOR_DIR),
        )
        documents = vector_store.similarity_search(question, k=TOP_K)
    except httpx.TimeoutException as error:
        logger.exception("Ollama timed out during document retrieval.")
        raise RuntimeError(
            "Ollama timed out while searching the documents. "
            "Check the embedding model and try again."
        ) from error
    except httpx.HTTPError as error:
        logger.exception("Ollama request failed during document retrieval.")
        raise RuntimeError(
            "Could not reach Ollama while searching the documents. "
            "Check that Ollama is running."
        ) from error
    except ResponseError as error:
        logger.exception("Ollama returned an error during document retrieval.")
        raise RuntimeError(f"Ollama could not process the request: {error.error}") from error

    logger.info(
        "Retrieved %d documents from collection %s in %.2f seconds.",
        len(documents),
        COLLECTION,
        perf_counter() - retrieval_started,
    )

    if not documents:
        logger.warning("No documents matched the submitted question.")
        return {
            "answer": "I couldn't find relevant information in the indexed documents.",
            "sources": [],
        }

    source_list: list[Source] = []
    seen_sources: set[tuple[str, Optional[int]]] = set()
    context_parts = []
    for document in documents:
        source_path = document.metadata.get("source")
        filename = Path(str(source_path)).name if source_path else "Unknown PDF"
        page_index = document.metadata.get("page")
        page = page_index + 1 if isinstance(page_index, int) else None
        source_key = (filename, page)
        if source_key not in seen_sources:
            source_list.append({"filename": filename, "page": page})
            seen_sources.add(source_key)

        page_label = f", page {page}" if page is not None else ""
        context_parts.append(
            f"Source: {filename}{page_label}\n{document.page_content}"
        )

    context = "\n\n".join(context_parts)
    prompt = (
        "Answer the question using only the context below. "
        "If the context does not contain the answer, say that you don't know.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}"
    )

    generation_started = perf_counter()
    logger.info("Generating answer with Ollama model %s.", CHAT_MODEL)
    try:
        response = ChatOllama(
            model=CHAT_MODEL,
            base_url=OLLAMA_BASE_URL,
            client_kwargs={"timeout": CHAT_TIMEOUT_SECONDS},
        ).invoke(prompt)
    except httpx.TimeoutException as error:
        logger.exception("Ollama timed out during answer generation.")
        raise RuntimeError(
            f"Ollama timed out while generating an answer after "
            f"{CHAT_TIMEOUT_SECONDS:g} seconds."
        ) from error
    except httpx.HTTPError as error:
        logger.exception("Ollama request failed during answer generation.")
        raise RuntimeError(
            "Could not reach Ollama while generating an answer. "
            "Check that Ollama is running."
        ) from error
    except ResponseError as error:
        logger.exception("Ollama returned an error during answer generation.")
        raise RuntimeError(f"Ollama could not generate an answer: {error.error}") from error

    if not isinstance(response.content, str) or not response.content.strip():
        logger.error("Ollama returned an empty or unsupported answer.")
        raise RuntimeError("Ollama returned an empty or unsupported answer.")

    logger.info(
        "Generated answer with %d sources in %.2f seconds; total RAG time %.2f seconds.",
        len(source_list),
        perf_counter() - generation_started,
        perf_counter() - request_started,
    )
    return {"answer": response.content.strip(), "sources": source_list}