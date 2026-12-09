import logging
from time import perf_counter
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from chatbot.rag import ask_question

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

app = FastAPI(title="Chatbot API")


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1)


class DocumentSource(BaseModel):
    filename: str
    page: Optional[int] = None


class ChatResponse(BaseModel):
    answer: str
    sources: list[DocumentSource]


@app.get("/")
def root():
    return {"message": "Knowledge AI Assistant API is running"}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    question = request.question.strip()
    if not question:
        raise HTTPException(
            status_code=422,
            detail="Question must not be empty.",
        )

    started = perf_counter()
    logger.info("Received /chat request (question_chars=%d)", len(question))

    try:
        result = ask_question(question)
    except RuntimeError as error:
        logger.exception("RAG request failed after %.2f seconds.", perf_counter() - started)
        raise HTTPException(status_code=503, detail=str(error)) from error

    logger.info(
        "Completed /chat request in %.2f seconds (sources=%d, answer_chars=%d).",
        perf_counter() - started,
        len(result["sources"]),
        len(result["answer"]),
    )
    return result