import logging
import math
import os

import requests
import streamlit as st
from dotenv import load_dotenv

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

load_dotenv()

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")
API_REQUEST_TIMEOUT_SECONDS = float(
    os.getenv("API_REQUEST_TIMEOUT_SECONDS", "180")
)

if not math.isfinite(API_REQUEST_TIMEOUT_SECONDS) or API_REQUEST_TIMEOUT_SECONDS <= 0:
    raise ValueError("API_REQUEST_TIMEOUT_SECONDS must be positive.")

st.set_page_config(page_title="Knowledge AI Assistant", page_icon=":material/forum:")
st.title("Knowledge AI Assistant")
st.caption("Ask questions about the PDFs in your knowledge base.")

if "messages" not in st.session_state:
    st.session_state.messages = []


def request_answer(question: str) -> tuple[str, list[dict[str, object]]]:
    logger.info("Sending /chat request (question_chars=%d)", len(question))
    try:
        response = requests.post(
            f"{API_BASE_URL}/chat",
            json={"question": question},
            timeout=(5, API_REQUEST_TIMEOUT_SECONDS),
        )
    except requests.Timeout as error:
        logger.exception(
            "The backend request timed out after %.1f seconds.",
            API_REQUEST_TIMEOUT_SECONDS,
        )
        raise RuntimeError(
            "The backend took too long to respond. Check the FastAPI and Ollama logs, "
            "then try again."
        ) from error
    except requests.ConnectionError as error:
        logger.exception("Could not connect to the FastAPI backend.")
        raise RuntimeError(
            "Could not connect to the backend. Start it with "
            "`uvicorn api.main:app --reload`."
        ) from error
    except requests.RequestException as error:
        logger.exception("Could not send the question to the backend.")
        raise RuntimeError(f"Could not send the question to the backend: {error}") from error

    try:
        response.raise_for_status()
    except requests.HTTPError as error:
        try:
            error_body = response.json()
            detail = (
                error_body.get("detail", response.text)
                if isinstance(error_body, dict)
                else response.text
            )
        except ValueError:
            detail = response.text
        logger.warning(
            "Backend returned HTTP %d while answering a question.",
            response.status_code,
        )
        raise RuntimeError(
            f"The backend returned HTTP {response.status_code}: {detail}"
        ) from error

    try:
        result = response.json()
    except ValueError as error:
        logger.error("The backend returned a non-JSON response.")
        raise RuntimeError("The backend returned an invalid response.") from error

    if not isinstance(result, dict):
        logger.error("The backend response was not a JSON object.")
        raise RuntimeError("The backend returned an invalid response.")

    answer = result.get("answer")
    if not isinstance(answer, str) or not answer.strip():
        logger.error("The backend response did not contain a nonempty answer.")
        raise RuntimeError("The backend response did not contain an answer.")

    raw_sources = result.get("sources")
    if not isinstance(raw_sources, list):
        logger.error("The backend response did not contain a source list.")
        raise RuntimeError("The backend response did not contain valid sources.")

    sources: list[dict[str, object]] = []
    for source in raw_sources:
        if not isinstance(source, dict):
            logger.error("The backend returned a source with an invalid shape.")
            raise RuntimeError("The backend returned an invalid source.")
        filename = source.get("filename")
        page = source.get("page")
        if not isinstance(filename, str) or not filename:
            logger.error("The backend returned a source without a filename.")
            raise RuntimeError("The backend returned a source without a filename.")
        if page is not None and (
            not isinstance(page, int) or isinstance(page, bool)
        ):
            logger.error("The backend returned an invalid source page number.")
            raise RuntimeError("The backend returned an invalid source page number.")
        sources.append({"filename": filename, "page": page})

    logger.info("Received answer with %d source(s).", len(sources))
    return answer.strip(), sources


with st.sidebar:
    st.subheader("Backend")
    st.code(API_BASE_URL, language="text")
    st.caption("Start the API in a separate terminal:")
    st.code("uvicorn api.main:app --reload", language="bash")

    if st.button("Check backend", key="check_backend", width="stretch"):
        try:
            health_response = requests.get(
                f"{API_BASE_URL}/health",
                timeout=5,
            )
            health_response.raise_for_status()
            health = health_response.json()
            if isinstance(health, dict) and health.get("status") == "ok":
                st.success("Backend is connected.")
            else:
                st.error("Backend responded, but did not report a healthy status.")
        except requests.RequestException as error:
            st.error(f"Could not reach the backend: {error}")
        except ValueError as error:
            st.error(f"Backend returned an invalid health response: {error}")

    if st.button("Clear conversation", key="clear_conversation", width="stretch"):
        st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        if message.get("error"):
            st.error(message["content"])
        else:
            st.markdown(message["content"])
            if message.get("sources"):
                source_labels = [
                    f"{source['filename']} (page {source['page']})"
                    if source["page"] is not None
                    else str(source["filename"])
                    for source in message["sources"]
                ]
                st.text("Sources: " + "; ".join(source_labels))

if question := st.chat_input("Ask a question about your PDFs", key="chat_input"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching your PDFs and waiting for Ollama..."):
            try:
                answer, sources = request_answer(question)
            except RuntimeError as error:
                st.error(str(error))
                st.session_state.messages.append(
                    {"role": "assistant", "content": str(error), "error": True}
                )
            else:
                st.markdown(answer)
                if sources:
                    source_labels = [
                        f"{source['filename']} (page {source['page']})"
                        if source["page"] is not None
                        else str(source["filename"])
                        for source in sources
                    ]
                    st.text("Sources: " + "; ".join(source_labels))
                st.session_state.messages.append(
                    {
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    }
                )