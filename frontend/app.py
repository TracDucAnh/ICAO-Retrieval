"""
ICAO RAG Chatbot - Frontend (Streamlit)
========================================
Simple UI for interacting with `retriever_service.py` (FastAPI, running by
default at http://localhost:8000).

Run:
    pip install streamlit>=1.31 requests
    streamlit run app.py

2 pages:
    1) Q&A (casual_answer)  - free-form chat
    2) Quiz Flashcards (qa) - interactive multiple-choice study mode

Every response (except the raw LLM answer text) is shown together with a
"References" section built from ALL retrieved chunks (document, part,
chapter, section, page_start, page_end, score) returned by the backend's
`references` list. The References panel is COLLAPSED by default — it only
expands its details when the user clicks on it.

The backend returns the full answer text in one shot (it is not an SSE/token
stream). To still get the familiar Claude/ChatGPT/Gemini "typing" reveal, the
frontend replays that already-complete text in small, equal-sized character
chunks via `_stream_words` + `st.write_stream` (requires streamlit>=1.31).
This only happens for a brand-new message the instant it arrives; past
conversation history is always rendered instantly (no replaying the
animation on rerun).
"""

from __future__ import annotations

import time
from typing import Any, Dict, List, Optional

import requests
import streamlit as st

# --------------------------------------------------------------------------- #
# General configuration
# --------------------------------------------------------------------------- #

st.set_page_config(
    page_title="AVIA-DOC-RAG",
    layout="wide",
)

DEFAULT_BACKEND_URL = "http://localhost:8000"
REQUEST_TIMEOUT = 120  # seconds; LLM generation can be slow


# --------------------------------------------------------------------------- #
# Session state initialization
# --------------------------------------------------------------------------- #

def _init_state() -> None:
    defaults = {
        "backend_url": DEFAULT_BACKEND_URL,
        "top_k": 5,
        "casual_messages": [],  # list[{"role": "user"/"assistant", "content": str, "payload": dict}]
        "quiz_payload": None,   # dict returned by backend (task=qa)
        "quiz_topic": "",
        "quiz_selected": None,
        "quiz_submitted": False,
        "quiz_score": 0,
        "quiz_total": 0,
        "quiz_explanation_streamed": False,  # avoids re-playing the typing effect on every rerun
    }
    for key, val in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = val


_init_state()


# --------------------------------------------------------------------------- #
# Backend calls
# --------------------------------------------------------------------------- #

def call_backend(prompt: str, task: str, top_k: int) -> Dict[str, Any]:
    """Calls POST /query on retriever_service.py. Always returns a dict with an 'ok' key."""
    url = st.session_state.backend_url.rstrip("/") + "/query"
    try:
        resp = requests.post(
            url,
            json={"prompt": prompt, "task": task, "top_k": top_k},
            timeout=REQUEST_TIMEOUT,
        )
        resp.raise_for_status()
        data = resp.json()
        data["ok"] = True
        return data
    except requests.exceptions.ConnectionError:
        return {"ok": False, "error": f"Could not connect to the backend at {url}. "
                                       f"Make sure retriever_service.py is running."}
    except requests.exceptions.Timeout:
        return {"ok": False, "error": "Backend response timed out."}
    except requests.exceptions.HTTPError as exc:
        detail = ""
        try:
            detail = resp.json().get("detail", "")
        except Exception:
            pass
        return {"ok": False, "error": f"Backend error ({resp.status_code}): {detail or exc}"}
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "error": f"Unexpected error: {exc}"}


def check_health() -> Optional[Dict[str, Any]]:
    url = st.session_state.backend_url.rstrip("/") + "/health"
    try:
        resp = requests.get(url, timeout=10)
        resp.raise_for_status()
        return resp.json()
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# "Typing" effect helper
#
# The backend returns the ENTIRE answer text in one shot (no real token-level
# streaming from the LLM). To still get the familiar Claude/ChatGPT/Gemini-style
# reveal, we feed the already-complete text into a generator that yields it in
# small, EQUAL-SIZED character chunks with a tiny delay, and hand that
# generator to st.write_stream(), which renders each chunk as it arrives.
#
# Chunking by fixed-size characters (instead of whole words) is what actually
# makes this feel smooth: word-by-word reveal looks jumpy because word length
# varies a lot (a 10-letter word "pops in" all at once), whereas small equal
# chunks read like a steady, even typing cadence.
# --------------------------------------------------------------------------- #

def _stream_words(text: str, chunk_size: int = 3, delay: float = 0.05):
    """Yield `text` in small, fixed-size chunks with a short delay between
    them, purely for a smooth visual typing effect."""
    if not text:
        return
    for i in range(0, len(text), chunk_size):
        yield text[i : i + chunk_size]
        time.sleep(delay)


# --------------------------------------------------------------------------- #
# Shared component: "References" block
# --------------------------------------------------------------------------- #

def _reference_rows(ref: Dict[str, Any]) -> List[tuple]:
    fields = [
        ("document", "Document"),
        ("part", "Part"),
        ("chapter", "Chapter"),
        ("section", "Section"),
    ]
    rows = []
    for key, label in fields:
        value = ref.get(key)
        if value not in (None, "", []):
            rows.append((label, value))
    page_start = ref.get("page_start")
    page_end = ref.get("page_end")
    if page_start or page_end:
        rows.append(("Pages", f"{page_start or '?'} - {page_end or '?'}"))
    score = ref.get("reranked_score", ref.get("score"))
    if score is not None:
        try:
            rows.append(("Relevance score", f"{float(score):.3f}"))
        except (TypeError, ValueError):
            rows.append(("Relevance score", score))
    return rows


def render_references(payload: Dict[str, Any], key_prefix: str = "") -> None:
    """Always shows the source references below the LLM-generated content.

    Prefers the full `references` list (one entry per retrieved chunk, i.e.
    all top_k chunks used to build the answer). Falls back to the single
    top-hit fields for backward compatibility with older backend payloads.
    """
    references = payload.get("references") or []
    refined_query = payload.get("refined_query")

    with st.expander("References", expanded=False):
        if references:
            st.caption(f"{len(references)} source chunk(s) used to build this answer.")
            for i, ref in enumerate(references, 1):
                rows = _reference_rows(ref)
                header = f"Source {i}"
                if ref.get("document"):
                    header += f" - {ref.get('document')}"
                st.markdown(f"**{header}**")
                if rows:
                    for label, value in rows:
                        st.markdown(f"- **{label}:** {value}")
                snippet = ref.get("snippet")
                if snippet:
                    st.caption(snippet)
                if i < len(references):
                    st.markdown("---")
        else:
            # Backward-compatible single-source fallback.
            rows = _reference_rows(payload)
            if rows:
                for label, value in rows:
                    st.markdown(f"- **{label}:** {value}")
            else:
                st.caption("No specific source information found for this answer.")

        if refined_query:
            st.caption(f"Refined query: _{refined_query}_")


# --------------------------------------------------------------------------- #
# Sidebar
# --------------------------------------------------------------------------- #

with st.sidebar:
    # Logo at top of sidebar
    try:
        st.image("assets/VT.png", width=150)
    except Exception:
        st.warning("Logo not found at assets/VT.png")
    st.title("AVIA-DOC-RAG")
    st.divider()
    st.session_state.backend_url = st.text_input(
        "Backend URL", value=st.session_state.backend_url
    )
    st.session_state.top_k = st.slider("Number of chunks to retrieve (top_k)", 1, 10, st.session_state.top_k)

    if st.button("Check backend connection", use_container_width=True):
        health = check_health()
        if health is None:
            st.error("Could not connect to the backend.")
        elif health.get("llm_ready"):
            st.success(f"OK - LLM ready ({health.get('llm_model')})")
        else:
            st.warning(f"Backend is running but the LLM is not ready: {health.get('llm_error')}")

    st.divider()
    page = st.radio(
        "Select mode",
        options=["Q&A (Casual)", "Quiz Flashcards"],
        label_visibility="visible",
    )

    st.divider()
    if page.startswith("Q&A") and st.button("Clear conversation history", use_container_width=True):
        st.session_state.casual_messages = []
        st.rerun()
    if page.startswith("Quiz") and st.button("Reset flashcards & score", use_container_width=True):
        st.session_state.quiz_payload = None
        st.session_state.quiz_selected = None
        st.session_state.quiz_submitted = False
        st.session_state.quiz_score = 0
        st.session_state.quiz_total = 0
        st.session_state.quiz_explanation_streamed = False
        st.rerun()


# --------------------------------------------------------------------------- #
# Page 1: Free-form Q&A (casual_answer)
# --------------------------------------------------------------------------- #

def page_casual_answer() -> None:
    st.header("ICAO Documents Q&A")
    st.caption("Ask a free-form question. The RAG system will retrieve relevant ICAO documents and answer.")

    for msg in st.session_state.casual_messages:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
            if msg["role"] == "assistant" and msg.get("payload"):
                render_references(msg["payload"])

    user_input = st.chat_input("Type your question...")
    if user_input:
        st.session_state.casual_messages.append({"role": "user", "content": user_input, "payload": None})
        with st.chat_message("user"):
            st.markdown(user_input)

        with st.chat_message("assistant"):
            with st.spinner("Retrieving documents and generating an answer..."):
                result = call_backend(user_input, task="casual_answer", top_k=st.session_state.top_k)

            if not result.get("ok"):
                st.error(result.get("error"))
                st.session_state.casual_messages.append(
                    {"role": "assistant", "content": f"Error: {result.get('error')}", "payload": None}
                )
            else:
                answer = result.get("answer") or "Sorry, I could not find a suitable answer."
                # Typing effect: only for the message that was JUST generated.
                # Historical messages (the loop above) are rendered instantly
                # via st.markdown, so the effect never replays on rerun.
                st.write_stream(_stream_words(answer))
                render_references(result)
                st.session_state.casual_messages.append(
                    {"role": "assistant", "content": answer, "payload": result}
                )


# --------------------------------------------------------------------------- #
# Page 2: Quiz Flashcards (qa)
# --------------------------------------------------------------------------- #

def page_flashcard_quiz() -> None:
    st.header("ICAO Quiz Flashcards")
    st.caption("Enter a topic/question to review. The system will generate a multiple-choice question with an explanation.")

    col1, col2 = st.columns([3, 1])
    with col1:
        st.session_state.quiz_topic = st.text_input(
            "Topic / question for the flashcard",
            value=st.session_state.quiz_topic,
            placeholder="Example: Standard units of measurement in international civil aviation",
        )
    with col2:
        st.markdown("###")  # align baseline with the input
        generate_clicked = st.button("Generate new flashcard", use_container_width=True, type="primary")

    if st.session_state.quiz_total > 0:
        st.metric("Score", f"{st.session_state.quiz_score} / {st.session_state.quiz_total}")

    if generate_clicked:
        if not st.session_state.quiz_topic.strip():
            st.warning("Please enter a topic before generating a flashcard.")
        else:
            with st.spinner("Generating quiz question..."):
                result = call_backend(st.session_state.quiz_topic, task="qa", top_k=st.session_state.top_k)
            if not result.get("ok"):
                st.error(result.get("error"))
            else:
                st.session_state.quiz_payload = result
                st.session_state.quiz_selected = None
                st.session_state.quiz_submitted = False
                st.session_state.quiz_explanation_streamed = False
                st.rerun()

    payload = st.session_state.quiz_payload
    if not payload:
        st.info("No flashcard yet. Enter a topic and click **Generate new flashcard** to begin.")
        return

    st.divider()
    question = payload.get("question") or "(No question content)"
    options = payload.get("options") or []
    correct_answer = payload.get("correct_answer")
    explanation = payload.get("explanation")

    with st.container(border=True):
        st.subheader(question)

        if options:
            selected = st.radio(
                "Choose an answer:",
                options=options,
                index=None if st.session_state.quiz_selected not in options else options.index(st.session_state.quiz_selected),
                key=f"quiz_radio_{id(payload)}",
                disabled=st.session_state.quiz_submitted,
            )
            st.session_state.quiz_selected = selected
        else:
            st.warning("The backend did not return any answer options for this question.")
            selected = None

        submit_col, next_col = st.columns([1, 1])
        with submit_col:
            if st.button("Check answer", disabled=st.session_state.quiz_submitted or not selected, use_container_width=True):
                st.session_state.quiz_submitted = True
                st.session_state.quiz_total += 1
                if selected == correct_answer:
                    st.session_state.quiz_score += 1
                st.rerun()
        with next_col:
            if st.button("Next question", use_container_width=True):
                with st.spinner("Generating next flashcard..."):
                    result = call_backend(st.session_state.quiz_topic or question, task="qa", top_k=st.session_state.top_k)
                if result.get("ok"):
                    st.session_state.quiz_payload = result
                    st.session_state.quiz_selected = None
                    st.session_state.quiz_submitted = False
                    st.session_state.quiz_explanation_streamed = False
                    st.rerun()
                else:
                    st.error(result.get("error"))

        if st.session_state.quiz_submitted:
            if selected == correct_answer:
                st.success(f"Correct! The right answer is: **{correct_answer}**")
            else:
                st.error(f"Not quite. You chose: **{selected}** - Correct answer: **{correct_answer}**")
            if explanation:
                st.markdown("**Explanation:**")
                if not st.session_state.quiz_explanation_streamed:
                    # First time this explanation is shown: play the typing
                    # effect once, then mark it as streamed so later reruns
                    # (e.g. clicking other widgets) just render it instantly.
                    st.write_stream(_stream_words(explanation))
                    st.session_state.quiz_explanation_streamed = True
                else:
                    st.markdown(explanation)

    render_references(payload)


# --------------------------------------------------------------------------- #
# Header and Router
# --------------------------------------------------------------------------- #

st.markdown("# AVIA-DOC-RAG")
st.markdown("_Intelligent Document Retrieval & Analysis System_")
st.divider()

if page.startswith("Q&A"):
    page_casual_answer()
else:
    page_flashcard_quiz()