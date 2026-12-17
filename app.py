"""Streamlit web interface for the Simple Document RAG application."""

from __future__ import annotations

import hashlib
import os

import streamlit as st
from dotenv import load_dotenv

from rag import (
    AVAILABLE_MODELS,
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DEFAULT_LLM_MODEL,
    DEFAULT_TOP_K,
    answer_question,
    create_embeddings,
    create_llm,
    index_pdf_bytes,
)

load_dotenv()

MODEL_OPTIONS = (
    AVAILABLE_MODELS
    if DEFAULT_LLM_MODEL in AVAILABLE_MODELS
    else [DEFAULT_LLM_MODEL, *AVAILABLE_MODELS]
)

st.set_page_config(page_title="Simple Document RAG", page_icon="📄", layout="centered")
st.title("📄 Simple Document RAG")
st.caption("Upload a PDF and ask grounded questions powered by local embeddings, ChromaDB, and Groq.")


@st.cache_resource
def get_embeddings():
    """Cache the local sentence-transformer model across Streamlit reruns."""
    return create_embeddings()


def _reset_index_state() -> None:
    """Clear indexed document state and chat history."""
    for key in ("indexed_doc", "indexed_file_hash", "indexed_file_name", "messages"):
        st.session_state.pop(key, None)


# Sidebar configuration
with st.sidebar:
    st.header("Configuration")
    api_key = st.text_input(
        "Groq API Key",
        type="password",
        value=os.getenv("GROQ_API_KEY", ""),
        help="Get a free API key from https://console.groq.com/keys",
    )
    model_name = st.selectbox(
        "Groq Model",
        options=MODEL_OPTIONS,
        index=MODEL_OPTIONS.index(DEFAULT_LLM_MODEL),
    )
    top_k = st.slider(
        "Retrieved Chunks (k)",
        min_value=1,
        max_value=8,
        value=DEFAULT_TOP_K,
        help="Number of top matching chunks sent to the LLM as context.",
    )

    st.divider()
    uploaded_file = st.file_uploader("Upload a PDF", type=["pdf"])

    if st.session_state.get("messages"):
        if st.button("Clear chat history", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

# Handle document indexing or removal
if uploaded_file is None:
    if "indexed_doc" in st.session_state:
        _reset_index_state()
else:
    pdf_bytes = uploaded_file.getvalue()
    file_hash = hashlib.sha256(pdf_bytes).hexdigest()

    if st.session_state.get("indexed_file_hash") != file_hash:
        with st.spinner(f"Indexing {uploaded_file.name}..."):
            try:
                indexed = index_pdf_bytes(
                    pdf_bytes=pdf_bytes,
                    embeddings=get_embeddings(),
                    chunk_size=DEFAULT_CHUNK_SIZE,
                    chunk_overlap=DEFAULT_CHUNK_OVERLAP,
                )
            except ValueError as exc:
                _reset_index_state()
                st.sidebar.error(str(exc))
            except Exception as exc:
                _reset_index_state()
                st.sidebar.error(f"Failed to index PDF: {exc}")
            else:
                st.session_state.indexed_doc = indexed
                st.session_state.indexed_file_hash = file_hash
                st.session_state.indexed_file_name = uploaded_file.name
                st.session_state.messages = []

    if "indexed_doc" in st.session_state:
        indexed_doc = st.session_state.indexed_doc
        st.sidebar.success(
            f"Indexed **{st.session_state.indexed_file_name}** "
            f"({indexed_doc.page_count} page(s), {indexed_doc.chunk_count} chunk(s))."
        )

# Initialize chat history
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render existing conversation
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])
        if msg["role"] == "assistant" and msg.get("sources"):
            with st.expander("View retrieved chunks"):
                for source in msg["sources"]:
                    st.caption(f"Page {source['page']}")
                    st.text(source["content"])

# Chat input & retrieval-augmented generation
question = st.chat_input("Ask a question about your PDF...")
if question:
    if not api_key:
        st.error("Please enter your Groq API key in the sidebar.")
    elif "indexed_doc" not in st.session_state:
        st.warning("Please upload a PDF first.")
    else:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching document and generating answer..."):
                try:
                    llm = create_llm(api_key=api_key, model=model_name, temperature=0.0)
                    result = answer_question(
                        vectorstore=st.session_state.indexed_doc.vectorstore,
                        question=question,
                        llm=llm,
                        top_k=top_k,
                    )
                except Exception as exc:
                    st.error(f"Error generating answer: {exc}")
                else:
                    st.write(result.answer)
                    serialized_sources = [
                        {
                            "page": int(doc.metadata.get("page", 0)) + 1,
                            "content": doc.page_content,
                        }
                        for doc in result.sources
                    ]
                    with st.expander("View retrieved chunks"):
                        for source in serialized_sources:
                            st.caption(f"Page {source['page']}")
                            st.text(source["content"])

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": result.answer,
                            "sources": serialized_sources,
                        }
                    )
