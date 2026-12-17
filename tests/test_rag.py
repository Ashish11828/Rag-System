"""Unit, UI, and integration tests for the Simple Document RAG application."""

from __future__ import annotations

import os
from typing import List

import pytest
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from rag import (
    answer_question,
    build_vectorstore,
    create_embeddings,
    create_llm,
    format_context,
    index_pdf_bytes,
    load_and_split_pdf_bytes,
)


def make_pdf_bytes(pages: List[str]) -> bytes:
    """Build a minimal, standards-compliant PDF with one text block per page."""
    objects: List[bytes] = []

    def add_obj(body: bytes) -> int:
        objects.append(body)
        return len(objects)

    # Reserve IDs: 1 = Catalog, 2 = Pages, 3 = Font
    catalog_id = add_obj(b"")
    pages_id = add_obj(b"")
    font_id = add_obj(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    page_ids: List[int] = []
    for text in pages:
        escaped = (
            text.replace("\\", "\\\\")
            .replace("(", "\\(")
            .replace(")", "\\)")
        )
        lines = escaped.splitlines() or [""]
        commands = ["BT", "/F1 12 Tf", "72 720 Td", "14 TL"]
        for idx, line in enumerate(lines):
            if idx == 0:
                commands.append(f"({line}) Tj")
            else:
                commands.append(f"T* ({line}) Tj")
        commands.append("ET")
        stream_data = "\n".join(commands).encode("latin-1")
        content_id = add_obj(
            b"<< /Length "
            + str(len(stream_data)).encode("ascii")
            + b" >>\nstream\n"
            + stream_data
            + b"\nendstream"
        )
        page_id = add_obj(
            f"<< /Type /Page /Parent {pages_id} 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> "
            f"/Contents {content_id} 0 R >>".encode("ascii")
        )
        page_ids.append(page_id)

    kids = " ".join(f"{pid} 0 R" for pid in page_ids)
    objects[pages_id - 1] = (
        f"<< /Type /Pages /Kids [{kids}] /Count {len(page_ids)} >>".encode("ascii")
    )
    objects[catalog_id - 1] = (
        f"<< /Type /Catalog /Pages {pages_id} 0 R >>".encode("ascii")
    )

    out = bytearray(b"%PDF-1.4\n")
    offsets = [0]
    for obj_num, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out.extend(f"{obj_num} 0 obj\n".encode("ascii"))
        out.extend(body)
        out.extend(b"\nendobj\n")

    xref_pos = len(out)
    out.extend(f"xref\n0 {len(objects) + 1}\n".encode("ascii"))
    out.extend(b"0000000000 65535 f \n")
    for offset in offsets[1:]:
        out.extend(f"{offset:010d} 00000 n \n".encode("ascii"))

    out.extend(
        f"trailer\n<< /Size {len(objects) + 1} /Root {catalog_id} 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n".encode("ascii")
    )
    return bytes(out)


class KeywordBagEmbeddings(Embeddings):
    """Lightweight deterministic embeddings for offline unit tests."""

    VOCAB = ("apollo", "mars", "budget", "python", "chroma", "groq", "coffee", "revenue")

    def _encode(self, text: str) -> List[float]:
        lowered = text.lower()
        vec = [float(lowered.count(term)) for term in self.VOCAB]
        if all(v == 0.0 for v in vec):
            vec[0] = 0.01
        return vec

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> List[float]:
        return self._encode(text)


# ---------------------------------------------------------------------------
# Unit tests
# ---------------------------------------------------------------------------


def test_load_and_split_pdf_bytes_extracts_pages_and_chunks():
    pdf = make_pdf_bytes(
        [
            "Project Apollo launched in 1969 with a budget of 25 billion dollars.",
            "The Chroma vector database stores dense embeddings for fast retrieval.",
        ]
    )
    chunks, page_count = load_and_split_pdf_bytes(pdf, chunk_size=200, chunk_overlap=20)
    assert page_count == 2
    assert len(chunks) == 2
    assert "Apollo" in chunks[0].page_content
    assert chunks[0].metadata["page"] == 0
    assert "Chroma" in chunks[1].page_content
    assert chunks[1].metadata["page"] == 1


def test_load_and_split_pdf_bytes_rejects_empty_bytes():
    with pytest.raises(ValueError, match="empty"):
        load_and_split_pdf_bytes(b"")


def test_load_and_split_pdf_bytes_rejects_blank_pdf():
    blank_pdf = make_pdf_bytes(["   "])
    with pytest.raises(ValueError, match="No extractable text"):
        load_and_split_pdf_bytes(blank_pdf)


def test_format_context_uses_one_indexed_page_citations():
    docs = [
        Document(page_content="First page text.", metadata={"page": 0}),
        Document(page_content="Third page text.", metadata={"page": 2}),
    ]
    context = format_context(docs)
    assert "[Page 1] First page text." in context
    assert "[Page 3] Third page text." in context
    assert "---" in context


def test_create_llm_rejects_empty_api_key():
    with pytest.raises(ValueError, match="API key"):
        create_llm("")


def test_build_vectorstore_isolates_collections():
    embeddings = KeywordBagEmbeddings()
    vs1, name1 = build_vectorstore(
        [Document(page_content="Apollo mission budget details.", metadata={"page": 0})],
        embeddings,
    )
    vs2, name2 = build_vectorstore(
        [Document(page_content="Mars rover python software.", metadata={"page": 0})],
        embeddings,
    )

    assert name1 != name2
    hits1 = vs1.as_retriever(search_kwargs={"k": 2}).invoke("Apollo budget")
    hits2 = vs2.as_retriever(search_kwargs={"k": 2}).invoke("Mars python")

    assert all("Apollo" in h.page_content for h in hits1)
    assert all("Mars" in h.page_content for h in hits2)


def test_answer_question_retrieves_and_invokes_llm():
    pdf = make_pdf_bytes(
        [
            "Quarterly revenue grew by 42 percent due to Python tooling adoption.",
            "Office coffee machines are serviced every Friday morning.",
        ]
    )
    indexed = index_pdf_bytes(pdf, embeddings=KeywordBagEmbeddings())
    captured = {}

    def fake_llm(prompt_value):
        captured["prompt"] = prompt_value.to_string()
        return AIMessage(content="Revenue grew by 42 percent [Page 1].")

    result = answer_question(
        vectorstore=indexed.vectorstore,
        question="What drove revenue growth?",
        llm=RunnableLambda(fake_llm),
        top_k=1,
    )

    assert "42 percent" in result.answer
    assert "[Page 1]" in captured["prompt"]
    assert len(result.sources) == 1
    assert "revenue" in result.sources[0].page_content.lower()


def test_answer_question_rejects_blank_question():
    pdf = make_pdf_bytes(["Some document text about Python."])
    indexed = index_pdf_bytes(pdf, embeddings=KeywordBagEmbeddings())
    fake_llm = RunnableLambda(lambda _: AIMessage(content="unused"))
    with pytest.raises(ValueError, match="empty"):
        answer_question(indexed.vectorstore, "   ", fake_llm)


def test_streamlit_app_renders_and_warns_without_pdf():
    from pathlib import Path
    from streamlit.testing.v1 import AppTest

    app_path = Path(__file__).resolve().parent.parent / "app.py"
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception
    assert any("Simple Document RAG" in t.value for t in at.title)

    # Clear API key and ask a question -> error message
    at.sidebar.text_input[0].set_value("")
    at.chat_input[0].set_value("Hello?").run()
    assert not at.exception
    assert any("Groq API key" in e.value for e in at.error)

    # Set an API key and submit a question before uploading a PDF -> warning
    at.sidebar.text_input[0].set_value("test-key-placeholder")
    at.chat_input[0].set_value("What is in this document?").run()
    assert not at.exception
    assert any("upload a PDF first" in w.value for w in at.warning)


# ---------------------------------------------------------------------------
# Integration tests (real embeddings & optional live Groq API)
# ---------------------------------------------------------------------------


def test_real_huggingface_embeddings_and_chroma_retrieval():
    pdf = make_pdf_bytes(
        [
            "The Aurora spacecraft orbits Jupiter and measures magnetic fields using fluxgate sensors.",
            "The company cafeteria serves vegetarian pasta on Tuesdays and sushi on Thursdays.",
            "Employee travel expenses must be submitted within 14 days with itemized receipts.",
        ]
    )
    embeddings = create_embeddings()
    indexed = index_pdf_bytes(pdf, embeddings=embeddings)

    assert indexed.page_count == 3
    assert indexed.chunk_count >= 3

    hits = indexed.vectorstore.as_retriever(search_kwargs={"k": 1}).invoke(
        "Which planet does the Aurora spacecraft orbit?"
    )
    assert len(hits) == 1
    assert "Jupiter" in hits[0].page_content
    assert hits[0].metadata["page"] == 0


@pytest.mark.skipif(
    not os.getenv("GROQ_API_KEY"),
    reason="GROQ_API_KEY not set in environment",
)
def test_live_groq_rag_end_to_end():
    pdf = make_pdf_bytes(
        [
            "Helios Research Lab was founded in 2024 in Bengaluru by Dr. Meera Nair.",
            "The lab focuses exclusively on solid-state sodium-ion battery electrolytes.",
        ]
    )
    embeddings = create_embeddings()
    indexed = index_pdf_bytes(pdf, embeddings=embeddings)
    llm = create_llm(api_key=os.environ["GROQ_API_KEY"])

    grounded = answer_question(
        vectorstore=indexed.vectorstore,
        question="Who founded Helios Research Lab and in which city?",
        llm=llm,
        top_k=2,
    )
    import re

    normalized = re.sub(r"\s+", " ", grounded.answer)
    assert "Meera Nair" in normalized
    assert "Bengaluru" in normalized
    assert "[Page 1]" in normalized

    out_of_scope = answer_question(
        vectorstore=indexed.vectorstore,
        question="What was the lab's stock price on the NYSE in 2025?",
        llm=llm,
        top_k=2,
    )
    assert "not have enough information" in out_of_scope.answer.lower()
