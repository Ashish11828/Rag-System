"""Core Retrieval-Augmented Generation (RAG) pipeline utilities."""

from __future__ import annotations

import io
import os
import uuid
from dataclasses import dataclass
from typing import Iterable, List, Sequence

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import ChatPromptTemplate
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
AVAILABLE_MODELS = [
    "openai/gpt-oss-120b",
    "openai/gpt-oss-20b",
    "qwen/qwen3.8-27b",
]
DEFAULT_LLM_MODEL = os.getenv("GROQ_MODEL", AVAILABLE_MODELS[0])
DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 120
DEFAULT_TOP_K = 4

RAG_PROMPT_TEMPLATE = (
    "Answer strictly using the context below. Cite page numbers like [Page X]. "
    "If the answer is not in the context, say 'I do not have enough information.'\n\n"
    "Context:\n{context}\n\nQuestion: {question}"
)


@dataclass
class IndexedDocument:
    """Container for an indexed PDF vector store and indexing metadata."""

    vectorstore: Chroma
    page_count: int
    chunk_count: int
    collection_name: str


@dataclass
class RAGAnswer:
    """Structured RAG response containing the generated answer and source chunks."""

    answer: str
    sources: List[Document]


def create_embeddings(model_name: str = DEFAULT_EMBEDDING_MODEL) -> HuggingFaceEmbeddings:
    """Create a local HuggingFace sentence-transformer embeddings model."""
    return HuggingFaceEmbeddings(model_name=model_name)


def load_and_split_pdf_bytes(
    pdf_bytes: bytes,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[List[Document], int]:
    """Load PDF bytes into pages and split them into overlapping text chunks.

    Raises:
        ValueError: If the PDF is empty or contains no extractable text.
    """
    if not pdf_bytes:
        raise ValueError("Uploaded PDF file is empty.")

    reader = PdfReader(io.BytesIO(pdf_bytes))
    docs: List[Document] = []
    for page_index, page in enumerate(reader.pages):
        text = (page.extract_text() or "").strip()
        if text:
            docs.append(Document(page_content=text, metadata={"page": page_index}))

    if not docs:
        raise ValueError(
            "No extractable text was found in the uploaded PDF. "
            "Scanned image-only PDFs require OCR before indexing."
        )

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    chunks = splitter.split_documents(docs)
    if not chunks:
        raise ValueError("Could not create any text chunks from the uploaded PDF.")

    return chunks, len(reader.pages)


def build_vectorstore(
    chunks: Sequence[Document],
    embeddings: Embeddings,
    collection_name: str | None = None,
) -> tuple[Chroma, str]:
    """Index document chunks into an isolated in-memory Chroma collection."""
    if not chunks:
        raise ValueError("Cannot build vector store from empty document chunks.")

    name = collection_name or f"rag_{uuid.uuid4().hex}"
    vectorstore = Chroma.from_documents(
        documents=list(chunks),
        embedding=embeddings,
        collection_name=name,
    )
    return vectorstore, name


def index_pdf_bytes(
    pdf_bytes: bytes,
    embeddings: Embeddings,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> IndexedDocument:
    """End-to-end helper to load, chunk, and index PDF bytes into Chroma."""
    chunks, page_count = load_and_split_pdf_bytes(
        pdf_bytes=pdf_bytes,
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    vectorstore, collection_name = build_vectorstore(chunks=chunks, embeddings=embeddings)
    return IndexedDocument(
        vectorstore=vectorstore,
        page_count=page_count,
        chunk_count=len(chunks),
        collection_name=collection_name,
    )


def format_context(docs: Iterable[Document]) -> str:
    """Format retrieved chunks with 1-indexed page citations for the LLM prompt."""
    return "\n\n---\n\n".join(
        f"[Page {int(d.metadata.get('page', 0)) + 1}] {d.page_content.strip()}"
        for d in docs
    )


def create_llm(
    api_key: str,
    model: str = DEFAULT_LLM_MODEL,
    temperature: float = 0.0,
) -> ChatGroq:
    """Create a Groq chat model client."""
    if not api_key or not api_key.strip():
        raise ValueError("A Groq API key is required.")
    return ChatGroq(api_key=api_key.strip(), model=model, temperature=temperature)


def answer_question(
    vectorstore: Chroma,
    question: str,
    llm: BaseChatModel,
    top_k: int = DEFAULT_TOP_K,
) -> RAGAnswer:
    """Retrieve the most relevant chunks and generate a grounded answer."""
    cleaned_question = question.strip()
    if not cleaned_question:
        raise ValueError("Question must not be empty.")

    retriever = vectorstore.as_retriever(search_kwargs={"k": top_k})
    hits = retriever.invoke(cleaned_question)
    context = format_context(hits)

    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)
    response = (prompt | llm).invoke({"context": context, "question": cleaned_question})

    content = response.content if isinstance(response.content, str) else str(response.content)
    return RAGAnswer(answer=content, sources=hits)
