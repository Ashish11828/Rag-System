# 📄 Simple Document RAG

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Render-46E3B7?logo=render&logoColor=black)](https://rag-system-70da.onrender.com)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-App-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![LangChain](https://img.shields.io/badge/LangChain-RAG-1C3C3C)](https://www.langchain.com/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-Vector%20Store-FF6F00)](https://www.trychroma.com/)
[![Groq](https://img.shields.io/badge/Groq-LLM%20API-F55036)](https://groq.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

A lightweight, grounded **Retrieval-Augmented Generation (RAG)** web application built with **Streamlit**, **LangChain**, **ChromaDB**, local **HuggingFace** sentence embeddings, and **Groq** LLMs. Upload any text-based PDF and ask questions with page-level citations (`[Page X]`) and inspectable source chunks.

🚀 **Live Demo:** [https://rag-system-70da.onrender.com](https://rag-system-70da.onrender.com) *(Render free instances may take a few seconds to wake up on the first visit.)*

---

## ✨ Features

- **Local Embeddings (Zero Embedding Cost)** — Generates vector embeddings locally using `sentence-transformers/all-MiniLM-L6-v2`.
- **Fast LLM Inference via Groq** — Powered by Groq's ultra-fast inference (`openai/gpt-oss-120b` by default, with `openai/gpt-oss-20b` and `qwen/qwen3.8-27b` selectable in the sidebar, or override via `GROQ_MODEL`).
- **Grounded Answers & Page Citations** — Strictly constrained to retrieved document context, citing exact pages (`[Page X]`) and explicitly stating *"I do not have enough information."* when answers are not present.
- **Inspectable Source Chunks** — Every assistant response includes an expandable **View retrieved chunks** panel showing the exact passages and page numbers used.
- **Isolated Document Indexing** — Uploading a new PDF creates a fresh ChromaDB collection and resets chat history so documents never bleed into one another.
- **Modular & Tested Codebase** — Core RAG logic lives in `rag.py` separate from the Streamlit UI in `app.py`, backed by unit, UI, and end-to-end integration tests.

---

## 🏗️ Architecture

```mermaid
flowchart LR
    A[PDF Upload] --> B["pypdf (PdfReader)"]
    B --> C["RecursiveCharacterTextSplitter<br/>(800 chars, 120 overlap)"]
    C --> D["HuggingFace Embeddings<br/>(all-MiniLM-L6-v2)"]
    D --> E[(ChromaDB<br/>In-Memory Collection)]
    Q[User Question] --> D2[Query Embedding]
    D2 --> E
    E -->|Top-K Chunks| F["Prompt Template<br/>([Page X] Citations)"]
    F --> G["Groq Chat LLM<br/>(openai/gpt-oss-120b)"]
    G --> H[Grounded Answer + Source Chunks]
```

---

## 🛠️ Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend / UI** | [Streamlit](https://streamlit.io/) |
| **Orchestration** | [LangChain](https://www.langchain.com/) (`langchain-core`, `langchain-text-splitters`) |
| **PDF Parsing** | [pypdf](https://pypdf.readthedocs.io/) (`PdfReader`) |
| **Embeddings** | [Sentence-Transformers](https://www.sbert.net/) (`sentence-transformers/all-MiniLM-L6-v2`) via `langchain-huggingface` |
| **Vector Database** | [ChromaDB](https://www.trychroma.com/) via `langchain-chroma` |
| **LLM Provider** | [Groq](https://console.groq.com/) (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`) via `langchain-groq` |
| **Testing** | [pytest](https://docs.pytest.org/) & `streamlit.testing.v1.AppTest` |

---

## 📁 Project Structure

```text
Rag-System/
├── .github/
│   └── workflows/
│       └── ci.yml      # GitHub Actions CI test pipeline
├── app.py              # Streamlit chat UI & session management
├── rag.py              # Modular RAG pipeline (PDF loading, chunking, indexing, retrieval, LLM)
├── tests/
│   └── test_rag.py     # Unit, Streamlit UI, real-embedding, and live Groq integration tests
├── pyproject.toml      # Pytest configuration
├── requirements.txt    # Python runtime dependencies
├── .env.example        # Environment variable template
├── .gitignore          # Ignored local caches, venvs, and secrets
├── LICENSE             # MIT License
└── README.md           # Project documentation
```

---

## 🚀 Quickstart

### Prerequisites

- **Python 3.10+**
- A free **Groq API key** from [console.groq.com/keys](https://console.groq.com/keys)

### 1. Clone the Repository

```bash
git clone https://github.com/Ashish11828/Rag-System.git
cd Rag-System
```

### 2. Create a Virtual Environment & Install Dependencies

```bash
python3 -m venv .venv
source .venv/bin/activate        # On Windows: .venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

> **Tip (CPU-only machines):** To avoid downloading large CUDA libraries for PyTorch, install the CPU wheel first:
> ```bash
> pip install --index-url https://download.pytorch.org/whl/cpu torch
> pip install -r requirements.txt
> ```

### 3. Configure Your Groq API Key

Create a `.env` file from the template (or enter the key directly in the app sidebar):

```bash
cp .env.example .env
```

Edit `.env`:

```env
GROQ_API_KEY=gsk_your_actual_groq_api_key
```

### 4. Run the Application

```bash
streamlit run app.py
```

Open the local URL printed in your terminal (default: `http://localhost:8501`), upload a PDF in the sidebar, and start asking questions!

---

## ⚙️ Configuration

| Setting | Default | Where to Configure |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | *(required)* | `.env` file, environment variable, or sidebar input |
| **Groq Model** | `openai/gpt-oss-120b` | `GROQ_MODEL` env var or sidebar dropdown (`openai/gpt-oss-120b`, `openai/gpt-oss-20b`, `qwen/qwen3.8-27b`) |
| **Retrieved Chunks (`k`)** | `4` | Sidebar slider (`1`–`8`) |
| **Embedding Model** | `sentence-transformers/all-MiniLM-L6-v2` | `DEFAULT_EMBEDDING_MODEL` in `rag.py` |
| **Chunk Size / Overlap** | `800` / `120` characters | `DEFAULT_CHUNK_SIZE` / `DEFAULT_CHUNK_OVERLAP` in `rag.py` |
| **Temperature** | `0.0` (deterministic) | `create_llm()` in `rag.py` |

---

## 🧪 Running Tests

Install `pytest` if you haven't already:

```bash
pip install pytest
```

Run the full test suite:

```bash
pytest -v
```

What is covered in `tests/test_rag.py`:
- **Unit tests** — PDF loading & chunk splitting, empty/blank PDF validation, 1-indexed page context formatting, Chroma collection isolation, empty API key/question checks, and mocked retrieval-to-LLM invocation.
- **UI test** — Streamlit `AppTest` verification that `app.py` renders cleanly, prompts for a missing API key, and warns when querying before uploading a PDF.
- **Real embeddings retrieval test** — Loads `sentence-transformers/all-MiniLM-L6-v2` and verifies semantic search in ChromaDB retrieves the right page.
- **Live Groq end-to-end test** — Automatically runs when `GROQ_API_KEY` is exported in the environment (skipped otherwise), verifying both grounded citation answers (`[Page 1]`) and out-of-scope refusal (*"I do not have enough information."*).

---

## 🔧 Troubleshooting

- **First run takes a few seconds:** The first time you index a PDF, `sentence-transformers/all-MiniLM-L6-v2` (~90 MB) is downloaded from HuggingFace and cached locally.
- **"No extractable text was found in the uploaded PDF":** `pypdf` reads embedded text layers. Scanned/image-only PDFs require an OCR preprocessing step (e.g., `ocrmypdf`) before uploading.
- **Groq authentication or rate-limit errors:** Verify your key at [console.groq.com/keys](https://console.groq.com/keys) and check your current rate limits.

---

## 📄 License

This project is licensed under the **MIT License** — see the [LICENSE](LICENSE) file for details.
