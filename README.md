# 📄 PDF-RAG: Multi-PDF Retrieval-Augmented Generation Assistant

🚀 **Live Demo:** [PDF RAG – Multi-PDF Assistant](https://dhruti-pdf-rag.streamlit.app/)

An AI-powered document question-answering application built with Streamlit, LangChain, ChromaDB, Hugging Face `google/embeddinggemma-300m` embeddings, and Groq (`openai/gpt-oss-20b`). Upload one or multiple PDF documents, index them into a shared vector store, ask cross-document questions, and inspect answers grounded in retrieved excerpts with filename and 1-based page citations.

---

## Key Features

- **Single & Multi-PDF Upload:** Upload one or multiple PDF files in the Streamlit sidebar (`maxUploadSize = 200` MB via `.streamlit/config.toml`).
- **Collision-Safe Storage & Duplicate Filename Handling:** Saves uploads into isolated per-batch/per-file directories so files sharing a basename never overwrite one another, while displaying distinguishable labels (`report.pdf (#1)`, `report.pdf (#2)`).
- **SHA-256 Change Detection & Stale-State Prevention:** Computes an order-preserving `(name, size, sha256)` signature using `getbuffer()` and automatically clears prior session state whenever selected uploads change.
- **Shared Vector Store Processing:** Extracts, cleans, chunks, and indexes all uploaded PDFs together into one ephemeral ChromaDB collection configured for cosine similarity (`hnsw:space = "cosine"`).
- **Balanced Per-PDF Retrieval:** Runs unfiltered scored search (`k=3`) for a single PDF and separate metadata-filtered scored searches (`k=3` per unique source path) for multiple PDFs so larger documents cannot crowd out smaller ones.
- **Relevance Filtering & Grounded Citations:** Converts Chroma distances to similarity scores, filters chunks below `0.25`, deduplicates and ranks results by score, shows a deduplicated **Sources** list with filename and 1-based page numbers, and exposes expandable **Retrieved Context Snippets** with relevance scores.
- **Explicit Insufficient-Information & Token-Limit Handling:** Refuses to answer outside retrieved context when no chunks pass threshold or when the model reports insufficient evidence; separately detects `finish_reason="length"` (empty or partial answers) and unexpected empty responses while preserving **Sources**.
- **Collective PDF EDA & Chunk Statistics:** Displays total PDFs, pages, words, characters, total chunks, and average/largest/smallest chunk sizes across the indexed upload set.

---

## How It Works

### 1. Multi-PDF Ingestion & Shared Vector Store (`vector.py`)
1. `create_vector_db(pdf_path)` normalizes either a single PDF path (`str`/`PathLike`) or a sequence of PDF paths (`list`/`tuple`), maintaining compatibility with both the Streamlit UI and the optional CLI entrypoint (`main.py`).
2. `_load_pdf_pages()` loads each PDF with `PyPDFLoader`, normalizes whitespace with `clean_text()`, attaches `file_name` metadata, and raises clear errors for missing, unreadable, empty-page, or textless/scanned PDFs.
3. All extracted pages are split collectively using `RecursiveCharacterTextSplitter` (`chunk_size=700`, `chunk_overlap=200`), embedded via `HuggingFaceEmbeddings(model_name="google/embeddinggemma-300m")`, and stored in a shared `Chroma` collection (`pdf_<uuid>`, cosine space).

### 2. Balanced Retrieval & Cross-Document QA (`app.py`)
1. **Single-PDF mode:** Executes one scored similarity search (`similarity_search_with_score(..., k=3)`).
2. **Multi-PDF mode:** Iterates over each unique uploaded source path and executes one metadata-filtered search per document (`filter={"source": source_path}`, `k=3`), then combines results across all PDFs.
3. **Filtering & Deduplication:** Discards empty chunks and any chunk with similarity `< 0.25` (`DEFAULT_RELEVANCE_THRESHOLD`), deduplicates chunks keeping the highest score, and orders matches in descending relevance order.
4. **Prompt Grounding:** Formats each kept chunk with `[Source: <display_name> - Page <1-based page>]` and instructs the LLM to answer strictly from the retrieved context without fabricating citations or facts.

### 3. Groq Answer Generation & Response Handling
- Uses `ChatGroq(model_name="openai/gpt-oss-20b", temperature=0)` to synthesize answers from the formatted context.
- **Insufficient-information behavior:**
  - If retrieval returns zero chunks meeting the `0.25` relevance threshold, the LLM is not called and the UI shows:
    `I could not find sufficient information in the uploaded PDF(s) to answer this question.`
  - If the model explicitly returns that insufficient-information message, **Sources** are hidden.
- **Generation-limit & empty-response behavior:**
  - Checks `response.response_metadata.get("finish_reason")` via `_extract_finish_reason()` and formats responses in `_format_groq_response()`.
  - If `finish_reason == "length"` and content is empty, displays a token-limit notice (rather than misreporting insufficient PDF evidence) and preserves **Sources**.
  - If `finish_reason == "length"` with partial text, prepends an `**Incomplete answer:**` notice and preserves **Sources**.
  - Unexpected empty responses (`finish_reason != "length"`) display a dedicated retry prompt while preserving **Sources**.

---

## Technology Stack

| Component | Technology |
| --- | --- |
| **Language** | Python |
| **Web UI** | Streamlit (`st.set_page_config`, `AppTest`-tested) |
| **Orchestration** | LangChain (`langchain`, `langchain-core`, `langchain-community`, `langchain-text-splitters`) |
| **PDF Loader** | `PyPDFLoader` (`pypdf`) |
| **Embeddings** | `google/embeddinggemma-300m` via `langchain-huggingface`, `sentence-transformers`, `transformers`, `torch` |
| **Vector Database** | ChromaDB (`langchain-chroma`, `chromadb`, cosine similarity) |
| **LLM Inference** | Groq API (`openai/gpt-oss-20b` via `langchain-groq`) |
| **Configuration** | `python-dotenv` & Streamlit `st.secrets` |

---

## Project Structure

```text
PDF-RAG/
├── app.py                   # Streamlit Multi-PDF UI, balanced retrieval, citations, Groq response handling
├── vector.py                # Multi-PDF normalization, text extraction/cleaning, chunking, shared Chroma store
├── main.py                  # Optional single-PDF CLI chatbot
├── vector_search.py         # Retrieval helper used by main.py
├── requirements.txt         # Pinned Python dependencies
├── .env.example             # Sample environment variables template
├── .gitignore
├── .streamlit/
│   └── config.toml          # Streamlit server upload limit configuration (maxUploadSize = 200)
└── uploads/                 # Runtime upload workspace (git-ignored)
```

---

## Local Setup & Installation

### Prerequisites
- Python **3.11** or **3.12** (recommended).
- A [Groq API key](https://console.groq.com/).
- A [Hugging Face access token](https://huggingface.co/settings/tokens) with accepted access for the gated [`google/embeddinggemma-300m`](https://huggingface.co/google/embeddinggemma-300m) model.

### 1. Clone the Repository

```bash
git clone <repository-url>
cd PDF-RAG
```

### 2. Create and Activate a Virtual Environment

**Windows (PowerShell / Command Prompt):**

```powershell
python -m venv venv
venv\Scripts\activate
```

**macOS / Linux:**

```bash
python -m venv venv
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

---

## Environment Variables & Streamlit Secrets

### Option A: `.env` File (Local Development)
Copy `.env.example` to `.env` in the repository root and fill in your credentials:

```env
GROQ_API_KEY=your_groq_api_key_here
# Required on cloud deployments (or locally if not signed in with hf CLI) for google/embeddinggemma-300m
HF_TOKEN=your_huggingface_token_here
```

`app.py` loads `.env` via `load_dotenv()`, reads `GROQ_API_KEY` from `os.getenv("GROQ_API_KEY")` (falling back to `st.secrets`), and propagates `HF_TOKEN` from `st.secrets` into `os.environ["HF_TOKEN"]` if not already set.

If you prefer CLI login locally instead of setting `HF_TOKEN` in `.env`, run:

```bash
hf auth login
```

### Option B: `.streamlit/secrets.toml` (Local Secrets)

```toml
GROQ_API_KEY = "your_groq_api_key_here"
HF_TOKEN = "your_huggingface_token_here"
```

> Never commit `.env` or `.streamlit/secrets.toml` to version control (both are excluded in `.gitignore`).

---

## Running the Application

### Launch the Streamlit Web App

```bash
python -m streamlit run app.py
```

1. Open the local URL shown in the terminal (by default `http://localhost:8501`).
2. Drag and drop one or more PDF files in the **Upload PDF** sidebar and click **Process PDF**.
3. Review collective document metrics under **PDF EDA** and **Chunk Statistics**.
4. Enter a question in **Ask a Question** to view the grounded answer, **Sources** (`<filename> – Page <n>`), and **Retrieved Context Snippets**.

### Optional Single-PDF CLI Chatbot

```bash
python main.py
```

Prompts for a single local PDF path and runs an interactive terminal Q&A loop (`exit` to quit).

---

## Deployment (Streamlit Community Cloud)

1. Push your branch/repository to GitHub, ensuring `.env`, `.streamlit/secrets.toml`, `uploads/`, and `venv/` are not committed.
2. Go to [Streamlit Community Cloud](https://share.streamlit.io/) and click **New app**.
3. Select your GitHub repository, branch, and set **Main file path** to `app.py` (select Python **3.11** or **3.12** under advanced settings if needed).
4. Before deploying, or in **App settings > Secrets**, configure your secrets in TOML format:

```toml
GROQ_API_KEY = "your_groq_api_key_here"
HF_TOKEN = "your_huggingface_token_here"
```

5. Accept the model license for [`google/embeddinggemma-300m`](https://huggingface.co/google/embeddinggemma-300m) on the Hugging Face account owning `HF_TOKEN`, then deploy the app.
