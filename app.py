import hashlib
import os
import uuid
import streamlit as st

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from vector import create_vector_db

INSUFFICIENT_INFO_MSG = (
    "I could not find sufficient information in the uploaded PDF(s) to answer this question."
)
LENGTH_LIMIT_EMPTY_MSG = (
    "The model reached its generation token limit before producing an answer. "
    "Please try asking a narrower or more specific question."
)
LENGTH_LIMIT_PARTIAL_NOTICE = (
    "**Incomplete answer:** The model reached its generation token limit before finishing."
)
UNEXPECTED_EMPTY_RESPONSE_MSG = (
    "The model returned an empty response unexpectedly. "
    "Please try again or rephrase your question."
)
DEFAULT_RELEVANCE_THRESHOLD = 0.25


def _build_upload_signature(uploaded_files):
    """Build an order-preserving signature with SHA-256 digest without consuming streams."""
    if not uploaded_files:
        return ()
    return tuple(
        (f.name, f.size, hashlib.sha256(f.getbuffer()).hexdigest())
        for f in uploaded_files
    )


def _clear_rag_session_state():
    """Remove processed document and vector-store state to prevent stale results."""
    for key in (
        "vector_store",
        "documents",
        "text",
        "chunks",
        "source_display_map",
        "processed_signature",
        "processed_files",
    ):
        st.session_state.pop(key, None)


def _build_display_names(uploaded_files):
    """Return unique display labels preserving original filenames when duplicated."""
    name_counts = {}
    for file_obj in uploaded_files:
        base_name = os.path.basename(file_obj.name) or "uploaded.pdf"
        name_counts[base_name] = name_counts.get(base_name, 0) + 1

    seen_counts = {}
    display_names = []
    for file_obj in uploaded_files:
        base_name = os.path.basename(file_obj.name) or "uploaded.pdf"
        if name_counts[base_name] == 1:
            display_names.append(base_name)
        else:
            idx = seen_counts.get(base_name, 0) + 1
            seen_counts[base_name] = idx
            display_names.append(f"{base_name} (#{idx})")

    return display_names


def _save_uploaded_pdfs(uploaded_files):
    """Save uploaded PDFs in collision-safe paths and map each path to a display name."""
    batch_dir = os.path.join("uploads", uuid.uuid4().hex)
    os.makedirs(batch_dir, exist_ok=True)

    display_names = _build_display_names(uploaded_files)
    saved_paths = []
    source_display_map = {}

    for idx, (file_obj, display_name) in enumerate(zip(uploaded_files, display_names), start=1):
        safe_name = os.path.basename(file_obj.name) or f"document_{idx}.pdf"
        file_dir = os.path.join(batch_dir, str(idx))
        os.makedirs(file_dir, exist_ok=True)
        pdf_path = os.path.abspath(os.path.join(file_dir, safe_name))

        with open(pdf_path, "wb") as f:
            f.write(file_obj.getbuffer())

        saved_paths.append(pdf_path)
        source_display_map[pdf_path] = display_name

    return saved_paths, source_display_map, display_names


def _distance_to_similarity(vector_store, distance):
    """Convert Chroma distance (lower = closer) to cosine similarity (higher = better)."""
    dist = float(distance)
    space = None
    try:
        config = vector_store._collection.configuration or {}
        hnsw_cfg = config.get("hnsw") or {}
        spann_cfg = config.get("spann") or {}
        space = hnsw_cfg.get("space") or spann_cfg.get("space")
    except Exception:
        space = None

    if space in ("cosine", "ip"):
        return 1.0 - dist
    return 1.0 - (dist / 2.0)


def _format_source_info(doc, source_display_map):
    """Extract display filename and 1-based page number from document metadata."""
    metadata = getattr(doc, "metadata", None) or {}
    source_path = metadata.get("source")
    display_name = None

    if source_path:
        display_name = source_display_map.get(os.path.abspath(str(source_path)))

    if not display_name:
        display_name = metadata.get("file_name")
        if not display_name and source_path:
            display_name = os.path.basename(str(source_path))

    raw_page = metadata.get("page")
    page_number = None
    if isinstance(raw_page, int) and not isinstance(raw_page, bool) and raw_page >= 0:
        page_number = raw_page + 1

    return display_name, page_number


def _search_store(vector_store, question, k, source_filter=None):
    """Query the vector store with similarity scores (optionally filtered by source)."""
    if not hasattr(vector_store, "similarity_search_with_score"):
        raise TypeError(
            "Vector store does not support scored similarity search."
        )

    if source_filter is not None:
        docs_and_distances = vector_store.similarity_search_with_score(
            question,
            k=k,
            filter={"source": source_filter},
        )
    else:
        docs_and_distances = vector_store.similarity_search_with_score(
            question,
            k=k,
        )

    return [
        (doc, _distance_to_similarity(vector_store, dist))
        for doc, dist in docs_and_distances
    ]


def _retrieve_with_citations(vector_store, question, source_display_map, k=3):
    """Retrieve relevant chunks, formatted context, and deduplicated source citations."""
    empty_result = {
        "has_relevant_context": False,
        "context": "",
        "sources": [],
        "results": [],
    }

    if vector_store is None or not question or not question.strip():
        return empty_result

    source_paths = (
        list(dict.fromkeys(source_display_map.keys()))
        if source_display_map
        else []
    )

    if len(source_paths) > 1:
        scored_docs = []
        for source_path in source_paths:
            scored_docs.extend(
                _search_store(
                    vector_store,
                    question,
                    k=k,
                    source_filter=source_path,
                )
            )
    else:
        scored_docs = _search_store(vector_store, question, k=k)

    deduped_chunks = {}
    for doc, score in scored_docs:
        content = getattr(doc, "page_content", "") or ""
        if not content.strip():
            continue
        if score is not None and score < DEFAULT_RELEVANCE_THRESHOLD:
            continue

        metadata = getattr(doc, "metadata", None) or {}
        doc_id = getattr(doc, "id", None)
        chunk_key = doc_id or (
            metadata.get("source"),
            metadata.get("page"),
            content.strip(),
        )
        existing = deduped_chunks.get(chunk_key)
        if existing is None or (
            score is not None
            and (existing[1] is None or score > existing[1])
        ):
            deduped_chunks[chunk_key] = (doc, score)

    if not deduped_chunks:
        return empty_result

    ordered_docs = sorted(
        deduped_chunks.values(),
        key=lambda pair: pair[1] if pair[1] is not None else float("-inf"),
        reverse=True,
    )

    results = []
    seen_sources = {}

    for doc, score in ordered_docs:
        content = doc.page_content.strip()
        file_name, page_number = _format_source_info(doc, source_display_map)
        results.append(
            {
                "file_name": file_name,
                "page": page_number,
                "score": score,
                "content": content,
            }
        )

        if file_name or page_number is not None:
            key = (file_name, page_number)
            if key not in seen_sources:
                seen_sources[key] = {
                    "file_name": file_name,
                    "page": page_number,
                    "score": score,
                }
            elif score is not None and (
                seen_sources[key]["score"] is None or score > seen_sources[key]["score"]
            ):
                seen_sources[key]["score"] = score

    if not results:
        return empty_result

    context_blocks = []
    for item in results:
        header_parts = []
        if item["file_name"]:
            header_parts.append(item["file_name"])
        if item["page"] is not None:
            header_parts.append(f"Page {item['page']}")
        if header_parts:
            context_blocks.append(f"[Source: {' - '.join(header_parts)}]\n{item['content']}")
        else:
            context_blocks.append(item["content"])

    return {
        "has_relevant_context": True,
        "context": "\n\n".join(context_blocks),
        "sources": list(seen_sources.values()),
        "results": results,
    }


def _extract_finish_reason(response):
    """Extract normalized finish_reason from ChatGroq response metadata."""
    metadata = getattr(response, "response_metadata", None) or {}
    finish_reason = metadata.get("finish_reason")
    if isinstance(finish_reason, str):
        return finish_reason.strip().lower()
    return finish_reason


def _format_groq_response(response):
    """Format ChatGroq output and classify length-limit, empty, and insufficient replies."""
    raw_content = getattr(response, "content", "")
    raw_text = (
        raw_content.strip()
        if isinstance(raw_content, str)
        else str(raw_content or "").strip()
    )
    finish_reason = _extract_finish_reason(response)

    if finish_reason == "length":
        if not raw_text:
            return LENGTH_LIMIT_EMPTY_MSG, False
        return f"{LENGTH_LIMIT_PARTIAL_NOTICE}\n\n{raw_text}", False

    if not raw_text:
        return UNEXPECTED_EMPTY_RESPONSE_MSG, False

    if raw_text.casefold() == INSUFFICIENT_INFO_MSG.casefold():
        return INSUFFICIENT_INFO_MSG, True

    return raw_text, False


# -----------------------
# PAGE CONFIG
# -----------------------

st.set_page_config(
    page_title="PDF RAG",
    layout="wide"
)

st.title("📄 AI POWERED PDF ASSISTANT")

# -----------------------
# ENV
# -----------------------

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")

if not GROQ_API_KEY:
    try:
        GROQ_API_KEY = st.secrets.get("GROQ_API_KEY")
    except Exception:
        GROQ_API_KEY = None

if not os.getenv("HF_TOKEN"):
    try:
        hf_token = st.secrets.get("HF_TOKEN")
        if hf_token:
            os.environ["HF_TOKEN"] = hf_token
    except Exception:
        pass

if not GROQ_API_KEY:
    st.error(
        "GROQ_API_KEY not found. Set it in your .env file or Streamlit secrets."
    )
    st.stop()

# -----------------------
# SIDEBAR
# -----------------------

st.sidebar.title("📂 Upload PDF")

uploaded_files = st.sidebar.file_uploader(
    "Drag & Drop PDF(s)",
    type=["pdf"],
    accept_multiple_files=True
)

process_pdf = st.sidebar.button("Process PDF")

current_signature = _build_upload_signature(uploaded_files)

if (
    "processed_signature" in st.session_state
    and current_signature != st.session_state.processed_signature
):
    _clear_rag_session_state()

# -----------------------
# PROCESS PDF
# -----------------------

if process_pdf and not uploaded_files:
    _clear_rag_session_state()
    st.sidebar.warning("Please upload at least one PDF file before processing.")
elif uploaded_files and process_pdf:
    saved_paths, source_display_map, display_names = _save_uploaded_pdfs(uploaded_files)

    try:
        with st.spinner("Processing PDF(s)..."):
            documents, text, chunks, vector_store = create_vector_db(saved_paths)

        st.session_state.vector_store = vector_store
        st.session_state.documents = documents
        st.session_state.text = text
        st.session_state.chunks = chunks
        st.session_state.source_display_map = source_display_map
        st.session_state.processed_signature = current_signature
        st.session_state.processed_files = display_names
        st.sidebar.success(f"Processed {len(display_names)} PDF file(s).")
    except Exception as exc:
        _clear_rag_session_state()
        st.error(f"Could not process PDF(s): {exc}")
elif uploaded_files and "processed_signature" not in st.session_state:
    st.sidebar.info("Click 'Process PDF' to index the selected file(s).")

# -----------------------
# SHOW EDA IN SIDEBAR
# -----------------------

if "documents" in st.session_state and "chunks" in st.session_state:
    with st.sidebar.expander("📊 PDF EDA", expanded=False):
        if "processed_files" in st.session_state:
            st.metric("PDFs", len(st.session_state.processed_files))
        st.metric("Pages", len(st.session_state.documents))
        st.metric("Words", len(st.session_state.text.split()))
        st.metric("Characters", len(st.session_state.text))

    chunk_lengths = [
        len(chunk.page_content.split())
        for chunk in st.session_state.chunks
    ]

    with st.sidebar.expander("📦 Chunk Statistics", expanded=False):
        if chunk_lengths:
            st.write(f"**Total Chunks:** {len(st.session_state.chunks)}")
            st.write(
                f"*Average Chunk Size:* {round(sum(chunk_lengths)/len(chunk_lengths), 2)}"
            )
            st.write(f"*Largest Chunk:* {max(chunk_lengths)}")
            st.write(f"*Smallest Chunk:* {min(chunk_lengths)}")
        else:
            st.warning("No text chunks could be extracted from the PDF(s).")

# -----------------------
# QUESTION
# -----------------------

question = st.text_input("Ask a Question").strip()

# -----------------------
# ANSWER
# -----------------------

if question and "vector_store" not in st.session_state:
    st.info("Please upload and process PDF(s) first.")
elif question and "vector_store" in st.session_state:
    try:
        with st.spinner("Searching documents..."):
            retrieval = _retrieve_with_citations(
                st.session_state.vector_store,
                question,
                st.session_state.get("source_display_map", {}),
            )
    except Exception as exc:
        st.error(f"Retrieval failed: {exc}")
        st.stop()

    answer_text = None
    is_explicit_insufficient = False

    if not retrieval["has_relevant_context"]:
        answer_text = INSUFFICIENT_INFO_MSG
    else:
        llm = ChatGroq(
            model_name="openai/gpt-oss-20b",
            groq_api_key=GROQ_API_KEY,
            temperature=0
        )

        prompt = f"""You are a helpful, accurate PDF research assistant.

Answer the question ONLY using the retrieved PDF context provided below.
Rules:
1. Do NOT use outside knowledge or assumptions beyond the provided context.
2. Clearly distinguish facts explicitly stated in the PDF(s) from any cautious, bounded interpretation.
3. If the context does not contain enough information to answer the question, reply with exactly:
{INSUFFICIENT_INFO_MSG}
4. If the question is only partially answered by the context, clearly state what IS supported by the PDF(s) and explicitly state what cannot be established from the uploaded PDF(s).
5. Never fabricate page numbers, filenames, quotations, findings, statistics, or references.

Context:
{retrieval["context"]}

Question:
{question}

Answer:"""

        try:
            with st.spinner("Generating Answer..."):
                response = llm.invoke(prompt)
            answer_text, is_explicit_insufficient = _format_groq_response(response)
        except Exception as exc:
            st.error(f"Failed to generate answer: {exc}")

    if answer_text is not None:
        st.subheader("Answer")
        with st.container(border=True):
            st.write(answer_text)

        is_insufficient = (
            not retrieval["has_relevant_context"]
            or is_explicit_insufficient
        )

        if not is_insufficient and retrieval["sources"]:
            st.subheader("Sources")
            for src in retrieval["sources"]:
                name = src["file_name"] or "Uploaded PDF"
                page_label = (
                    f"Page {src['page']}"
                    if src["page"] is not None
                    else "Page unavailable"
                )
                st.markdown(f"- {name} – {page_label}")

        if retrieval["results"]:
            with st.expander("Retrieved Context Snippets", expanded=False):
                for idx, item in enumerate(retrieval["results"], start=1):
                    name = item["file_name"] or "Uploaded PDF"
                    page_label = (
                        f"Page {item['page']}"
                        if item["page"] is not None
                        else "Page unavailable"
                    )
                    score_label = (
                        f" | Relevance: {item['score']:.3f}"
                        if item["score"] is not None
                        else ""
                    )
                    st.markdown(f"**{idx}. {name} – {page_label}{score_label}**")
                    st.write(item["content"])
