import os
import streamlit as st

from dotenv import load_dotenv
from langchain_groq import ChatGroq

from vector import create_vector_db
from vector_search import retrieve_context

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

uploaded_file = st.sidebar.file_uploader(
    "Drag & Drop PDF",
    type=["pdf"]
)

process_pdf = st.sidebar.button("Process PDF")

# -----------------------
# PROCESS PDF
# -----------------------

if uploaded_file and process_pdf:
    os.makedirs("uploads", exist_ok=True)
    pdf_path = os.path.join(
        "uploads",
        os.path.basename(uploaded_file.name)
    )

    with open(pdf_path, "wb") as f:
        f.write(uploaded_file.getbuffer())

    try:
        with st.spinner("Processing PDF..."):
            documents, text, chunks, vector_store = create_vector_db(pdf_path)

        st.session_state.vector_store = vector_store
        st.session_state.documents = documents
        st.session_state.text = text
        st.session_state.chunks = chunks
    except Exception as exc:
        st.error(f"Could not process PDF: {exc}")

# -----------------------
# SHOW EDA IN SIDEBAR
# -----------------------

if "documents" in st.session_state and "chunks" in st.session_state:
    with st.sidebar.expander("📊 PDF EDA", expanded=False):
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
            st.warning("No text chunks could be extracted from this PDF.")

# -----------------------
# QUESTION
# -----------------------

question = st.text_input("Ask a Question").strip()

# -----------------------
# ANSWER
# -----------------------

if question and "vector_store" in st.session_state:
    try:
        context = retrieve_context(st.session_state.vector_store, question)
    except Exception as exc:
        st.error(f"Retrieval failed: {exc}")
        st.stop()

    answer_text = None

    if not context.strip():
        answer_text = "I could not find the answer in the PDF."
    else:
        llm = ChatGroq(
            model_name="openai/gpt-oss-20b",
            groq_api_key=GROQ_API_KEY,
            temperature=0
        )

        prompt = f"""
You are a helpful PDF assistant.

Answer ONLY using the context.

If the answer is not present
in the context, say:

I could not find the answer
in the PDF.

Context:
{context}

Question:
{question}

Answer:
"""

        try:
            with st.spinner("Generating Answer..."):
                response = llm.invoke(prompt)
            answer_text = response.content
        except Exception as exc:
            st.error(f"Failed to generate answer: {exc}")

    if answer_text is not None:
        st.subheader("Answer")
        with st.container(border=True):
            st.write(answer_text)