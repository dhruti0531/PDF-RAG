import os
import re
import uuid

from langchain_community.document_loaders import (
    PyPDFLoader
)

from langchain_text_splitters import (
    RecursiveCharacterTextSplitter
)

from langchain_huggingface import (
    HuggingFaceEmbeddings
)

from langchain_chroma import (
    Chroma
)


def clean_text(text):

    # Replace all line breaks with spaces
    text = text.replace("\n", " ")

    # Remove multiple spaces
    text = re.sub(
        r"\s+",
        " ",
        text
    )

    return text.strip()


def create_vector_db(pdf_path):

    if not pdf_path or not os.path.isfile(pdf_path):
        raise FileNotFoundError(
            f"PDF file not found: {pdf_path}"
        )

    # -----------------------
    # LOAD PDF
    # -----------------------

    try:
        loader = PyPDFLoader(
            pdf_path
        )

        documents = loader.load()
    except Exception as exc:
        raise ValueError(
            f"Failed to read PDF file: {exc}"
        ) from exc

    if not documents:
        raise ValueError(
            "The uploaded PDF contains no pages."
        )

    # -----------------------
    # CLEAN PDF TEXT
    # -----------------------

    for doc in documents:

        doc.page_content = clean_text(
            doc.page_content
        )

    # -----------------------
    # COMBINE TEXT FOR EDA
    # -----------------------

    text = ""

    for doc in documents:

        text += doc.page_content + " "

    if not text.strip():
        raise ValueError(
            "No extractable text was found in the PDF. "
            "It may be empty or contain only scanned images."
        )

    # -----------------------
    # CHUNKING
    # -----------------------

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=700,
        chunk_overlap=200
    )

    chunks = splitter.split_documents(
        documents
    )

    if not chunks:
        raise ValueError(
            "No text chunks could be created from the PDF."
        )

    # -----------------------
    # EMBEDDINGS
    # -----------------------

    embeddings = HuggingFaceEmbeddings(
        model_name="google/embeddinggemma-300m"
    )

    # -----------------------
    # VECTOR STORE
    # -----------------------

    vector_store = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=f"pdf_{uuid.uuid4().hex}"
    )

    return (
        documents,
        text,
        chunks,
        vector_store
    )