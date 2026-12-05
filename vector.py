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
    """Normalize line breaks and collapse consecutive whitespace."""
    text = text.replace("\n", " ")
    text = re.sub(
        r"\s+",
        " ",
        text
    )
    return text.strip()


def _normalize_pdf_paths(pdf_path):
    """Validate and normalize a single path or a list/tuple of PDF paths."""
    if pdf_path is None:
        raise ValueError("No PDF files provided.")

    if isinstance(pdf_path, (str, os.PathLike)):
        raw_paths = [os.fspath(pdf_path)]
    elif isinstance(pdf_path, (list, tuple)):
        raw_paths = list(pdf_path)
    else:
        raise TypeError(
            "pdf_path must be a file path or a list/tuple of file paths."
        )

    if not raw_paths:
        raise ValueError("No PDF files provided.")

    normalized_paths = []
    for item in raw_paths:
        if not isinstance(item, (str, os.PathLike)):
            raise TypeError(
                f"Invalid PDF path type: {type(item).__name__}"
            )
        path_str = os.fspath(item)
        if not path_str or not path_str.strip():
            raise ValueError("Empty PDF file path provided.")
        if not os.path.isfile(path_str):
            file_name = os.path.basename(path_str) or path_str
            raise FileNotFoundError(
                f"PDF file not found: '{file_name}' ({path_str})"
            )
        normalized_paths.append(path_str)

    return list(dict.fromkeys(normalized_paths))


def _load_pdf_pages(path):
    """Load, clean, and attach filename metadata for all pages of a single PDF."""
    file_name = os.path.basename(path) or path

    try:
        loader = PyPDFLoader(path)
        pdf_docs = loader.load()
    except Exception as exc:
        raise ValueError(
            f"Failed to read PDF file '{file_name}': {exc}"
        ) from exc

    if not pdf_docs:
        raise ValueError(
            f"The uploaded PDF '{file_name}' contains no pages."
        )

    pdf_text_parts = []
    for doc in pdf_docs:
        doc.page_content = clean_text(doc.page_content)
        doc.metadata["file_name"] = file_name
        pdf_text_parts.append(doc.page_content)

    if not "".join(pdf_text_parts).strip():
        raise ValueError(
            f"No extractable text was found in '{file_name}'. "
            "It may be empty or contain only scanned images."
        )

    return pdf_docs


def create_vector_db(pdf_path):
    """Build a unified Chroma vector store from one or multiple PDF files."""
    paths = _normalize_pdf_paths(pdf_path)

    # -----------------------
    # LOAD & CLEAN ALL PDFS
    # -----------------------

    documents = []
    for path in paths:
        documents.extend(_load_pdf_pages(path))

    # -----------------------
    # COMBINE TEXT FOR EDA
    # -----------------------

    text = "".join(
        doc.page_content + " "
        for doc in documents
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
            "No text chunks could be created from the PDF files."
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
        collection_name=f"pdf_{uuid.uuid4().hex}",
        collection_metadata={"hnsw:space": "cosine"}
    )

    return (
        documents,
        text,
        chunks,
        vector_store
    )
