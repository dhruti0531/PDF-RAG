def retrieve_context(
    vector_store,
    question
):

    if vector_store is None or not question or not str(question).strip():
        return ""

    docs = vector_store.similarity_search(
        question,
        k=3
    )

    if not docs:
        return ""

    context = "\n\n".join(
        [
            doc.page_content
            for doc in docs
            if doc.page_content and doc.page_content.strip()
        ]
    )

    return context