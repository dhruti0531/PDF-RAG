import os

from dotenv import load_dotenv

from langchain_groq import ChatGroq

from vector import create_vector_db

from vector_search import (
    retrieve_context
)


def main():

    load_dotenv()

    API_KEY = os.getenv(
        "GROQ_API_KEY"
    )

    if not API_KEY:
        print("Error: GROQ_API_KEY not found in environment or .env file.")
        return

    print("=" * 50)
    print("PDF RAG CHATBOT")
    print("=" * 50)

    pdf_path = input("\nEnter PDF file path: ").strip().strip('"')

    try:
        print("\nProcessing PDF and building vector database...")
        _, _, _, vector_store = create_vector_db(pdf_path)
    except Exception as exc:
        print(f"\nError processing PDF: {exc}")
        return

    llm = ChatGroq(
        model_name="openai/gpt-oss-20b",
        groq_api_key=API_KEY,
        temperature=0
    )

    while True:

        question = input(
            "\nAsk Question (or 'exit'): "
        ).strip()

        if question.lower() == "exit":

            print("\nGoodbye!")

            break

        if not question:
            print("Please enter a valid question.")
            continue

        try:
            context = retrieve_context(
                vector_store,
                question
            )
        except Exception as exc:
            print(f"\nError retrieving context: {exc}")
            continue

        if not context:
            print("\nAnswer:\n\nI could not find this information in the PDF.")
            continue

        prompt = f"""
You are a helpful assistant.

Answer ONLY using the provided context.

If the answer is not found in the context,
reply:

I could not find this information in the PDF.

Context:
{context}

Question:
{question}

Answer:
"""

        try:
            response = llm.invoke(
                prompt
            )
        except Exception as exc:
            print(f"\nError generating answer from Groq API: {exc}")
            continue

        print("\nAnswer:\n")

        print(
            response.content
        )


if __name__ == "__main__":
    main()