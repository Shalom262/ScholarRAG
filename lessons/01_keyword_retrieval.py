import string
import sys


documents = [
    {
        "id": 1,
        "content": "Python is a beginner-friendly programming language used for data science and artificial intelligence.",
        "source": "Python study notes",
    },
    {
        "id": 2,
        "content": "Machine learning allows computers to learn patterns from data instead of following only fixed instructions.",
        "source": "Machine learning study notes",
    },
    {
        "id": 3,
        "content": "Deep learning uses neural networks with many layers to learn complex patterns in images, text, and audio.",
        "source": "Deep learning study notes",
    },
    {
        "id": 4,
        "content": "SQL is a language used to store, retrieve, update, and manage data in relational databases.",
        "source": "SQL study notes",
    },
    {
        "id": 5,
        "content": "Retrieval-augmented generation combines document retrieval with a language model to produce informed answers.",
        "source": "RAG study notes",
    },
]


def tokenize(text):
    """Convert text to lowercase and return a set of unique words."""
    text = text.lower()
    translation_table = str.maketrans("", "", string.punctuation)
    text = text.translate(translation_table)
    words = text.split()
    return set(words)


def calculate_score(query, document):
    """Count unique words that occur in both the query and document."""
    query_words = tokenize(query)
    document_words = tokenize(document)
    matching_words = query_words & document_words
    return len(matching_words)


def retrieve_documents(query, documents, top_k=2):
    """Return the top matching documents, excluding documents with score zero."""
    scored_documents = []

    for document in documents:
        score = calculate_score(query, document["content"])

        if score > 0:
            result = document.copy()
            result["score"] = score
            scored_documents.append(result)

    scored_documents.sort(key=lambda document: document["score"], reverse=True)

    if top_k <= 0:
        return []

    return scored_documents[:top_k]


def main():
    if len(sys.argv) < 2:
        print('Usage: python 01_keyword_retrieval.py "your question"')
        return 1

    question = " ".join(sys.argv[1:])
    retrieved_documents = retrieve_documents(question, documents)

    print("Question:", question)

    if not retrieved_documents:
        print("No relevant documents found.")
        return 0

    print("Retrieved documents:")

    for rank, document in enumerate(retrieved_documents, start=1):
        print(f"{rank}. Score: {document['score']}")
        print("   Content:", document["content"])
        print("   Source:", document["source"])

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
