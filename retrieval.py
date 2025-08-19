import os
from dotenv import load_dotenv
import chromadb
from chromadb.utils.embedding_functions import OpenAIEmbeddingFunction

load_dotenv()

# Initialize Chroma client and collection (with OpenAI embeddings)
client = chromadb.Client()
collection = client.create_collection(
    name="books_collection",
    embedding_function=OpenAIEmbeddingFunction(
        api_key=os.getenv("OPENAI_API_KEY"),
        model_name="text-embedding-3-small",
    ),
)

def index_books(file_path: str = "./data/book_summaries.txt") -> None:
    """
    Reads a book summaries file and inserts entries into the Chroma collection.
    Expected file format:
      ## Title: <title>
      <summary text...>

      ## Title: <next title>
      <summary text...>
    """
    with open(file_path, "r", encoding="utf-8") as f:
        content = f.read()

    book_entries = [entry.strip() for entry in content.split("## Title:") if entry.strip()]

    docs = []
    for entry in book_entries:
        lines = entry.split("\n", 1)
        title = lines[0].strip()
        summary = lines[1].strip() if len(lines) > 1 else ""
        docs.append((title, summary))

    # Insert into ChromaDB
    for i, (title, summary) in enumerate(docs):
        collection.add(
            documents=[summary],
            metadatas=[{"title": title}],
            ids=[f"book_{i}"],
        )

def query_books(user_query: str, n_results: int = 1):
    """
    Queries the Chroma collection and returns the raw Chroma query result.
    """
    return collection.query(
        query_texts=[user_query],
        n_results=n_results,
        include=["documents", "metadatas", "distances"]
    )