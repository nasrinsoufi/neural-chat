from rag.embeddings import EmbeddingClient
from rag.vector_store import VectorStore

texts = [
    "Python is a programming language.",
    "Machine learning is a branch of artificial intelligence.",
    "FastAPI is a Python web framework.",
]

embedding_client = EmbeddingClient()
vector_store = VectorStore()

embeddings = [
    embedding_client.embed_document(text)
    for text in texts
]

metadatas = [
    {"source": "test", "chunk_index": i}
    for i in range(len(texts))
]

ids = [f"test_chunk_{i}" for i in range(len(texts))]

vector_store.add_documents(
    chunks=texts,
    embeddings=embeddings,
    metadatas=metadatas,
    ids=ids,
)

query = "What is Python used for?"
query_embedding = embedding_client.embed_query(query)

results = vector_store.search(query_embedding)

print(results["documents"])
print(results["metadatas"])
