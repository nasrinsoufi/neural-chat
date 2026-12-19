from rag.vector_store import VectorStore

store = VectorStore()

print("Collection count:", store.collection.count())