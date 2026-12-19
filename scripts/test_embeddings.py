from rag.embeddings import EmbeddingClient

embedding_client = EmbeddingClient()

text = "Retrieval-Augmented Generation combines search with LLMs."

vector = embedding_client.embed_document(text)

print("Vector dimensions:", len(vector))
print("First 5 values:", vector[:5])