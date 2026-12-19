
from rag.embeddings import EmbeddingClient
from rag.vector_store import VectorStore
from src.config import RAG_MAX_DISTANCE


class Retriever:
    """Retrieve relevant document chunks for a query."""

    def __init__(self):
        self.embedding_client = EmbeddingClient()
        self.vector_store = VectorStore()

    def retrieve(
        self,
        query: str,
        n_results: int = 3,
    ) -> list[dict]:

        query_embedding = self.embedding_client.embed_query(query)

        results = self.vector_store.search(
            query_embedding=query_embedding,
            n_results=n_results,
        )

        retrieved_chunks = []

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]
        distances = results["distances"][0]

        for document, metadata, distance in zip(
            documents, metadatas, distances
        ):
            if distance > RAG_MAX_DISTANCE:
                continue

            retrieved_chunks.append({
                "text": document,
                "source": metadata["source"],
                "page": metadata["page"],
                "chunk_index": metadata["chunk_index"],
                "distance": distance,
            })

        return retrieved_chunks
