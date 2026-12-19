
from pathlib import Path

import chromadb


class VectorStore:
    """Store and retrieve document embeddings using ChromaDB."""

    def __init__(self, persist_directory: str = "data/chroma"):
        Path(persist_directory).mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(
            path=persist_directory
        )

        self.collection = self.client.get_or_create_collection(
            name="neural_chat_documents",
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(
        self,
        chunks: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict],
        ids: list[str],
    ) -> None:
        if not chunks:
            raise ValueError("No chunks provided.")

        if not (
            len(chunks) == len(embeddings)
            == len(metadatas) == len(ids)
        ):
            raise ValueError("Input lists must have equal lengths.")

        self.collection.upsert(
            ids=ids,
            documents=chunks,
            embeddings=embeddings,
            metadatas=metadatas,
        )

    def search(
            self,
            query_embedding: list[float],
            n_results: int = 3,
        ) -> dict:
            if not query_embedding:
                raise ValueError("Query embedding cannot be empty.")

            count = self.collection.count()

            if count == 0:
                return {
                    "documents": [[]],
                    "metadatas": [[]],
                    "distances": [[]],
                }

            return self.collection.query(
                query_embeddings=[query_embedding],
                n_results=min(n_results, count),
            )
