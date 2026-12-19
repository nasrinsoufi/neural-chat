from pathlib import Path

from rag.document_loader import load_document_pages
from rag.text_splitter import split_text
from rag.embeddings import EmbeddingClient
from rag.vector_store import VectorStore


class DocumentIndexer:
    """Load, split, embed, and index documents."""

    def __init__(self):
        self.embedding_client = EmbeddingClient()
        self.vector_store = VectorStore()

    def index_document(self, file_path: str) -> int:
        path = Path(file_path)

        pages = load_document_pages(path)

        all_chunks = []
        metadatas = []
        ids = []

        for page_data in pages:
            page_number = page_data["page"]

            chunks = split_text(page_data["text"])

            for chunk_index, chunk in enumerate(chunks):
                all_chunks.append(chunk)

                metadatas.append({
                    "source": path.name,
                    "page": page_number,
                    "chunk_index": chunk_index,
                })

                ids.append(
                    f"{path.stem}_page_{page_number}_chunk_{chunk_index}"
                )

        embeddings = [
            self.embedding_client.embed_document(chunk)
            for chunk in all_chunks
        ]

        self.vector_store.add_documents(
            chunks=all_chunks,
            embeddings=embeddings,
            metadatas=metadatas,
            ids=ids,
        )

        return len(all_chunks)
