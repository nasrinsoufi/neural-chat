from google import genai
from google.genai import types

from src.config import EMBEDDING_MODEL, EMBEDDING_DIMENSION


class EmbeddingClient:
    """Generate embeddings using Gemini."""

    def __init__(self):
        self.client = genai.Client()

    def embed_document(self, text: str) -> list[float]:
        return self._embed(
            text,
            task_type="RETRIEVAL_DOCUMENT",
        )

    def embed_query(self, text: str) -> list[float]:
        return self._embed(
            text,
            task_type="RETRIEVAL_QUERY",
        )

    def _embed(self, text: str, task_type: str) -> list[float]:
        if not text.strip():
            raise ValueError("Text cannot be empty.")

        response = self.client.models.embed_content(
            model=EMBEDDING_MODEL,
            contents=text,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=EMBEDDING_DIMENSION,
            ),
        )

        return response.embeddings[0].values
