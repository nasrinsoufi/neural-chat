from rag.retriever import Retriever
from src.gemini_client import GeminiClient


class RAGPipeline:
    """Answer questions using retrieved document context."""

    def __init__(self):
        self.retriever = Retriever()
        self.llm = GeminiClient()

    def ask(self, question: str, n_results: int = 3) -> dict:
        if not question.strip():
            raise ValueError("Question cannot be empty.")

        results = self.retriever.retrieve(
            query=question,
            n_results=n_results,
        )

        if not results:
            return {
                "answer": "No relevant information found in the documents.",
                "sources": [],
            }

        context = "\n\n".join(
            f"Source: {item['source']}, Page: {item['page']}\n"
            f"{item['text']}"
            for item in results
        )

        prompt = f"""
        You are a question-answering assistant.

        Your task is to answer the user's question based on the
        provided document excerpts.

        Instructions:
        - Read the context carefully.
        - Use the information explicitly stated in the context.
        - Do not ignore relevant information.
        - Do not use external knowledge.
        - If the answer is not supported by the context, say:
        "The answer cannot be found in the documents."
        - Answer clearly and concisely.

        Document Context:
        -----------------
        {context}
        -----------------

        User Question:
        {question}

        Answer:
        """
    
        answer = self.llm.generate_standalone_response(prompt)

        sources =[
            {
                "file": item["source"],
                "page": item["page"],
                "chunk_index": item["chunk_index"],
            }
            for item in results
        ]

        return {
            "answer": answer,
            "sources": sources,
        }
