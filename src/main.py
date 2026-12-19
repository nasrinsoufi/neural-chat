from src.gemini_client import GeminiClient
from src.error_handler import get_friendly_error
from rag.indexer import DocumentIndexer
from rag.pipeline import RAGPipeline

from google.genai import errors
import httpx2


def print_sources(sources):
    if not sources:
        return

    print("\nSources:")

    for source in sources:
        print(
            f"- {source['file']} "
            f"(Page: {source['page']}, "
            f"Chunk: {source['chunk_index']})"
        )


def main():
    print("Welcome to Neural Chat!")
    print("Commands:")
    print("  exit                  - Quit")
    print("  new                   - Start a new conversation")
    print("  /index <file_path>    - Index a PDF or TXT document")
    print("  /ask-docs <question>  - Ask questions about documents\n")

    gemini = GeminiClient()
    rag_pipeline = None

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() == "exit":
            print("Goodbye!")
            break

        if user_input.lower() == "new":
            gemini.reset_conversation()
            print("\nNew conversation started!\n")
            continue

        if not user_input:
            continue

        try:
            if user_input.startswith("/index "):
                file_path = user_input[len("/index "):].strip()

                if not file_path:
                    print("Please provide a file path.\n")
                    continue

                indexer = DocumentIndexer()
                chunk_count = indexer.index_document(file_path)

                print(
                    f"\nSuccessfully indexed {chunk_count} chunks.\n"
                )
                continue

            if user_input.startswith("/ask-docs "):
                question = user_input[len("/ask-docs "):].strip()

                if not question:
                    print("Please provide a question.\n")
                    continue

                if rag_pipeline is None:
                    rag_pipeline = RAGPipeline()

                result = rag_pipeline.ask(question)

                print(f"\nAssistant: {result['answer']}")
                print_sources(result["sources"])
                print()
                continue

            response = gemini.generate_response(user_input)
            print(f"\nAssistant: {response.text}\n")

            usage = response.usage_metadata

            if usage:
                input_tokens = usage.prompt_token_count or 0
                output_tokens = usage.candidates_token_count or 0
                total_tokens = usage.total_token_count or 0
                thinking_tokens = (
                    getattr(usage, "thoughts_token_count", 0) or 0
                )

                print("Token Usage:")
                print(f"Input Tokens: {input_tokens}")
                print(f"Output Tokens: {output_tokens}")
                print(f"Thinking Tokens: {thinking_tokens}")
                print(f"Total Tokens: {total_tokens}")
                print("-" * 35)

        except (errors.APIError, httpx2.HTTPError) as error:
            print(f"\nError: {get_friendly_error(error)}")

        except (FileNotFoundError, ValueError) as error:
            print(f"\nError: {error}\n")


if __name__ == "__main__":
    main()
