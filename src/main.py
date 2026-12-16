from src.gemini_client import GeminiClient
from src.error_handler import get_friendly_error
from google.genai import errors
import httpx2


def main():
    print("Welcome to Neural Chat!")
    print("Commands: 'exit' to quit | 'new' to start a new conversation\n")

    gemini = GeminiClient()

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
            response = gemini.generate_response(user_input)
            print(f"\nAssistant: {response.text}\n")

            usage = response.usage_metadata

            if usage:
                input_tokens = usage.prompt_token_count or 0
                output_tokens = usage.candidates_token_count or 0
                total_tokens = usage.total_token_count or 0
                thinking_tokens = getattr(usage, "thoughts_token_count", 0) or 0

                print("Token Usage:")
                print(f"Input Tokens: {input_tokens}")
                print(f"Output Tokens: {output_tokens}")
                print(f"Thinking Tokens: {thinking_tokens}")
                print(f"Total Tokens: {total_tokens}")
                print("-" * 35)

        except (errors.APIError, httpx2.HTTPError) as error:
            print(f"\nError: {get_friendly_error(error)}")


if __name__ == "__main__":
    main()