from src.gemini_client import GeminiClient


def main():
    print("Welcome to Neural Chat!")
    print("Type 'exit' to quit.\n")

    gemini = GeminiClient()

    while True:
        user_input = input("You: ").strip()

        if user_input.lower() == "exit":
            print("Goodbye!")
            break

        if not user_input:
            continue

        try:
            response = gemini.generate_response(user_input)
            print(f"\nAssistant: {response}\n")

        except Exception as error:
            print(f"\nError: {error}\n")


if __name__ == "__main__":
    main()