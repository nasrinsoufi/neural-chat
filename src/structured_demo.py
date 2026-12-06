
from src.gemini_client import GeminiClient


def main():
    gemini = GeminiClient()

    message = """
    I have been learning Python and AI Engineering.
    I enjoy building practical projects, but sometimes
    I feel uncertain about my career direction.
    """

    result = gemini.analyze_message(message)

    print("\nStructured Output:")
    print(result.model_dump_json(indent=2))

    print("\nIndividual fields:")
    print("Topic:", result.topic)
    print("Sentiment:", result.sentiment)
    print("Needs follow-up:", result.needs_follow_up)


if __name__ == "__main__":
    main()
