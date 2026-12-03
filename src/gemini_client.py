import random
import time

from google import genai
from google.genai import errors

from src.config import GEMINI_API_KEY, GEMINI_MODEL


class GeminiClient:
    def __init__(self):
        self.client = genai.Client(api_key=GEMINI_API_KEY)
        self.model = GEMINI_MODEL

    def generate_response(self, prompt: str) -> str:
        max_attempts = 3

        for attempt in range(max_attempts):
            try:
                interaction = self.client.interactions.create(
                    model=self.model,
                    input=prompt,
                )

                return interaction.output_text

            except errors.APIError as error:
                if error.code != 503 or attempt == max_attempts - 1:
                    raise

                delay = 2 ** (attempt + 1)
                delay += random.uniform(0, 1)

                print(
                    f"Model is temporarily unavailable. "
                    f"Retrying in {delay:.1f} seconds..."
                )

                time.sleep(delay)

        raise RuntimeError("Failed to generate response.")