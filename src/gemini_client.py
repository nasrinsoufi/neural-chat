from google import genai
from google.genai import types
from src.schemas import MessageAnalysis
from src.tools import multiply_numbers, get_text_length

from src.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    TEMPERATURE,
    MAX_OUTPUT_TOKENS,
    MAX_HISTORY_MESSAGES,
)
from src.prompts import SYSTEM_PROMPT


class GeminiClient:
    def __init__(self):
        self.client = genai.Client(api_key=GEMINI_API_KEY)
        self.model = GEMINI_MODEL
        self.chat = self._create_chat()

    def _create_chat(self, history=None):
        return self.client.chats.create(
            model=self.model,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=TEMPERATURE,
                max_output_tokens=MAX_OUTPUT_TOKENS,
                tools=[multiply_numbers, get_text_length],
            ),
            history=history,
        )

    
    
    def generate_response(self, prompt: str):
        response = self.chat.send_message(prompt)

        history = self.chat.get_history(curated=True)
        print(f"History before trimming: {len(history)}")

        if len(history) > MAX_HISTORY_MESSAGES:
            recent_history = history[-MAX_HISTORY_MESSAGES:]

            self.chat = self._create_chat(history=recent_history)
            print(f"History after trimming: {len(self.chat.get_history(curated=True))}")

        return response


    
    def analyze_message(self, message: str) -> MessageAnalysis:
        response = self.client.models.generate_content(
            model=self.model,
            contents=message,
            config=types.GenerateContentConfig(
                response_mime_type="application/json",
                response_schema=MessageAnalysis,
                temperature=0.2,
            ),
        )

        if response.parsed is None:
            raise ValueError("The model did not return a valid structured response")

        return response.parsed


    def reset_conversation(self):
        self.chat = self._create_chat()