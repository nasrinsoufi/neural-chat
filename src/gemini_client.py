from google import genai
from google.genai import types
from src.schemas import MessageAnalysis
from src.tools import multiply_numbers, get_text_length

from src.config import (
    GEMINI_API_KEY,
    GEMINI_MODEL,
    TEMPERATURE,
    MAX_OUTPUT_TOKENS,
)
from src.prompts import SYSTEM_PROMPT


class GeminiClient:
    def __init__(self):
        self.client = genai.Client(api_key=GEMINI_API_KEY)
        self.model = GEMINI_MODEL
        self.chat = self._create_chat()

    def _create_chat(self):
        return self.client.chats.create(
            model=self.model,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=TEMPERATURE,
                max_output_tokens=MAX_OUTPUT_TOKENS,
                tools=[multiply_numbers,get_text_length],
            )
        )

    def generate_response(self, prompt: str) -> str:
        response = self.chat.send_message(prompt)
        return response.text

    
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