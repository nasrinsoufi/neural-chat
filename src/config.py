import os
from dotenv import load_dotenv

load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")

TEMPERATURE = 0.7
MAX_OUTPUT_TOKENS = 1024
MAX_HISTORY_MESSAGES = 10

if not GEMINI_API_KEY:
    raise ValueError("GEMINI_API_KEY is not set in .env file")