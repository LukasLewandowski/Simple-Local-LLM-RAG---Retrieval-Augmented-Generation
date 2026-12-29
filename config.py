import os

from dotenv import load_dotenv

load_dotenv()

# The defaults point at LM Studio on purpose: without a base URL the OpenAI
# client would send document contents to api.openai.com.
API_BASE = os.getenv("OPENAI_API_BASE") or "http://localhost:1234/v1"
API_KEY = os.getenv("OPENAI_API_KEY") or "lm-studio"
MODEL_NAME = os.getenv("MODEL_NAME") or "microsoft/phi-4-mini-reasoning"
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL") or "text-embedding-nomic-embed-text-v1.5"
MAX_TOKENS = int(os.getenv("MAX_TOKENS") or 4096)
