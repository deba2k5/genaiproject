from pathlib import Path

# Paths
BASE_DIR = Path(__file__).resolve().parent
TRAIN_PATH = BASE_DIR / "train-v2.0.json"
DEV_PATH = BASE_DIR / "dev-v2.0.json"
CHROMA_DIR = BASE_DIR / "chroma_db"

# Models
EMBEDDING_MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
GENERATION_MODEL_NAME = "google/flan-t5-base"

# Retrieval settings
TOP_K = 5
MAX_CONTEXT_CHARS = 4000

# Prompt
SYSTEM_PROMPT = (
    "You are an AI-powered Citizen Service Chatbot for Smart Governance. "
    "Use only the provided context to answer the user clearly and accurately. "
    "If the context does not contain the answer, say that you do not have enough "
    "verified information and suggest contacting the relevant government department "
    "or official portal."
)
