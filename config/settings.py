"""Centralized application settings loaded from environment variables (.env)."""

import os
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Load environment variables from the project root .env file if present
load_dotenv(dotenv_path=PROJECT_ROOT / ".env")

# Secrets
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")


def get_gemini_api_key() -> str:
    """Reload .env (override=True) and return the latest GEMINI_API_KEY."""
    env_file = PROJECT_ROOT / ".env"
    if env_file.exists():
        load_dotenv(dotenv_path=env_file, override=True)
    return os.getenv("GEMINI_API_KEY", "")

# Model Names
GEMINI_MODEL: str = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")

# Thresholds & Pipeline Parameters
SIMILARITY_THRESHOLD: float = float(os.getenv("SIMILARITY_THRESHOLD", "0.82"))
BATCH_SIZE: int = int(os.getenv("BATCH_SIZE", "30"))
LOCAL_CLASSIFIER_CONFIDENCE_THRESHOLD: float = float(
    os.getenv("LOCAL_CLASSIFIER_CONFIDENCE_THRESHOLD", "0.75")
)

# Persistence Paths
DATABASE_URL: str = os.getenv(
    "DATABASE_URL", "sqlite:///data/processed/question_bank.db"
)
EMBEDDINGS_CACHE_PATH: str = os.getenv(
    "EMBEDDINGS_CACHE_PATH", "models/embeddings_cache.npz"
)
LOCAL_CLASSIFIER_PATH: str = os.getenv(
    "LOCAL_CLASSIFIER_PATH", "models/difficulty_classifier.joblib"
)
