"""Configuration package for the Smart Question Bank Analysis Application."""

from config.settings import (
    BATCH_SIZE,
    DATABASE_URL,
    EMBEDDING_MODEL,
    EMBEDDINGS_CACHE_PATH,
    GEMINI_API_KEY,
    GEMINI_MODEL,
    LOCAL_CLASSIFIER_CONFIDENCE_THRESHOLD,
    LOCAL_CLASSIFIER_PATH,
    PROJECT_ROOT,
    SIMILARITY_THRESHOLD,
    get_gemini_api_key,
)

__all__ = [
    "PROJECT_ROOT",
    "GEMINI_API_KEY",
    "get_gemini_api_key",
    "GEMINI_MODEL",
    "EMBEDDING_MODEL",
    "SIMILARITY_THRESHOLD",
    "BATCH_SIZE",
    "DATABASE_URL",
    "EMBEDDINGS_CACHE_PATH",
    "LOCAL_CLASSIFIER_CONFIDENCE_THRESHOLD",
    "LOCAL_CLASSIFIER_PATH",
]
