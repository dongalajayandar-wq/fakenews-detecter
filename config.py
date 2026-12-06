"""Runtime configuration for the fake news detector."""

import os
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "local-development-only-change-me")
    MAX_CONTENT_LENGTH = 160_000
    DATABASE_PATH = Path(os.environ.get("DATABASE_PATH", BASE_DIR / "instance" / "analyses.sqlite3"))
    MODEL_PATH = Path(os.environ.get("MODEL_PATH", BASE_DIR / "models" / "saved_model" / "news_classifier.joblib"))
    MAX_NEWS_CHARACTERS = 30_000
    MIN_NEWS_CHARACTERS = 25

