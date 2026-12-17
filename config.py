"""
config.py
Central configuration for the AI-Powered E-Commerce Recommendation Platform.
All secrets/paths are read from environment variables (.env) - nothing is hardcoded.
"""

import os
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = os.path.dirname(os.path.abspath(__file__))


class Config:
    # Flask
    SECRET_KEY = os.getenv("SECRET_KEY", "dev-key-not-for-production")
    DEBUG = os.getenv("FLASK_DEBUG", "True") == "True"

    # Database
    DB_ENGINE = os.getenv("DB_ENGINE", "sqlite")
    SQLITE_PATH = os.path.join(BASE_DIR, os.getenv("SQLITE_PATH", "database/ecommerce.db"))
    DATABASE_URL = os.getenv("DATABASE_URL", "")

    # Paths
    DATA_RAW = os.path.join(BASE_DIR, "data", "raw")
    DATA_PROCESSED = os.path.join(BASE_DIR, "data", "processed")
    MODELS_DIR = os.path.join(BASE_DIR, "models")
    LOGS_DIR = os.path.join(BASE_DIR, "logs")

    # Admin bootstrap account (created on first run if not present)
    ADMIN_EMAIL = os.getenv("ADMIN_EMAIL", "admin@example.com")
    ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "Admin@12345")

    # Hybrid recommendation weights (must sum to 1.0) - configurable per project spec
    HYBRID_WEIGHTS = {
        "content": 0.30,
        "collaborative": 0.30,
        "preference": 0.15,
        "popularity": 0.15,
        "trending": 0.10,
    }

    # Trending score weights
    TRENDING_WEIGHTS = {
        "recent_purchases": 0.35,
        "recent_views": 0.20,
        "wishlist_growth": 0.15,
        "rating": 0.15,
        "growth_rate": 0.15,
    }

    TOP_K_DEFAULT = 12


config = Config()
