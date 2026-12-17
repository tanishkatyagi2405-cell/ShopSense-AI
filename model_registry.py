"""
services/model_registry.py
Loads all trained ML artifacts ONCE at application startup and exposes them
as module-level singletons, so every request reuses the same in-memory
models instead of re-loading/re-fitting on each call.
"""

import os
import logging
import joblib
from config import config

logger = logging.getLogger("ecommerce_ai")

_registry = {}


def load_models():
    global _registry
    md = config.MODELS_DIR
    try:
        _registry["content_model"] = joblib.load(os.path.join(md, "content_model.pkl"))
        _registry["collaborative_model"] = joblib.load(os.path.join(md, "collaborative_model.pkl"))
        pop_trend = joblib.load(os.path.join(md, "popularity_trending.pkl"))
        _registry["popularity_scores"] = pop_trend["popularity"]
        _registry["trending_scores"] = pop_trend["trending"]
        _registry["associations"] = joblib.load(os.path.join(md, "associations.pkl"))
        _registry["segments"] = joblib.load(os.path.join(md, "customer_segments.pkl"))
        logger.info("All ML models loaded into memory.")
    except FileNotFoundError as e:
        logger.error(f"Model files not found - run `python -m ml.train_models` first. {e}")
        raise
    return _registry


def get_registry():
    if not _registry:
        load_models()
    return _registry
