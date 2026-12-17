"""
logging_setup.py
Configures application-wide logging into logs/app.log (info+) and
logs/error.log (errors only), plus console output for dev.
"""

import logging
import os
from logging.handlers import RotatingFileHandler
from config import config


def setup_logging():
    os.makedirs(config.LOGS_DIR, exist_ok=True)

    logger = logging.getLogger("ecommerce_ai")
    logger.setLevel(logging.INFO)

    if logger.handlers:  # avoid duplicate handlers on reload
        return logger

    fmt = logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")

    app_handler = RotatingFileHandler(
        os.path.join(config.LOGS_DIR, "app.log"), maxBytes=2_000_000, backupCount=3)
    app_handler.setLevel(logging.INFO)
    app_handler.setFormatter(fmt)

    error_handler = RotatingFileHandler(
        os.path.join(config.LOGS_DIR, "error.log"), maxBytes=2_000_000, backupCount=3)
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(fmt)

    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)
    console_handler.setFormatter(fmt)

    logger.addHandler(app_handler)
    logger.addHandler(error_handler)
    logger.addHandler(console_handler)

    return logger
