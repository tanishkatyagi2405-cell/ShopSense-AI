"""
app.py
Main Flask application entry point.

Run:
    python app.py
Then visit http://127.0.0.1:5000
"""

import os
import logging
from flask import Flask, render_template, session

from config import config
from logging_setup import setup_logging
from database.connection import init_db, table_is_empty
from database.seed import seed_database

logger = setup_logging()


def create_app():
    app = Flask(__name__)
    app.config["SECRET_KEY"] = config.SECRET_KEY

    # --- Ensure DB + models exist before serving requests ---
    init_db()
    if table_is_empty("products"):
        logger.info("Database is empty - seeding from data/processed CSVs...")
        seed_database(force=True)

    models_dir_has_models = os.path.exists(os.path.join(config.MODELS_DIR, "content_model.pkl"))
    if not models_dir_has_models:
        logger.warning("No trained models found in /models. Run `python -m ml.train_models` "
                        "before starting the app, or recommendations/search will fail.")
    else:
        from services.model_registry import load_models
        load_models()

    # --- Blueprints ---
    from routes.auth import auth_bp
    from routes.products import products_bp
    from routes.api import api_bp
    from routes.admin import admin_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(products_bp)
    app.register_blueprint(api_bp)
    app.register_blueprint(admin_bp)

    # --- Context processor: expose session user to all templates ---
    @app.context_processor
    def inject_user():
        return {
            "current_user_id": session.get("user_id"),
            "current_user_name": session.get("user_name"),
            "current_role": session.get("role"),
        }

    # --- Error handlers (never expose stack traces to users) ---
    @app.errorhandler(404)
    def not_found(e):
        return render_template("errors/404.html"), 404

    @app.errorhandler(500)
    def server_error(e):
        logger.error(f"Internal server error: {e}")
        return render_template("errors/500.html"), 500

    @app.errorhandler(403)
    def forbidden(e):
        return render_template("errors/403.html"), 403

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=config.DEBUG)
