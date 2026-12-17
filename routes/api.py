"""
routes/api.py
REST API layer. Returns JSON, uses proper HTTP status codes, validates input.
"""

import logging
import pandas as pd
from flask import Blueprint, jsonify, request, session

from database.connection import get_db_connection
from services import recommendation_service, search_service, comparison_service, \
    interaction_service, analytics_service
from services.profile_service import build_preference_profile, make_preference_score_fn
from utils import login_required, admin_required, current_user_id
from werkzeug.security import generate_password_hash, check_password_hash
from datetime import datetime

logger = logging.getLogger("ecommerce_ai")
api_bp = Blueprint("api", __name__, url_prefix="/api")


def _err(message, status=400):
    return jsonify({"error": message}), status


@api_bp.route("/register", methods=["POST"])
def api_register():
    data = request.get_json(silent=True) or {}
    name, email, password = data.get("name"), data.get("email"), data.get("password")
    if not name or not email or not password:
        return _err("name, email, and password are required", 400)
    if len(password) < 6:
        return _err("password must be at least 6 characters", 400)

    conn = get_db_connection()
    try:
        if conn.execute("SELECT user_id FROM users WHERE email=?", (email.lower(),)).fetchone():
            return _err("An account with this email already exists", 409)
        cur = conn.execute(
            "INSERT INTO users (name, email, password_hash, role, created_at) VALUES (?,?,?,?,?)",
            (name, email.lower(), generate_password_hash(password), "user",
             datetime.now().isoformat(timespec="seconds")))
        conn.commit()
        return jsonify({"user_id": cur.lastrowid, "name": name, "email": email.lower()}), 201
    except Exception as e:
        logger.error(f"API register error: {e}")
        return _err("Registration failed", 500)
    finally:
        conn.close()


@api_bp.route("/login", methods=["POST"])
def api_login():
    data = request.get_json(silent=True) or {}
    email, password = data.get("email"), data.get("password")
    if not email or not password:
        return _err("email and password are required", 400)

    conn = get_db_connection()
    try:
        user = conn.execute("SELECT * FROM users WHERE email=?", (email.lower(),)).fetchone()
        if not user or not check_password_hash(user["password_hash"], password):
            return _err("Invalid email or password", 401)
        session["user_id"] = user["user_id"]
        session["user_name"] = user["name"]
        session["role"] = user["role"]
        return jsonify({"user_id": user["user_id"], "name": user["name"], "role": user["role"]})
    finally:
        conn.close()


@api_bp.route("/products", methods=["GET"])
def api_products():
    category = request.args.get("category")
    limit = min(int(request.args.get("limit", 50)), 200)
    conn = get_db_connection()
    try:
        query = "SELECT * FROM products"
        params = []
        if category:
            query += " WHERE category=?"
            params.append(category)
        query += " LIMIT ?"
        params.append(limit)
        rows = conn.execute(query, params).fetchall()
        return jsonify([dict(r) for r in rows])
    finally:
        conn.close()


@api_bp.route("/products/<int:product_id>", methods=["GET"])
def api_product_detail(product_id):
    conn = get_db_connection()
    try:
        row = conn.execute("SELECT * FROM products WHERE product_id=?", (product_id,)).fetchone()
        if not row:
            return _err("Product not found", 404)
        return jsonify(dict(row))
    finally:
        conn.close()


@api_bp.route("/recommendations/<int:user_id>", methods=["GET"])
def api_recommendations(user_id):
    top_k = min(int(request.args.get("top_k", 12)), 50)
    conn = get_db_connection()
    try:
        if not conn.execute("SELECT 1 FROM users WHERE user_id=?", (user_id,)).fetchone():
            return _err("User not found", 404)
    finally:
        conn.close()
    try:
        recs, profile, is_cold = recommendation_service.get_recommendations_for_user(user_id, top_k=top_k)
        return jsonify({"user_id": user_id, "is_cold_start": is_cold,
                         "recommendation_type": "cold_start" if is_cold else "hybrid",
                         "recommendations": recs})
    except Exception as e:
        logger.error(f"API recommendations error: {e}")
        return _err("Failed to generate recommendations", 500)


@api_bp.route("/interactions", methods=["POST"])
@login_required
def api_log_interaction():
    data = request.get_json(silent=True) or {}
    product_id, itype = data.get("product_id"), data.get("interaction_type")
    if not product_id or not itype:
        return _err("product_id and interaction_type are required", 400)
    try:
        interaction_service.log_interaction(current_user_id(), product_id, itype)
        return jsonify({"status": "logged"}), 201
    except ValueError as e:
        return _err(str(e), 400)
    except Exception as e:
        logger.error(f"API interaction error: {e}")
        return _err("Failed to log interaction", 500)


@api_bp.route("/search", methods=["POST"])
def api_search():
    data = request.get_json(silent=True) or {}
    query = data.get("query", "").strip()
    if not query:
        return _err("query is required", 400)
    pref_fn = None
    if current_user_id():
        conn = get_db_connection()
        try:
            products_df = pd.read_sql_query("SELECT * FROM products", conn)
        finally:
            conn.close()
        pref_fn, _ = make_preference_score_fn(current_user_id(), products_df)
    results, parsed = search_service.ai_shopping_assistant_search(query, user_preference_fn=pref_fn)
    return jsonify({"query": query, "parsed_intent": parsed, "results": results})


@api_bp.route("/trending", methods=["GET"])
def api_trending():
    from services.model_registry import get_registry
    limit = min(int(request.args.get("limit", 10)), 50)
    registry = get_registry()
    top_ids = registry["trending_scores"].sort_values(ascending=False).head(limit).index.tolist()
    conn = get_db_connection()
    try:
        placeholders = ",".join("?" * len(top_ids))
        rows = conn.execute(f"SELECT * FROM products WHERE product_id IN ({placeholders})",
                             top_ids).fetchall() if top_ids else []
    finally:
        conn.close()
    by_id = {r["product_id"]: dict(r) for r in rows}
    return jsonify([by_id[pid] for pid in top_ids if pid in by_id])


@api_bp.route("/similar-products/<int:product_id>", methods=["GET"])
def api_similar_products(product_id):
    top_n = min(int(request.args.get("top_n", 6)), 20)
    return jsonify(recommendation_service.get_similar_products(product_id, top_n=top_n))


@api_bp.route("/compare", methods=["POST"])
def api_compare():
    data = request.get_json(silent=True) or {}
    product_ids = data.get("product_ids", [])
    if not isinstance(product_ids, list) or not (2 <= len(product_ids) <= 4):
        return _err("product_ids must be a list of 2-4 product IDs", 400)
    try:
        rows, verdict = comparison_service.compare_products(product_ids)
        return jsonify({"comparison": rows, "verdict": verdict})
    except ValueError as e:
        return _err(str(e), 400)


@api_bp.route("/user/profile", methods=["GET"])
@login_required
def api_user_profile():
    return jsonify(build_preference_profile(current_user_id()))


@api_bp.route("/admin/analytics", methods=["GET"])
@admin_required
def api_admin_analytics():
    return jsonify({
        "sales": analytics_service.sales_analytics(),
        "products": analytics_service.product_analytics(),
        "customers": analytics_service.customer_analytics(),
        "recommendations": analytics_service.recommendation_analytics(),
    })
