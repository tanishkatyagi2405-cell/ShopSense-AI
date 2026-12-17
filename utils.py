"""
utils.py
Small shared helpers used across routes.
"""

import logging
from functools import wraps
from flask import session, redirect, url_for, flash, jsonify, request

logger = logging.getLogger("ecommerce_ai")


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            if request.path.startswith("/api/"):
                return jsonify({"error": "Authentication required"}), 401
            flash("Please log in to continue.", "error")
            return redirect(url_for("auth.login"))
        return view(*args, **kwargs)
    return wrapped


def admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            flash("Please log in to continue.", "error")
            return redirect(url_for("auth.login"))
        if session.get("role") != "admin":
            logger.warning(f"Unauthorized admin access attempt by user_id={session.get('user_id')}")
            flash("Admin access required.", "error")
            return redirect(url_for("products.home"))
        return view(*args, **kwargs)
    return wrapped


def current_user_id():
    return session.get("user_id")
