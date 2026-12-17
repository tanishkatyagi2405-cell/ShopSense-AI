"""
routes/auth.py
Registration, login, logout, and the cold-start onboarding interest form.
"""

import logging
from datetime import datetime
from flask import Blueprint, render_template, request, redirect, url_for, session, flash
from werkzeug.security import generate_password_hash, check_password_hash

from database.connection import get_db_connection

logger = logging.getLogger("ecommerce_ai")
auth_bp = Blueprint("auth", __name__)

CATEGORIES = ["Electronics", "Fashion", "Books", "Home & Kitchen", "Sports", "Beauty", "Accessories"]


@auth_bp.route("/register", methods=["GET", "POST"])
def register():
    if request.method == "GET":
        return render_template("register.html")

    name = request.form.get("name", "").strip()
    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")

    if not name or not email or not password:
        flash("All fields are required.", "error")
        return render_template("register.html")
    if len(password) < 6:
        flash("Password must be at least 6 characters.", "error")
        return render_template("register.html")

    conn = get_db_connection()
    try:
        existing = conn.execute("SELECT user_id FROM users WHERE email=?", (email,)).fetchone()
        if existing:
            flash("An account with this email already exists.", "error")
            return render_template("register.html")

        password_hash = generate_password_hash(password)
        cur = conn.execute(
            "INSERT INTO users (name, email, password_hash, role, created_at) VALUES (?,?,?,?,?)",
            (name, email, password_hash, "user", datetime.now().isoformat(timespec="seconds")))
        conn.commit()
        user_id = cur.lastrowid
        logger.info(f"New user registered: {email} (id={user_id})")

        session["user_id"] = user_id
        session["user_name"] = name
        session["role"] = "user"
        return redirect(url_for("auth.onboarding"))
    except Exception as e:
        logger.error(f"Registration failed: {e}")
        flash("Something went wrong during registration. Please try again.", "error")
        return render_template("register.html")
    finally:
        conn.close()


@auth_bp.route("/onboarding", methods=["GET", "POST"])
def onboarding():
    if "user_id" not in session:
        return redirect(url_for("auth.login"))

    if request.method == "GET":
        return render_template("onboarding.html", categories=CATEGORIES)

    selected = request.form.getlist("interests")
    conn = get_db_connection()
    try:
        for cat in selected:
            if cat in CATEGORIES:
                conn.execute(
                    "INSERT OR IGNORE INTO user_interests (user_id, category) VALUES (?,?)",
                    (session["user_id"], cat))
        conn.commit()
    finally:
        conn.close()
    flash("Preferences saved! Here's your personalized homepage.", "success")
    return redirect(url_for("products.home"))


@auth_bp.route("/login", methods=["GET", "POST"])
def login():
    if request.method == "GET":
        return render_template("login.html")

    email = request.form.get("email", "").strip().lower()
    password = request.form.get("password", "")

    conn = get_db_connection()
    try:
        user = conn.execute("SELECT * FROM users WHERE email=?", (email,)).fetchone()
        if not user or not check_password_hash(user["password_hash"], password):
            logger.warning(f"Failed login attempt for email={email}")
            flash("Invalid email or password.", "error")
            return render_template("login.html")

        session["user_id"] = user["user_id"]
        session["user_name"] = user["name"]
        session["role"] = user["role"]
        logger.info(f"User logged in: {email} (id={user['user_id']}, role={user['role']})")

        if user["role"] == "admin":
            return redirect(url_for("admin.dashboard"))
        return redirect(url_for("products.home"))
    except Exception as e:
        logger.error(f"Login error: {e}")
        flash("Something went wrong. Please try again.", "error")
        return render_template("login.html")
    finally:
        conn.close()


@auth_bp.route("/logout")
def logout():
    session.clear()
    return redirect(url_for("auth.login"))
