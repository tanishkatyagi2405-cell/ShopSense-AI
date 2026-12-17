"""
routes/products.py
Home, product listing, product detail, search, AI assistant, compare,
wishlist, cart, orders, and profile pages.
"""

import logging
import pandas as pd
from flask import Blueprint, render_template, request, redirect, url_for, session, flash, jsonify

from database.connection import get_db_connection
from services import interaction_service, recommendation_service, search_service, comparison_service
from services.profile_service import build_preference_profile, make_preference_score_fn
from services.model_registry import get_registry
from utils import login_required, current_user_id

logger = logging.getLogger("ecommerce_ai")
products_bp = Blueprint("products", __name__)


@products_bp.route("/")
def home():
    conn = get_db_connection()
    try:
        products = pd.read_sql_query("SELECT * FROM products", conn)
    finally:
        conn.close()

    registry = get_registry()
    trending = registry["trending_scores"].sort_values(ascending=False).head(8)
    trending_products = products[products.product_id.isin(trending.index)].to_dict("records")

    popular = registry["popularity_scores"].sort_values(ascending=False).head(8)
    popular_products = products[products.product_id.isin(popular.index)].to_dict("records")

    recs, profile, is_cold = (None, None, None)
    if current_user_id():
        try:
            recs, profile, is_cold = recommendation_service.get_recommendations_for_user(
                current_user_id(), top_k=8)
        except Exception as e:
            logger.error(f"Failed to build homepage recommendations: {e}")
            recs = []

    return render_template("home.html", trending=trending_products, popular=popular_products,
                            recommendations=recs, is_cold_start=is_cold)


@products_bp.route("/products")
def product_list():
    category = request.args.get("category")
    sort_by = request.args.get("sort", "relevance")

    conn = get_db_connection()
    try:
        products = pd.read_sql_query("SELECT * FROM products", conn)
    finally:
        conn.close()

    if category:
        products = products[products.category == category]

    if sort_by == "price_low":
        products = products.sort_values("price")
    elif sort_by == "price_high":
        products = products.sort_values("price", ascending=False)
    elif sort_by == "rating":
        products = products.sort_values("rating", ascending=False)

    categories = sorted(pd.read_sql_query("SELECT DISTINCT category FROM products",
                                           get_db_connection())["category"].tolist())
    return render_template("products.html", products=products.to_dict("records"),
                            categories=categories, selected_category=category, sort_by=sort_by)


@products_bp.route("/product/<int:product_id>")
def product_detail(product_id):
    conn = get_db_connection()
    try:
        product = conn.execute("SELECT * FROM products WHERE product_id=?", (product_id,)).fetchone()
        reviews = conn.execute(
            "SELECT r.*, u.name FROM reviews r JOIN users u ON r.user_id=u.user_id "
            "WHERE r.product_id=? ORDER BY r.created_at DESC LIMIT 10", (product_id,)).fetchall()
    finally:
        conn.close()

    if not product:
        flash("Product not found.", "error")
        return redirect(url_for("products.product_list"))

    if current_user_id():
        try:
            interaction_service.log_interaction(current_user_id(), product_id, "view")
            recommendation_service.mark_recommendation_clicked(current_user_id(), product_id)
        except Exception as e:
            logger.error(f"Failed to log view interaction: {e}")

    similar = recommendation_service.get_similar_products(product_id, top_n=6)
    fbt = recommendation_service.get_frequently_bought_together(product_id, top_n=4)

    why_reasons = None
    components = {"content": 0, "collaborative": 0, "preference": 0, "popularity": 0, "trending": 0}
    if current_user_id():
        from services.explanation_service import explain_recommendation
        registry = get_registry()
        components["popularity"] = float(registry["popularity_scores"].get(product_id, 0))
        components["trending"] = float(registry["trending_scores"].get(product_id, 0))
        pref_fn, profile = make_preference_score_fn(current_user_id(),
                                                      pd.DataFrame([dict(product)]))
        components["preference"] = pref_fn(product_id)
        _, why_reasons = explain_recommendation(dict(product), components, profile)

    in_wishlist = False
    if current_user_id():
        conn = get_db_connection()
        try:
            row = conn.execute(
                "SELECT 1 FROM interactions WHERE user_id=? AND product_id=? AND interaction_type='wishlist'",
                (current_user_id(), product_id)).fetchone()
            in_wishlist = row is not None
        finally:
            conn.close()

    return render_template("product_detail.html", product=dict(product), reviews=[dict(r) for r in reviews],
                            similar=similar, fbt=fbt, why_reasons=why_reasons, in_wishlist=in_wishlist)


@products_bp.route("/search")
def search():
    query = request.args.get("q", "").strip()
    results, parsed = [], None
    if query:
        pref_fn = None
        if current_user_id():
            conn = get_db_connection()
            try:
                products_df = pd.read_sql_query("SELECT * FROM products", conn)
            finally:
                conn.close()
            pref_fn, _ = make_preference_score_fn(current_user_id(), products_df)

        results, parsed = search_service.ai_shopping_assistant_search(query, user_preference_fn=pref_fn)

        if current_user_id() and results:
            try:
                interaction_service.log_interaction(current_user_id(), results[0]["product_id"], "search")
            except Exception:
                pass

    return render_template("search.html", query=query, results=results, parsed=parsed)


@products_bp.route("/assistant", methods=["GET", "POST"])
def assistant():
    results, parsed, query = [], None, ""
    if request.method == "POST":
        query = request.form.get("query", "").strip()
        pref_fn = None
        if current_user_id():
            conn = get_db_connection()
            try:
                products_df = pd.read_sql_query("SELECT * FROM products", conn)
            finally:
                conn.close()
            pref_fn, _ = make_preference_score_fn(current_user_id(), products_df)
        if query:
            results, parsed = search_service.ai_shopping_assistant_search(query, user_preference_fn=pref_fn)
    return render_template("assistant.html", query=query, results=results, parsed=parsed)


@products_bp.route("/compare")
def compare():
    ids_param = request.args.get("ids", "")
    product_ids = [int(x) for x in ids_param.split(",") if x.strip().isdigit()]
    rows, verdict = [], None
    error = None
    if product_ids:
        try:
            rows, verdict = comparison_service.compare_products(product_ids)
        except ValueError as e:
            error = str(e)

    conn = get_db_connection()
    try:
        all_products = pd.read_sql_query("SELECT product_id, product_name, category FROM products", conn)
    finally:
        conn.close()

    return render_template("compare.html", rows=rows, verdict=verdict, error=error,
                            all_products=all_products.to_dict("records"), selected_ids=product_ids)


# ---------------- Wishlist / Cart / Orders / Profile (require login) ----------------

@products_bp.route("/wishlist")
@login_required
def wishlist():
    items = interaction_service.get_wishlist(current_user_id())
    return render_template("wishlist.html", items=items)


@products_bp.route("/wishlist/toggle/<int:product_id>", methods=["POST"])
@login_required
def wishlist_toggle(product_id):
    added = interaction_service.toggle_wishlist(current_user_id(), product_id)
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify({"added": added})
    flash("Added to wishlist." if added else "Removed from wishlist.", "success")
    return redirect(request.referrer or url_for("products.home"))


@products_bp.route("/cart")
@login_required
def cart():
    items = interaction_service.get_cart(current_user_id())
    total = sum(i["price"] for i in items)
    return render_template("cart.html", items=items, total=total)


@products_bp.route("/cart/add/<int:product_id>", methods=["POST"])
@login_required
def cart_add(product_id):
    interaction_service.add_to_cart(current_user_id(), product_id)
    flash("Added to cart.", "success")
    return redirect(request.referrer or url_for("products.home"))


@products_bp.route("/cart/remove/<int:product_id>", methods=["POST"])
@login_required
def cart_remove(product_id):
    interaction_service.remove_from_cart(current_user_id(), product_id)
    flash("Removed from cart.", "success")
    return redirect(url_for("products.cart"))


@products_bp.route("/checkout", methods=["POST"])
@login_required
def checkout():
    items = interaction_service.get_cart(current_user_id())
    if not items:
        flash("Your cart is empty.", "error")
        return redirect(url_for("products.cart"))
    product_ids = [i["product_id"] for i in items]
    try:
        order_id, total = interaction_service.checkout(current_user_id(), product_ids)
        flash(f"Order #{order_id} placed successfully! Total: ₹{total:,.2f}", "success")
    except Exception as e:
        logger.error(f"Checkout failed: {e}")
        flash("Checkout failed. Please try again.", "error")
    return redirect(url_for("products.orders"))


@products_bp.route("/orders")
@login_required
def orders():
    order_list = interaction_service.get_orders(current_user_id())
    return render_template("orders.html", orders=order_list)


@products_bp.route("/rate/<int:product_id>", methods=["POST"])
@login_required
def rate_product(product_id):
    rating = int(request.form.get("rating", 5))
    review_text = request.form.get("review_text", "")
    interaction_service.add_rating(current_user_id(), product_id, rating, review_text)
    flash("Thanks for your review!", "success")
    return redirect(url_for("products.product_detail", product_id=product_id))


@products_bp.route("/profile")
@login_required
def profile():
    profile_data = build_preference_profile(current_user_id())
    conn = get_db_connection()
    try:
        user = conn.execute("SELECT * FROM users WHERE user_id=?", (current_user_id(),)).fetchone()
    finally:
        conn.close()
    return render_template("profile.html", profile=profile_data, user=dict(user))


@products_bp.route("/recommendations")
@login_required
def recommendations_page():
    recs, profile, is_cold = recommendation_service.get_recommendations_for_user(
        current_user_id(), top_k=16)
    return render_template("recommendations.html", recommendations=recs, profile=profile, is_cold_start=is_cold)
