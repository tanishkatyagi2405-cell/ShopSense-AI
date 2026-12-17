"""
services/interaction_service.py
Central place that writes to the `interactions` table (views, searches,
clicks, wishlist, cart, purchase, rating) and derives orders/reviews from
purchase + rating events. Every user action that should influence future
recommendations flows through log_interaction().
"""

import logging
from datetime import datetime
from database.connection import get_db_connection

logger = logging.getLogger("ecommerce_ai")

VALID_TYPES = {"view", "search", "click", "wishlist", "cart", "purchase", "rating"}


def log_interaction(user_id, product_id, interaction_type):
    if interaction_type not in VALID_TYPES:
        raise ValueError(f"Invalid interaction_type: {interaction_type}")
    conn = get_db_connection()
    try:
        conn.execute(
            "INSERT INTO interactions (user_id, product_id, interaction_type, timestamp) VALUES (?,?,?,?)",
            (user_id, product_id, interaction_type, datetime.now().isoformat(timespec="seconds"))
        )
        conn.commit()
        logger.info(f"interaction logged: user={user_id} product={product_id} type={interaction_type}")
    except Exception as e:
        logger.error(f"Failed to log interaction: {e}")
        raise
    finally:
        conn.close()


def toggle_wishlist(user_id, product_id):
    conn = get_db_connection()
    try:
        existing = conn.execute(
            "SELECT interaction_id FROM interactions WHERE user_id=? AND product_id=? "
            "AND interaction_type='wishlist'", (user_id, product_id)).fetchone()
        if existing:
            conn.execute("DELETE FROM interactions WHERE interaction_id=?", (existing["interaction_id"],))
            conn.commit()
            return False  # removed
        conn.execute(
            "INSERT INTO interactions (user_id, product_id, interaction_type, timestamp) VALUES (?,?,?,?)",
            (user_id, product_id, "wishlist", datetime.now().isoformat(timespec="seconds")))
        conn.commit()
        return True  # added
    finally:
        conn.close()


def get_wishlist(user_id):
    conn = get_db_connection()
    try:
        rows = conn.execute(
            "SELECT p.* FROM interactions i JOIN products p ON i.product_id=p.product_id "
            "WHERE i.user_id=? AND i.interaction_type='wishlist' ORDER BY i.timestamp DESC",
            (user_id,)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def add_to_cart(user_id, product_id):
    log_interaction(user_id, product_id, "cart")


def get_cart(user_id):
    """Cart = products with a 'cart' interaction that have not yet been purchased in a later event."""
    conn = get_db_connection()
    try:
        rows = conn.execute(
            "SELECT p.*, MAX(i.timestamp) as added_at FROM interactions i "
            "JOIN products p ON i.product_id = p.product_id "
            "WHERE i.user_id=? AND i.interaction_type='cart' "
            "AND i.product_id NOT IN ("
            "  SELECT product_id FROM interactions WHERE user_id=? AND interaction_type='purchase'"
            ") GROUP BY p.product_id ORDER BY added_at DESC", (user_id, user_id)).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def remove_from_cart(user_id, product_id):
    conn = get_db_connection()
    try:
        conn.execute(
            "DELETE FROM interactions WHERE user_id=? AND product_id=? AND interaction_type='cart'",
            (user_id, product_id))
        conn.commit()
    finally:
        conn.close()


def checkout(user_id, product_ids):
    """Creates an order from the given products (simplified checkout for demo purposes)."""
    conn = get_db_connection()
    try:
        placeholders = ",".join("?" * len(product_ids))
        rows = conn.execute(
            f"SELECT product_id, price FROM products WHERE product_id IN ({placeholders})",
            product_ids).fetchall()
        price_map = {r["product_id"]: r["price"] for r in rows}
        total = sum(price_map.get(pid, 0) for pid in product_ids)
        now = datetime.now().isoformat(timespec="seconds")

        cur = conn.execute(
            "INSERT INTO orders (user_id, total_amount, order_date, status) VALUES (?,?,?,?)",
            (user_id, total, now, "processing"))
        order_id = cur.lastrowid

        for pid in product_ids:
            conn.execute(
                "INSERT INTO order_items (order_id, product_id, quantity, price) VALUES (?,?,1,?)",
                (order_id, pid, price_map.get(pid, 0)))
            conn.execute(
                "INSERT INTO interactions (user_id, product_id, interaction_type, timestamp) VALUES (?,?,?,?)",
                (user_id, pid, "purchase", now))
            # clear from cart
            conn.execute(
                "DELETE FROM interactions WHERE user_id=? AND product_id=? AND interaction_type='cart'",
                (user_id, pid))
        conn.commit()
        logger.info(f"Order {order_id} created for user {user_id}: {len(product_ids)} items, total={total}")
        return order_id, total
    except Exception as e:
        conn.rollback()
        logger.error(f"Checkout failed for user {user_id}: {e}")
        raise
    finally:
        conn.close()


def add_rating(user_id, product_id, rating, review_text=""):
    conn = get_db_connection()
    try:
        now = datetime.now().isoformat(timespec="seconds")
        conn.execute(
            "INSERT INTO reviews (user_id, product_id, rating, review_text, created_at) VALUES (?,?,?,?,?)",
            (user_id, product_id, rating, review_text, now))
        conn.execute(
            "INSERT INTO interactions (user_id, product_id, interaction_type, timestamp) VALUES (?,?,?,?)",
            (user_id, product_id, "rating", now))
        # keep product.rating roughly in sync for immediate UI feedback
        avg = conn.execute(
            "SELECT AVG(rating) a FROM reviews WHERE product_id=?", (product_id,)).fetchone()["a"]
        conn.execute("UPDATE products SET rating=? WHERE product_id=?", (round(avg, 1), product_id))
        conn.commit()
    finally:
        conn.close()


def get_orders(user_id):
    conn = get_db_connection()
    try:
        orders = conn.execute(
            "SELECT * FROM orders WHERE user_id=? ORDER BY order_date DESC", (user_id,)).fetchall()
        result = []
        for o in orders:
            items = conn.execute(
                "SELECT oi.*, p.product_name, p.image_url FROM order_items oi "
                "JOIN products p ON oi.product_id = p.product_id WHERE oi.order_id=?",
                (o["order_id"],)).fetchall()
            od = dict(o)
            od["line_items"] = [dict(i) for i in items]
            result.append(od)
        return result
    finally:
        conn.close()
