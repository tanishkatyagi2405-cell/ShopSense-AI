"""
database/seed.py
Loads the generated CSVs (data/processed/) into the database, and creates
a bootstrap admin account + one demo user with a known password so the
project can be demonstrated immediately after setup.
"""

import os
import random
import logging
import pandas as pd
from werkzeug.security import generate_password_hash

from config import config
from database.connection import get_db_connection, init_db, table_is_empty

logger = logging.getLogger("ecommerce_ai")
PROCESSED = config.DATA_PROCESSED

DEMO_PASSWORD = "Demo@1234"


def seed_database(force=False):
    init_db()
    if not force and not table_is_empty("products"):
        logger.info("Database already seeded - skipping (use force=True to reseed).")
        return

    conn = get_db_connection()
    cur = conn.cursor()
    try:
        # wipe existing (idempotent reseed)
        for t in ["recommendations", "reviews", "order_items", "orders",
                  "interactions", "user_interests", "products", "users"]:
            cur.execute(f"DELETE FROM {t}")

        products = pd.read_csv(f"{PROCESSED}/products.csv")
        users = pd.read_csv(f"{PROCESSED}/users.csv")
        interactions = pd.read_csv(f"{PROCESSED}/interactions.csv")
        orders = pd.read_csv(f"{PROCESSED}/orders.csv")
        order_items = pd.read_csv(f"{PROCESSED}/order_items.csv")
        reviews = pd.read_csv(f"{PROCESSED}/reviews.csv")

        # --- products ---
        cur.executemany(
            "INSERT INTO products (product_id, product_name, category, subcategory, "
            "brand, price, rating, description, stock, image_url) "
            "VALUES (?,?,?,?,?,?,?,?,?,?)",
            products[["product_id", "product_name", "category", "subcategory", "brand",
                      "price", "rating", "description", "stock", "image_url"]].itertuples(index=False, name=None)
        )

        # --- users (synthetic users get a shared demo password; admin gets its own) ---
        demo_hash = generate_password_hash(DEMO_PASSWORD)
        user_rows = []
        for _, u in users.iterrows():
            user_rows.append((int(u.user_id), u["name"], u.email, demo_hash, "user", u.created_at))
        cur.executemany(
            "INSERT INTO users (user_id, name, email, password_hash, role, created_at) VALUES (?,?,?,?,?,?)",
            user_rows
        )

        admin_hash = generate_password_hash(config.ADMIN_PASSWORD)
        cur.execute(
            "INSERT INTO users (name, email, password_hash, role, created_at) VALUES (?,?,?,?,datetime('now'))",
            ("Platform Admin", config.ADMIN_EMAIL, admin_hash, "admin")
        )

        # --- user_interests: reconstruct plausible interests from each user's early interactions ---
        rng = random.Random(42)
        cats = products.category.unique().tolist()
        for uid in users.user_id.tolist():
            n = rng.choice([1, 2, 2, 3])
            for c in rng.sample(cats, n):
                cur.execute("INSERT OR IGNORE INTO user_interests (user_id, category) VALUES (?,?)", (int(uid), c))

        # --- interactions ---
        cur.executemany(
            "INSERT INTO interactions (interaction_id, user_id, product_id, interaction_type, timestamp) "
            "VALUES (?,?,?,?,?)",
            interactions[["interaction_id", "user_id", "product_id", "interaction_type", "timestamp"]]
            .itertuples(index=False, name=None)
        )

        # --- orders / order_items ---
        cur.executemany(
            "INSERT INTO orders (order_id, user_id, total_amount, order_date, status) VALUES (?,?,?,?,?)",
            orders[["order_id", "user_id", "total_amount", "order_date", "status"]].itertuples(index=False, name=None)
        )
        cur.executemany(
            "INSERT INTO order_items (order_item_id, order_id, product_id, quantity, price) VALUES (?,?,?,?,?)",
            order_items[["order_item_id", "order_id", "product_id", "quantity", "price"]]
            .itertuples(index=False, name=None)
        )

        # --- reviews ---
        cur.executemany(
            "INSERT INTO reviews (review_id, user_id, product_id, rating, review_text, created_at) "
            "VALUES (?,?,?,?,?,?)",
            reviews[["review_id", "user_id", "product_id", "rating", "review_text", "created_at"]]
            .itertuples(index=False, name=None)
        )

        conn.commit()
        logger.info("Database seeded successfully.")
        print(f"Seeded: {len(products)} products, {len(users)} users, {len(interactions)} interactions, "
              f"{len(orders)} orders, {len(reviews)} reviews.")
        print(f"Demo user login: any user{{1..{len(users)}}}@example.com / password: {DEMO_PASSWORD}")
        print(f"Admin login: {config.ADMIN_EMAIL} / password: {config.ADMIN_PASSWORD}")
    except Exception as e:
        conn.rollback()
        logger.error(f"Seeding failed: {e}")
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    seed_database(force=True)
