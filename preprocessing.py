"""
ml/preprocessing.py
Loads data from the database into pandas DataFrames and performs the
cleaning / feature-engineering steps used by every downstream model.

Pipeline stage: Raw Dataset -> Data Cleaning -> Missing Value Treatment ->
Duplicate Removal -> Outlier Analysis -> Feature Engineering
"""

import logging
import numpy as np
import pandas as pd
from database.connection import get_db_connection

logger = logging.getLogger("ecommerce_ai")


def load_tables():
    """Pull the core tables straight from the database (single source of truth)."""
    conn = get_db_connection()
    try:
        products = pd.read_sql_query("SELECT * FROM products", conn)
        users = pd.read_sql_query("SELECT * FROM users WHERE role='user'", conn)
        interactions = pd.read_sql_query("SELECT * FROM interactions", conn)
        reviews = pd.read_sql_query("SELECT * FROM reviews", conn)
        orders = pd.read_sql_query("SELECT * FROM orders", conn)
        order_items = pd.read_sql_query("SELECT * FROM order_items", conn)
        user_interests = pd.read_sql_query("SELECT * FROM user_interests", conn)
    finally:
        conn.close()
    return products, users, interactions, reviews, orders, order_items, user_interests


def clean_products(products: pd.DataFrame) -> pd.DataFrame:
    """Data Cleaning + Missing Value Treatment + Duplicate Removal + Outlier handling."""
    df = products.copy()

    before = len(df)
    df = df.drop_duplicates(subset="product_id")
    if len(df) != before:
        logger.info(f"Removed {before - len(df)} duplicate product rows.")

    # Missing value treatment
    df["description"] = df["description"].fillna("")
    df["brand"] = df["brand"].fillna("Unknown")
    df["rating"] = df["rating"].fillna(df["rating"].median())
    df["stock"] = df["stock"].fillna(0)

    # Outlier handling on price: clip to the 1st-99th percentile per category
    # (keeps genuinely premium items, removes data-entry style extreme outliers)
    lo = df.groupby("category")["price"].transform(lambda s: s.quantile(0.01))
    hi = df.groupby("category")["price"].transform(lambda s: s.quantile(0.99))
    df["price"] = df["price"].clip(lower=lo, upper=hi)
    df["rating"] = df["rating"].clip(1.0, 5.0)
    return df.reset_index(drop=True)


def clean_interactions(interactions: pd.DataFrame) -> pd.DataFrame:
    df = interactions.copy()
    before = len(df)
    df = df.drop_duplicates()
    if len(df) != before:
        logger.info(f"Removed {before - len(df)} duplicate interaction rows.")
    df = df.dropna(subset=["user_id", "product_id", "interaction_type"])
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])
    return df.reset_index(drop=True)


# Implicit-feedback weights: how strongly each interaction type signals interest.
# This is the standard approach for turning mixed clickstream signals into a
# single numeric "affinity" usable for collaborative filtering.
INTERACTION_WEIGHTS = {
    "view": 1.0,
    "search": 0.5,
    "click": 1.5,
    "wishlist": 3.0,
    "cart": 4.0,
    "purchase": 5.0,
    "rating": 0.0,  # rating handled separately (explicit feedback, see build_user_item_matrix)
}


def build_user_item_matrix(interactions: pd.DataFrame, reviews: pd.DataFrame,
                            users: pd.DataFrame, products: pd.DataFrame) -> pd.DataFrame:
    """
    Builds a dense user-item AFFINITY matrix combining implicit signals
    (weighted interaction counts) with explicit signals (star ratings).
    Rows = user_id, columns = product_id, values = affinity score (0+).
    """
    inter = interactions[interactions.interaction_type != "rating"].copy()
    inter["weight"] = inter["interaction_type"].map(INTERACTION_WEIGHTS)
    implicit = inter.groupby(["user_id", "product_id"])["weight"].sum().reset_index()

    explicit = reviews.groupby(["user_id", "product_id"])["rating"].mean().reset_index()
    explicit["weight"] = explicit["rating"] * 1.2  # scale explicit ratings comparably to implicit sums

    combined = pd.concat([
        implicit[["user_id", "product_id", "weight"]],
        explicit[["user_id", "product_id", "weight"]]
    ])
    combined = combined.groupby(["user_id", "product_id"])["weight"].sum().reset_index()

    matrix = combined.pivot_table(index="user_id", columns="product_id",
                                   values="weight", fill_value=0.0)
    return matrix


def run_preprocessing():
    """Full preprocessing entry point used by ml/train_models.py."""
    products, users, interactions, reviews, orders, order_items, user_interests = load_tables()
    products = clean_products(products)
    interactions = clean_interactions(interactions)
    logger.info(f"Preprocessing complete: {len(products)} products, {len(users)} users, "
                f"{len(interactions)} clean interactions.")
    return products, users, interactions, reviews, orders, order_items, user_interests
