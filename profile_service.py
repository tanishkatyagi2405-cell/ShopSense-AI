"""
services/profile_service.py

PERSONAL SHOPPING PROFILE (Feature #3)
-----------------------------------------
Builds a dynamic preference profile purely from a user's own logged
interactions (views, searches, clicks, wishlist, cart, purchases, ratings)
- no hardcoded assumptions. This profile:
  1. is displayed to the user directly (routes/profile page), and
  2. feeds the "preference score" component of the hybrid recommender,
     so recommendations literally use this profile under the hood.
"""

import logging
import numpy as np
import pandas as pd
from database.connection import get_db_connection

logger = logging.getLogger("ecommerce_ai")

# same implicit weighting used by the collaborative model's user-item matrix,
# reused here so "importance" of an action is consistent across the app
ACTION_WEIGHTS = {"view": 1.0, "search": 0.5, "click": 1.5, "wishlist": 3.0,
                   "cart": 4.0, "purchase": 5.0}


def _fetch_user_interaction_products(user_id):
    conn = get_db_connection()
    try:
        query = """
            SELECT i.interaction_type, p.category, p.brand, p.price, i.product_id
            FROM interactions i JOIN products p ON i.product_id = p.product_id
            WHERE i.user_id = ?
        """
        return pd.read_sql_query(query, conn, params=(user_id,))
    finally:
        conn.close()


def build_preference_profile(user_id):
    df = _fetch_user_interaction_products(user_id)

    if df.empty:
        return {
            "has_history": False,
            "preferred_categories": [],
            "preferred_price_range": None,
            "preferred_brands": [],
            "behavior_label": "New Shopper",
            "confidence": 0.0,
            "n_signals": 0,
        }

    df["weight"] = df["interaction_type"].map(ACTION_WEIGHTS).fillna(1.0)

    cat_weight = df.groupby("category")["weight"].sum().sort_values(ascending=False)
    cat_pct = (cat_weight / cat_weight.sum() * 100).round(1)
    preferred_categories = [{"category": c, "percent": float(p)} for c, p in cat_pct.items()]

    brand_weight = df.groupby("brand")["weight"].sum().sort_values(ascending=False)
    preferred_brands = brand_weight.head(3).index.tolist()

    # price range weighted toward higher-intent actions (cart/purchase/wishlist)
    high_intent = df[df.interaction_type.isin(["cart", "purchase", "wishlist"])]
    price_source = high_intent if len(high_intent) >= 3 else df
    p_low, p_high = price_source["price"].quantile([0.15, 0.85]).round(0)

    top_category = cat_pct.index[0]
    top_share = cat_pct.iloc[0]
    if top_share >= 55:
        behavior_label = f"Frequent {top_category} Shopper"
    elif len(cat_pct) >= 3:
        behavior_label = "Diverse / Multi-Category Shopper"
    else:
        behavior_label = f"Occasional {top_category} Shopper"

    n_signals = len(df)
    n_purchase_signals = (df.interaction_type == "purchase").sum()
    # confidence grows with volume and diversity of signal types, capped at 97%
    confidence = min(97.0, 35 + n_signals * 0.8 + n_purchase_signals * 3)

    return {
        "has_history": True,
        "preferred_categories": preferred_categories,
        "preferred_price_range": [float(p_low), float(p_high)],
        "preferred_brands": preferred_brands,
        "behavior_label": behavior_label,
        "confidence": round(confidence, 1),
        "n_signals": int(n_signals),
    }


def make_preference_score_fn(user_id, products_df):
    """
    Returns a function product_id -> [0,1] preference-fit score, used as the
    'preference' component inside the hybrid recommender. Combines category
    match + price-range fit derived from the profile above.
    """
    profile = build_preference_profile(user_id)
    products_lookup = products_df.set_index("product_id")

    if not profile["has_history"]:
        def fn_cold(product_id):
            return 0.0
        return fn_cold, profile

    cat_scores = {c["category"]: c["percent"] / 100.0 for c in profile["preferred_categories"]}
    price_low, price_high = profile["preferred_price_range"] or (0, np.inf)
    preferred_brands = set(profile["preferred_brands"])

    def fn(product_id):
        if product_id not in products_lookup.index:
            return 0.0
        row = products_lookup.loc[product_id]
        cat_score = cat_scores.get(row["category"], 0.0)
        price = row["price"]
        if price_low <= price <= price_high:
            price_score = 1.0
        else:
            span = max(price_high - price_low, 1.0)
            dist = min(abs(price - price_low), abs(price - price_high))
            price_score = max(0.0, 1 - dist / (span * 1.5))
        brand_score = 1.0 if row["brand"] in preferred_brands else 0.0
        return float(0.55 * cat_score + 0.30 * price_score + 0.15 * brand_score)

    return fn, profile
