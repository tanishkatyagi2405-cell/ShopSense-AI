"""
services/recommendation_service.py

Orchestrates: cold-start detection -> hybrid engine -> explanation engine ->
logging impressions to the `recommendations` table (used later by the
admin's Recommendation Analytics panel).

COLD-START STRATEGY (Feature #4)
------------------------------------
A user is treated as "cold" when they have fewer than COLD_START_THRESHOLD
logged interactions. For cold users we cannot trust content/collaborative
scores (too little/no signal), so we recommend using:
  1. onboarding interests (user_interests table, chosen at registration)
  2. popularity score
  3. trending score
...and skip the content/collaborative components entirely rather than
letting near-empty signals distort the ranking.
"""

import logging
import pandas as pd
from datetime import datetime

from database.connection import get_db_connection
from ml.hybrid import HybridRecommender
from services.model_registry import get_registry
from services.profile_service import make_preference_score_fn, build_preference_profile
from services.explanation_service import explain_recommendation

logger = logging.getLogger("ecommerce_ai")

COLD_START_THRESHOLD = 5


def _get_products_df():
    conn = get_db_connection()
    try:
        return pd.read_sql_query("SELECT * FROM products", conn)
    finally:
        conn.close()


def _user_interaction_count(user_id):
    conn = get_db_connection()
    try:
        cur = conn.execute("SELECT COUNT(*) c FROM interactions WHERE user_id=?", (user_id,))
        return cur.fetchone()["c"]
    finally:
        conn.close()


def _user_onboarding_interests(user_id):
    conn = get_db_connection()
    try:
        rows = conn.execute("SELECT category FROM user_interests WHERE user_id=?", (user_id,)).fetchall()
        return [r["category"] for r in rows]
    finally:
        conn.close()


def _user_seed_products(user_id, limit=25):
    """Recently viewed / clicked / purchased / wishlisted products - drives the content-based component."""
    conn = get_db_connection()
    try:
        rows = conn.execute(
            "SELECT product_id FROM interactions WHERE user_id=? "
            "AND interaction_type IN ('view','click','purchase','wishlist','cart') "
            "ORDER BY timestamp DESC LIMIT ?", (user_id, limit)
        ).fetchall()
        return [r["product_id"] for r in rows]
    finally:
        conn.close()


def _already_purchased(user_id):
    conn = get_db_connection()
    try:
        rows = conn.execute(
            "SELECT DISTINCT product_id FROM interactions WHERE user_id=? AND interaction_type='purchase'",
            (user_id,)).fetchall()
        return {r["product_id"] for r in rows}
    finally:
        conn.close()


def _log_recommendations(user_id, recs, rec_type):
    conn = get_db_connection()
    try:
        now = datetime.now().isoformat(timespec="seconds")
        conn.executemany(
            "INSERT INTO recommendations (user_id, product_id, score, recommendation_type, explanation, created_at) "
            "VALUES (?,?,?,?,?,?)",
            [(user_id, r["product_id"], r["score"], rec_type, r["explanation"], now) for r in recs]
        )
        conn.commit()
    except Exception as e:
        logger.error(f"Failed to log recommendation impressions: {e}")
    finally:
        conn.close()


def get_recommendations_for_user(user_id, top_k=12, exclude_purchased=True):
    products_df = _get_products_df()
    products_lookup = products_df.set_index("product_id")
    registry = get_registry()

    n_interactions = _user_interaction_count(user_id)
    is_cold = n_interactions < COLD_START_THRESHOLD

    exclude_ids = _already_purchased(user_id) if exclude_purchased else set()
    preference_fn, profile = make_preference_score_fn(user_id, products_df)

    if is_cold:
        recs, rec_type = _cold_start_recommend(user_id, products_df, registry, top_k, exclude_ids)
    else:
        seeds = _user_seed_products(user_id)
        engine = HybridRecommender(
            content_model=registry["content_model"],
            collaborative_model=registry["collaborative_model"],
            popularity_scores=registry["popularity_scores"],
            trending_scores=registry["trending_scores"],
        )
        scored = engine.recommend_for_user(
            user_id=user_id, seed_product_ids=seeds, preference_score_fn=preference_fn,
            top_k=top_k, exclude_ids=exclude_ids,
        )
        recs = []
        for pid, score, components in scored:
            product = products_lookup.loc[pid].to_dict()
            product["product_id"] = pid
            short, reasons = explain_recommendation(product, components, profile, is_cold_start=False)
            recs.append({
                "product_id": pid, "score": round(score, 4), "explanation": short,
                "reasons": reasons, "components": {k: round(v, 3) for k, v in components.items()},
            })
        rec_type = "hybrid"

    _log_recommendations(user_id, recs, rec_type)

    for r in recs:
        prod = products_lookup.loc[r["product_id"]].to_dict()
        r.update({
            "product_name": prod["product_name"], "category": prod["category"],
            "brand": prod["brand"], "price": prod["price"], "rating": prod["rating"],
            "image_url": prod["image_url"], "stock": prod["stock"],
        })
    return recs, profile, is_cold


def _cold_start_recommend(user_id, products_df, registry, top_k, exclude_ids):
    interests = _user_onboarding_interests(user_id)
    pop = registry["popularity_scores"]
    trend = registry["trending_scores"]

    combined = (0.55 * pop.reindex(products_df.product_id, fill_value=0) +
                0.45 * trend.reindex(products_df.product_id, fill_value=0))
    combined.index = products_df.product_id

    products_lookup = products_df.set_index("product_id")
    scored = []
    for pid, base_score in combined.items():
        if pid in exclude_ids:
            continue
        cat = products_lookup.loc[pid, "category"]
        interest_boost = 0.35 if cat in interests else 0.0
        scored.append((pid, float(base_score) + interest_boost,
                        {"popularity": float(pop.get(pid, 0)), "trending": float(trend.get(pid, 0)),
                         "content": 0.0, "collaborative": 0.0, "preference": interest_boost}))

    scored.sort(key=lambda x: x[1], reverse=True)
    top = scored[:top_k]

    recs = []
    profile_stub = {"preferred_categories": [{"category": c, "percent": 100 / max(len(interests), 1)}
                                              for c in interests], "preferred_price_range": None,
                     "preferred_brands": []}
    for pid, score, components in top:
        product = products_lookup.loc[pid].to_dict()
        product["product_id"] = pid
        short, reasons = explain_recommendation(product, components, profile_stub, is_cold_start=True)
        recs.append({
            "product_id": pid, "score": round(score, 4), "explanation": short,
            "reasons": reasons, "components": {k: round(v, 3) for k, v in components.items()},
        })
    return recs, "cold_start"


def get_similar_products(product_id, top_n=6):
    registry = get_registry()
    content_model = registry["content_model"]
    products_df = _get_products_df().set_index("product_id")
    results = content_model.similar_products(product_id, top_n=top_n)
    out = []
    for pid, sim in results:
        if pid not in products_df.index:
            continue
        p = products_df.loc[pid].to_dict()
        p["product_id"] = pid
        p["similarity"] = round(sim, 3)
        out.append(p)
    return out


def get_frequently_bought_together(product_id, top_n=4):
    registry = get_registry()
    associations = registry["associations"]
    products_df = _get_products_df().set_index("product_id")
    from ml.association import frequently_bought_with
    pairs = frequently_bought_with(associations, product_id, top_n=top_n)
    out = []
    for pid, lift, co_count in pairs:
        if pid not in products_df.index:
            continue
        p = products_df.loc[pid].to_dict()
        p["product_id"] = pid
        p["lift"] = round(lift, 2)
        p["co_purchase_count"] = co_count
        out.append(p)
    return out


def mark_recommendation_clicked(user_id, product_id):
    conn = get_db_connection()
    try:
        conn.execute(
            "UPDATE recommendations SET clicked=1 WHERE recommendation_id = ("
            "  SELECT recommendation_id FROM recommendations "
            "  WHERE user_id=? AND product_id=? ORDER BY created_at DESC LIMIT 1)",
            (user_id, product_id))
        conn.commit()
    finally:
        conn.close()
