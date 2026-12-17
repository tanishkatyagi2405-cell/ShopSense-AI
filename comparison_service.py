"""
services/comparison_service.py

AI PRODUCT COMPARISON (Feature #6)
--------------------------------------
Builds a side-by-side comparison table for 2-4 products and a generated
"AI Verdict" - a rule-based scoring summary (transparent, not a black box)
that weighs price (lower is better within same category), rating, and each
product's own hybrid-style desirability score (popularity + trending),
then explains, in the SAME sentence structure every time, exactly which
attributes drove the recommendation - real numbers, not canned text.
"""

import pandas as pd
from database.connection import get_db_connection
from services.model_registry import get_registry


def _load_products(product_ids):
    conn = get_db_connection()
    try:
        placeholders = ",".join("?" * len(product_ids))
        return pd.read_sql_query(
            f"SELECT * FROM products WHERE product_id IN ({placeholders})", conn, params=product_ids)
    finally:
        conn.close()


def compare_products(product_ids):
    if not (2 <= len(product_ids) <= 4):
        raise ValueError("Select between 2 and 4 products to compare.")

    products = _load_products(product_ids).set_index("product_id").loc[product_ids]
    registry = get_registry()
    pop = registry["popularity_scores"]
    trend = registry["trending_scores"]

    rows = []
    for pid, p in products.iterrows():
        rec_score = 0.6 * pop.get(pid, 0) + 0.4 * trend.get(pid, 0)
        rows.append({
            "product_id": int(pid), "product_name": p["product_name"], "brand": p["brand"],
            "category": p["category"], "price": float(p["price"]), "rating": float(p["rating"]),
            "stock": int(p["stock"]), "recommendation_score": round(float(rec_score) * 100, 1),
            "description": p["description"],
        })

    # normalize recommendation_score to 0-100 across just this comparison set for readability
    scores = [r["recommendation_score"] for r in rows]
    lo, hi = min(scores), max(scores)
    for r in rows:
        r["recommendation_score"] = round(100 * (r["recommendation_score"] - lo) / (hi - lo), 1) \
            if hi > lo else 50.0

    verdict = _generate_verdict(rows)
    return rows, verdict


def _generate_verdict(rows):
    def norm(vals, higher_is_better=True):
        lo, hi = min(vals), max(vals)
        if hi == lo:
            return [0.5] * len(vals)
        n = [(v - lo) / (hi - lo) for v in vals]
        return n if higher_is_better else [1 - x for x in n]

    prices = [r["price"] for r in rows]
    ratings = [r["rating"] for r in rows]
    rec_scores = [r["recommendation_score"] for r in rows]

    price_n = norm(prices, higher_is_better=False)
    rating_n = norm(ratings, higher_is_better=True)
    rec_n = norm(rec_scores, higher_is_better=True)

    overall = [0.35 * price_n[i] + 0.40 * rating_n[i] + 0.25 * rec_n[i] for i in range(len(rows))]
    best_idx = overall.index(max(overall))
    best = rows[best_idx]

    reasons = []
    if price_n[best_idx] == max(price_n) and len(set(prices)) > 1:
        reasons.append("the lowest price among the compared products")
    if rating_n[best_idx] == max(rating_n) and len(set(ratings)) > 1:
        reasons.append(f"the highest rating ({best['rating']})")
    if rec_n[best_idx] == max(rec_n) and len(set(rec_scores)) > 1:
        reasons.append("the strongest overall recommendation score")

    if reasons:
        reason_text = ", ".join(reasons[:-1]) + (" and " + reasons[-1] if len(reasons) > 1 else reasons[0])
        verdict_text = f"{best['product_name']} is the better choice because it has {reason_text}."
    else:
        verdict_text = f"{best['product_name']} edges ahead as the best balanced option overall."

    return {
        "best_product_id": best["product_id"],
        "best_product_name": best["product_name"],
        "verdict_text": verdict_text,
        "scores": {rows[i]["product_id"]: round(overall[i] * 100, 1) for i in range(len(rows))},
    }
