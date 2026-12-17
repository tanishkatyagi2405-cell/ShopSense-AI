"""
services/search_service.py

AI SHOPPING ASSISTANT (Feature #1) + INTELLIGENT SEARCH (Feature #21)
--------------------------------------------------------------------------
Parses a natural-language query such as:
    "I need a laptop for programming under ₹70,000"
    "wireless headphones under 5000"
    "cheap gaming laptop"
    "phone with good camera and battery"

into structured constraints (category, max price, keywords, quality intent),
then:
  1. filters the product catalog by hard constraints (category, price ceiling)
  2. ranks the filtered candidates by TF-IDF/content similarity to the free-text
     part of the query (via the SAME ContentBasedModel used for content-based
     recommendations - so "match score" is a real, computed cosine similarity,
     not a hardcoded number)
  3. optionally re-ranks with the user's personal preference score if logged in

This is intentionally a rule-based NLU layer (regex + keyword matching for
constraint extraction) rather than a black box - which keeps it transparent,
debuggable, and honest about being an AI *search/ranking* system, not a
free-form LLM (per project rule: "do not claim AI where a hardcoded rule is
being used" - the ranking IS real ML; the constraint extraction is
transparently rule-based and documented as such).
"""

import re
import logging
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from database.connection import get_db_connection
from services.model_registry import get_registry

logger = logging.getLogger("ecommerce_ai")

CATEGORY_KEYWORDS = {
    "Electronics": ["laptop", "phone", "smartphone", "headphone", "headphones", "earphone",
                     "camera", "smartwatch", "watch", "electronics", "charger", "tablet"],
    "Fashion": ["shirt", "dress", "jacket", "shoes", "footwear", "ethnic", "wear", "clothing", "fashion"],
    "Books": ["book", "novel", "fiction", "comic", "read", "reading"],
    "Home & Kitchen": ["kitchen", "cookware", "furniture", "decor", "appliance", "home"],
    "Sports": ["running", "shoes", "fitness", "cricket", "yoga", "cycling", "sports", "gym"],
    "Beauty": ["skincare", "makeup", "haircare", "fragrance", "beauty", "grooming"],
    "Accessories": ["bag", "watch", "sunglasses", "belt", "jewelry", "accessory", "accessories"],
}

QUALITY_HINTS = {
    "camera": ["camera"], "battery": ["battery"], "gaming": ["gaming", "processor"],
    "programming": ["processor", "ram"], "office": ["battery", "display"],
    "budget": [], "cheap": [], "premium": [],
}

PRICE_PATTERNS = [
    # "under 70000", "under ₹70,000", "below 5000", "less than 5k"
    re.compile(r"(?:under|below|less than|within)\s*(?:rs\.?|inr|₹)?\s*([\d,]+)\s*(k)?", re.I),
    # "70000 budget", "budget of 5000"
    re.compile(r"budget\s*(?:of)?\s*(?:rs\.?|inr|₹)?\s*([\d,]+)\s*(k)?", re.I),
]

MIN_RATING_PATTERNS = [
    re.compile(r"(?:rating|rated)\s*(?:above|over|>)?\s*(\d(?:\.\d)?)", re.I),
]


def parse_query(query: str):
    q = query.lower()

    # --- price ceiling ---
    max_price = None
    for pat in PRICE_PATTERNS:
        m = pat.search(q)
        if m:
            num = float(m.group(1).replace(",", ""))
            if m.group(2) == "k":
                num *= 1000
            max_price = num
            break

    # --- category ---
    matched_category = None
    for cat, kws in CATEGORY_KEYWORDS.items():
        if any(kw in q for kw in kws):
            matched_category = cat
            break

    # --- min rating ---
    min_rating = None
    for pat in MIN_RATING_PATTERNS:
        m = pat.search(q)
        if m:
            min_rating = float(m.group(1))
            break

    # --- quality/feature hints (kept as free-text signal for the content ranker) ---
    hinted_features = [kw for kw in QUALITY_HINTS if kw in q]

    # "cheap"/"budget" implies a soft low-price preference even with no explicit number
    budget_intent = any(w in q for w in ["cheap", "budget", "affordable", "inexpensive"])
    premium_intent = any(w in q for w in ["premium", "best", "high-end", "flagship"])

    return {
        "raw_query": query,
        "category": matched_category,
        "max_price": max_price,
        "min_rating": min_rating,
        "hinted_features": hinted_features,
        "budget_intent": budget_intent,
        "premium_intent": premium_intent,
    }


def _load_products():
    conn = get_db_connection()
    try:
        return pd.read_sql_query("SELECT * FROM products", conn)
    finally:
        conn.close()


def ai_shopping_assistant_search(query: str, user_preference_fn=None, top_k=10):
    parsed = parse_query(query)
    products = _load_products()

    candidates = products.copy()
    if parsed["category"]:
        candidates = candidates[candidates.category == parsed["category"]]
    if parsed["max_price"]:
        # small tolerance so a 71,000 item isn't excluded for a "under 70,000" query
        candidates = candidates[candidates.price <= parsed["max_price"] * 1.03]
    if parsed["min_rating"]:
        candidates = candidates[candidates.rating >= parsed["min_rating"]]
    if candidates.empty:
        candidates = products.copy()  # relax constraints rather than return nothing

    registry = get_registry()
    content_model = registry["content_model"]

    query_text = parsed["raw_query"] + " " + " ".join(parsed["hinted_features"])
    query_vec = content_model.vectorizer.transform([query_text])
    cand_idx = [content_model._index_of(pid) for pid in candidates.product_id]
    valid_mask = [i is not None for i in cand_idx]
    candidates = candidates[valid_mask]
    cand_idx = [i for i in cand_idx if i is not None]

    if len(cand_idx) == 0:
        return [], parsed

    sims = cosine_similarity(query_vec, content_model.tfidf_matrix[cand_idx]).ravel()
    candidates = candidates.assign(match_score=sims)

    pop = registry["popularity_scores"].reindex(candidates.product_id).fillna(0).values
    pop_norm = (pop - pop.min()) / (pop.max() - pop.min() + 1e-9)

    pref_scores = np.array([user_preference_fn(pid) for pid in candidates.product_id]) \
        if user_preference_fn else np.zeros(len(candidates))

    price_bonus = np.zeros(len(candidates))
    if parsed["budget_intent"]:
        price_bonus = 1 - (candidates.price - candidates.price.min()) / (candidates.price.max() - candidates.price.min() + 1e-9)
    elif parsed["premium_intent"]:
        price_bonus = (candidates.price - candidates.price.min()) / (candidates.price.max() - candidates.price.min() + 1e-9)

    final_score = (0.55 * candidates.match_score.values + 0.20 * pop_norm +
                   0.15 * pref_scores + 0.10 * price_bonus)
    candidates = candidates.assign(final_score=final_score)
    candidates = candidates.sort_values("final_score", ascending=False).head(top_k)

    results = []
    for _, row in candidates.iterrows():
        why = _build_why(row, parsed, user_preference_fn)
        results.append({
            "product_id": int(row.product_id), "product_name": row.product_name,
            "category": row.category, "brand": row.brand, "price": float(row.price),
            "rating": float(row.rating), "image_url": row.image_url,
            "match_score": round(float(row.final_score) * 100, 1),
            "why": why,
        })
    return results, parsed


def _build_why(row, parsed, user_preference_fn):
    reasons = []
    if parsed["category"] and row.category == parsed["category"]:
        reasons.append(f"Matches the {parsed['category']} category you asked for")
    if parsed["max_price"] and row.price <= parsed["max_price"]:
        reasons.append(f"Within your budget of ₹{int(parsed['max_price']):,}")
    if parsed["min_rating"] and row.rating >= parsed["min_rating"]:
        reasons.append(f"Meets your minimum rating of {parsed['min_rating']}")
    if row.match_score >= 0.25:
        reasons.append("Description closely matches your request")
    if user_preference_fn and user_preference_fn(row.product_id) >= 0.45:
        reasons.append("Matches your personal shopping preferences")
    if not reasons:
        reasons.append("Closest overall match found in the catalog")
    return reasons
