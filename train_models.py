"""
ml/train_models.py

Full ML pipeline entry point:

  Raw Dataset -> Cleaning -> Feature Engineering -> User-Item Matrix ->
  Content Model -> Collaborative Model -> Popularity/Trending ->
  Association Rules -> Customer Segmentation -> Hybrid Engine ->
  Evaluation -> Save Models (models/*.pkl via joblib)

Run with:  python -m ml.train_models
"""

import json
import logging
import os
import joblib
import pandas as pd

from config import config
from logging_setup import setup_logging
from ml.preprocessing import run_preprocessing, build_user_item_matrix
from ml.content_based import ContentBasedModel
from ml.collaborative import CollaborativeModel
from ml.popularity import compute_popularity_scores, compute_trending_scores
from ml.clustering import segment_customers
from ml.association import compute_basket_associations
from ml.evaluation import leave_last_out_split, evaluate_model

logger = setup_logging()


def train_all():
    logger.info("=== Starting ML training pipeline ===")

    products, users, interactions, reviews, orders, order_items, user_interests = run_preprocessing()

    # ---- Content-based ----
    content_model = ContentBasedModel().fit(products)

    # ---- User-item matrix + Collaborative (SVD) ----
    user_item_matrix = build_user_item_matrix(interactions, reviews, users, products)
    collaborative_model = CollaborativeModel(n_factors=20).fit(user_item_matrix)

    # ---- Popularity + Trending ----
    popularity_scores = compute_popularity_scores(interactions, products)
    trending_scores = compute_trending_scores(interactions, products)

    # ---- Association rules (frequently bought together) ----
    associations = compute_basket_associations(order_items)

    # ---- Customer segmentation ----
    segments = segment_customers(users, interactions, orders)

    # ---- Evaluation: Popularity vs Content vs Collaborative vs Hybrid ----
    train_interactions, test_relevant = leave_last_out_split(interactions)
    eval_user_item = build_user_item_matrix(train_interactions, reviews[reviews.user_id.isin(train_interactions.user_id)],
                                             users, products)
    eval_collab = CollaborativeModel(n_factors=20).fit(eval_user_item)

    pop_sorted = popularity_scores.sort_values(ascending=False).index.tolist()

    def recommend_popularity(uid, k):
        return pop_sorted[:k]

    def recommend_content(uid, k):
        seen = train_interactions[(train_interactions.user_id == uid) &
                                   (train_interactions.interaction_type.isin(["view", "purchase", "click"]))]
        seeds = seen["product_id"].tolist()
        if not seeds:
            return pop_sorted[:k]
        scores = content_model.score_for_products(seeds)
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [pid for pid, _ in ranked[:k]]

    def recommend_collaborative(uid, k):
        scores = eval_collab.predict_scores_for_user(uid)
        if not scores:
            return pop_sorted[:k]
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return [pid for pid, _ in ranked[:k]]

    def recommend_hybrid(uid, k):
        content_part = dict(zip(
            [pid for pid, _ in sorted(content_model.score_for_products(
                train_interactions[(train_interactions.user_id == uid)]["product_id"].tolist()
            ).items(), key=lambda x: x[1], reverse=True)] or [], range(0, 0)
        ))
        seeds = train_interactions[train_interactions.user_id == uid]["product_id"].tolist()
        c_scores = content_model.score_for_products(seeds) if seeds else {}
        col_scores = eval_collab.predict_scores_for_user(uid) or {}
        all_ids = set(products["product_id"])

        def norm(d):
            if not d:
                return {}
            vals = list(d.values())
            lo, hi = min(vals), max(vals)
            if hi - lo < 1e-9:
                return {k: 0.0 for k in d}
            return {k: (v - lo) / (hi - lo) for k, v in d.items()}

        c_n, col_n = norm(c_scores), norm(col_scores)
        pop_n = norm(popularity_scores.to_dict())
        trend_n = norm(trending_scores.to_dict())
        w = config.HYBRID_WEIGHTS
        final = {}
        for pid in all_ids:
            final[pid] = (w["content"] * c_n.get(pid, 0) + w["collaborative"] * col_n.get(pid, 0)
                           + w["popularity"] * pop_n.get(pid, 0) + w["trending"] * trend_n.get(pid, 0))
        ranked = sorted(final.items(), key=lambda x: x[1], reverse=True)
        return [pid for pid, _ in ranked[:k]]

    def sim_lookup(pid_a, pid_b):
        idx_a = content_model._index_of(pid_a)
        idx_b = content_model._index_of(pid_b)
        if idx_a is None or idx_b is None:
            return 0.0
        return float(content_model.similarity_matrix[idx_a, idx_b])

    K = 10
    catalog_size = len(products)
    results = [
        evaluate_model("Popularity", recommend_popularity, test_relevant, K, sim_lookup, catalog_size),
        evaluate_model("Content-Based", recommend_content, test_relevant, K, sim_lookup, catalog_size),
        evaluate_model("Collaborative Filtering", recommend_collaborative, test_relevant, K, sim_lookup, catalog_size),
        evaluate_model("Hybrid", recommend_hybrid, test_relevant, K, sim_lookup, catalog_size),
    ]

    os.makedirs(config.MODELS_DIR, exist_ok=True)
    with open(os.path.join(config.MODELS_DIR, "evaluation_results.json"), "w") as f:
        json.dump({"k": K, "n_test_users": len(test_relevant), "results": results}, f, indent=2)

    # ---- Save everything ----
    joblib.dump(content_model, os.path.join(config.MODELS_DIR, "content_model.pkl"))
    joblib.dump(collaborative_model, os.path.join(config.MODELS_DIR, "collaborative_model.pkl"))
    joblib.dump({"popularity": popularity_scores, "trending": trending_scores},
                os.path.join(config.MODELS_DIR, "popularity_trending.pkl"))
    joblib.dump(associations, os.path.join(config.MODELS_DIR, "associations.pkl"))
    joblib.dump(segments, os.path.join(config.MODELS_DIR, "customer_segments.pkl"))
    logger.info("=== ML training pipeline complete. Models saved to /models ===")

    print("\nEvaluation summary (K=10):")
    print(pd.DataFrame(results).set_index("model")[
        ["precision@k", "recall@k", "f1@k", "hit_rate@k", "map@k", "ndcg@k", "coverage", "diversity"]
    ].round(4).to_string())

    return {
        "content_model": content_model,
        "collaborative_model": collaborative_model,
        "popularity_scores": popularity_scores,
        "trending_scores": trending_scores,
        "associations": associations,
        "segments": segments,
        "eval_results": results,
    }


if __name__ == "__main__":
    train_all()
