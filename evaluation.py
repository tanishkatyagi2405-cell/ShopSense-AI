"""
ml/evaluation.py

RECOMMENDATION EVALUATION
----------------------------
We do NOT assume the system is good just because the website runs. This
module implements a proper offline evaluation using a leave-one-out
(actually leave-last-N-out) split: for every user with at least 2
purchases, we hide their most recent purchase(s) as "held-out truth" and
check whether each model would have surfaced those products in its
top-K recommendations computed from the REMAINING (earlier) interactions.

Metrics (all @K):
  - Precision@K : of the K items we recommended, what fraction were relevant?
  - Recall@K    : of the items the user actually wanted, what fraction did we surface?
  - F1@K        : harmonic mean of precision and recall.
  - Hit Rate@K  : fraction of users for whom AT LEAST ONE held-out item appeared in top-K.
  - MAP@K       : Mean Average Precision - rewards relevant items appearing EARLIER in the list.
  - NDCG@K      : Normalized Discounted Cumulative Gain - like MAP but with a smoother
                  logarithmic position discount; the standard IR ranking-quality metric.
  - Coverage    : fraction of the ENTIRE catalog that ever appears in any user's top-K
                  across all users (a model that recommends the same 5 bestsellers to
                  everyone has poor coverage even if precision looks fine).
  - Diversity   : average pairwise dissimilarity (1 - cosine similarity) of items WITHIN
                  a single user's top-K list, using the content-based similarity matrix
                  (a model that recommends 10 near-identical phone cases has low diversity).

We compare Popularity vs Content-Based vs Collaborative vs Hybrid on the same
held-out split so the comparison is apples-to-apples.
"""

import logging
import numpy as np
import pandas as pd

logger = logging.getLogger("ecommerce_ai")


def leave_last_out_split(interactions: pd.DataFrame, min_purchases=2):
    purchases = interactions[interactions.interaction_type == "purchase"].sort_values("timestamp")
    train_rows, test = [], {}
    for uid, grp in purchases.groupby("user_id"):
        if len(grp) < min_purchases:
            continue
        held_out = grp.tail(1)["product_id"].tolist()
        test[uid] = set(held_out)

    held_out_ids = {(row.user_id, row.product_id) for uid, grp in purchases.groupby("user_id")
                     if len(grp) >= min_purchases
                     for row in grp.tail(1).itertuples()}

    train_interactions = interactions[~interactions.apply(
        lambda r: (r.user_id, r.product_id) in held_out_ids and r.interaction_type == "purchase", axis=1)]
    return train_interactions, test


def precision_recall_f1_at_k(recommended, relevant, k):
    rec_k = recommended[:k]
    hits = len(set(rec_k) & relevant)
    precision = hits / k if k else 0
    recall = hits / len(relevant) if relevant else 0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0
    return precision, recall, f1


def hit_rate_at_k(recommended, relevant, k):
    return 1.0 if set(recommended[:k]) & relevant else 0.0


def average_precision_at_k(recommended, relevant, k):
    rec_k = recommended[:k]
    hits, score = 0, 0.0
    for i, pid in enumerate(rec_k, start=1):
        if pid in relevant:
            hits += 1
            score += hits / i
    return score / min(len(relevant), k) if relevant else 0.0


def ndcg_at_k(recommended, relevant, k):
    rec_k = recommended[:k]
    dcg = sum((1.0 / np.log2(i + 1)) for i, pid in enumerate(rec_k, start=1) if pid in relevant)
    ideal_hits = min(len(relevant), k)
    idcg = sum((1.0 / np.log2(i + 1)) for i in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def catalog_coverage(all_recommendations: dict, catalog_size: int):
    recommended_union = set()
    for recs in all_recommendations.values():
        recommended_union.update(recs)
    return len(recommended_union) / catalog_size if catalog_size else 0.0


def intra_list_diversity(recommended, similarity_lookup_fn):
    if len(recommended) < 2:
        return 1.0
    sims = []
    for i in range(len(recommended)):
        for j in range(i + 1, len(recommended)):
            sims.append(similarity_lookup_fn(recommended[i], recommended[j]))
    return 1.0 - float(np.mean(sims)) if sims else 1.0


def evaluate_model(name, recommend_fn, test_users_relevant: dict, k=10,
                    similarity_lookup_fn=None, catalog_size=None):
    precisions, recalls, f1s, hits, maps, ndcgs, diversities = [], [], [], [], [], [], []
    all_recs = {}

    for uid, relevant in test_users_relevant.items():
        recommended = recommend_fn(uid, k)
        if recommended is None:
            continue
        all_recs[uid] = recommended
        p, r, f = precision_recall_f1_at_k(recommended, relevant, k)
        precisions.append(p); recalls.append(r); f1s.append(f)
        hits.append(hit_rate_at_k(recommended, relevant, k))
        maps.append(average_precision_at_k(recommended, relevant, k))
        ndcgs.append(ndcg_at_k(recommended, relevant, k))
        if similarity_lookup_fn:
            diversities.append(intra_list_diversity(recommended, similarity_lookup_fn))

    result = {
        "model": name,
        "precision@k": float(np.mean(precisions)) if precisions else 0.0,
        "recall@k": float(np.mean(recalls)) if recalls else 0.0,
        "f1@k": float(np.mean(f1s)) if f1s else 0.0,
        "hit_rate@k": float(np.mean(hits)) if hits else 0.0,
        "map@k": float(np.mean(maps)) if maps else 0.0,
        "ndcg@k": float(np.mean(ndcgs)) if ndcgs else 0.0,
        "coverage": catalog_coverage(all_recs, catalog_size) if catalog_size else None,
        "diversity": float(np.mean(diversities)) if diversities else None,
        "n_users_evaluated": len(all_recs),
    }
    logger.info(f"Evaluation [{name}]: {result}")
    return result
