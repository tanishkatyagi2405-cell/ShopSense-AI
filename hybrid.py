"""
ml/hybrid.py

HYBRID RECOMMENDATION ENGINE
-------------------------------
Combines five signals into one configurable weighted score:

    Final Score = w_content * ContentScore
                + w_collaborative * CollaborativeScore
                + w_preference * UserPreferenceScore
                + w_popularity * PopularityScore
                + w_trending * TrendingScore

Why a weighted hybrid rather than a single model:
  Each individual model has a specific blind spot - content-based can't
  capture behavioral patterns across users, collaborative filtering fails
  for new users/products (cold start), and popularity/trending ignore
  personalization entirely. Blending them means a weak signal for one
  user (e.g. a brand-new user has no collaborative signal) is compensated
  by the others, while established users still benefit from the strongest,
  most personalized signals (content + collaborative carry the most
  weight at 30% each). Weights are configurable (config.py) rather than
  hardcoded so they can be tuned/A-B tested without code changes.

Every component score is min-max normalized to [0,1] before blending so
that no single signal dominates purely because of its natural numeric range.
"""

import logging
import numpy as np
import pandas as pd
from config import config

logger = logging.getLogger("ecommerce_ai")


def _minmax_dict(d: dict) -> dict:
    if not d:
        return {}
    vals = np.array(list(d.values()), dtype=float)
    lo, hi = vals.min(), vals.max()
    if hi - lo < 1e-9:
        return {k: 0.0 for k in d}
    return {k: float((v - lo) / (hi - lo)) for k, v in d.items()}


class HybridRecommender:
    def __init__(self, content_model, collaborative_model, popularity_scores: pd.Series,
                 trending_scores: pd.Series, weights=None):
        self.content_model = content_model
        self.collaborative_model = collaborative_model
        self.popularity_scores = popularity_scores.to_dict()
        self.trending_scores = trending_scores.to_dict()
        self.weights = weights or config.HYBRID_WEIGHTS
        self.all_product_ids = list(popularity_scores.index)

    def recommend_for_user(self, user_id, seed_product_ids, preference_score_fn,
                            top_k=12, exclude_ids=None, category_filter=None,
                            price_filter=None):
        """
        seed_product_ids: recently viewed/purchased/wishlisted products used to drive
                           the content-based component (empty list -> content score = 0
                           for everyone, handled gracefully by cold-start service).
        preference_score_fn: callable(product_id) -> float in [0,1], derived from the
                              user's dynamic preference profile (see services/profile_service.py)
        """
        exclude_ids = exclude_ids or set()
        candidates = [pid for pid in self.all_product_ids if pid not in exclude_ids]

        content_raw = self.content_model.score_for_products(seed_product_ids, set(candidates)) \
            if seed_product_ids else {}
        collab_raw = self.collaborative_model.predict_scores_for_user(user_id) if user_id else {}
        collab_raw = {pid: s for pid, s in collab_raw.items() if pid in set(candidates)}

        content_n = _minmax_dict(content_raw)
        collab_n = _minmax_dict(collab_raw)
        pop_n = _minmax_dict({pid: self.popularity_scores.get(pid, 0) for pid in candidates})
        trend_n = _minmax_dict({pid: self.trending_scores.get(pid, 0) for pid in candidates})
        pref_n = {pid: preference_score_fn(pid) for pid in candidates}

        w = self.weights
        scored = []
        for pid in candidates:
            components = {
                "content": content_n.get(pid, 0.0),
                "collaborative": collab_n.get(pid, 0.0),
                "preference": pref_n.get(pid, 0.0),
                "popularity": pop_n.get(pid, 0.0),
                "trending": trend_n.get(pid, 0.0),
            }
            final = sum(w[k] * components[k] for k in components)
            scored.append((pid, final, components))

        scored.sort(key=lambda x: x[1], reverse=True)

        if category_filter or price_filter:
            scored = self._apply_filters(scored, category_filter, price_filter)

        return scored[:top_k]

    def _apply_filters(self, scored, category_filter, price_filter):
        # filters are applied by the caller against a products lookup; kept here as a hook
        return scored
