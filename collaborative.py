"""
ml/collaborative.py

COLLABORATIVE FILTERING
------------------------
Why this algorithm:
  Matrix Factorization (via Truncated SVD) is used to learn latent
  "taste dimensions" from the user-item affinity matrix built in
  preprocessing.py. Unlike content-based filtering, it captures patterns
  content alone cannot see - e.g. "users who buy running shoes also tend
  to buy fitness trackers" even if the two product descriptions share no
  words. SVD is chosen over raw user-user/item-item cosine similarity as
  the primary method because it is far less sensitive to data sparsity
  (our matrix is mostly zeros, which is normal for e-commerce) and scales
  better; a Nearest-Neighbors item-item similarity is kept as a fallback
  for brand-new products that have too little interaction data for SVD's
  latent factors to represent well.

This model answers: "based on everyone's collective behavior, which
products does this user's taste profile suggest?" It requires interaction
history and therefore struggles with the cold-start problem (handled
separately in services/recommendation_service.py).
"""

import logging
import numpy as np
import pandas as pd
from sklearn.decomposition import TruncatedSVD
from sklearn.neighbors import NearestNeighbors
from sklearn.preprocessing import normalize

logger = logging.getLogger("ecommerce_ai")


class CollaborativeModel:
    def __init__(self, n_factors=20):
        self.n_factors = n_factors
        self.svd = None
        self.user_factors = None
        self.item_factors = None
        self.user_ids = None
        self.product_ids = None
        self.matrix = None
        self.item_knn = None

    def fit(self, user_item_matrix: pd.DataFrame):
        self.matrix = user_item_matrix
        self.user_ids = user_item_matrix.index.values
        self.product_ids = user_item_matrix.columns.values

        n_factors = min(self.n_factors, min(self.matrix.shape) - 1)
        n_factors = max(n_factors, 2)
        self.svd = TruncatedSVD(n_components=n_factors, random_state=42)
        self.user_factors = self.svd.fit_transform(self.matrix.values)
        self.item_factors = self.svd.components_.T  # (n_items, n_factors)

        # item-item KNN on latent factors, used for "similar taste" product lookups
        n_neighbors = min(21, len(self.product_ids))
        self.item_knn = NearestNeighbors(metric="cosine", n_neighbors=n_neighbors)
        self.item_knn.fit(self.item_factors)

        logger.info(f"CollaborativeModel (SVD, {n_factors} factors) fit on "
                    f"{self.matrix.shape[0]} users x {self.matrix.shape[1]} items.")
        return self

    def _user_index(self, user_id):
        idx = np.where(self.user_ids == user_id)[0]
        return idx[0] if len(idx) else None

    def predict_scores_for_user(self, user_id):
        """Predicted affinity for every product, reconstructed from latent factors."""
        uidx = self._user_index(user_id)
        if uidx is None:
            return {}
        predicted = self.user_factors[uidx] @ self.item_factors.T
        return {int(pid): float(predicted[i]) for i, pid in enumerate(self.product_ids)}

    def similar_users(self, user_id, top_n=10):
        uidx = self._user_index(user_id)
        if uidx is None:
            return []
        u_vec = self.user_factors[uidx].reshape(1, -1)
        norm_all = normalize(self.user_factors)
        norm_u = normalize(u_vec)
        sims = (norm_all @ norm_u.T).ravel()
        order = np.argsort(-sims)
        results = []
        for i in order:
            uid = self.user_ids[i]
            if uid == user_id:
                continue
            results.append((int(uid), float(sims[i])))
            if len(results) >= top_n:
                break
        return results

    def already_interacted(self, user_id):
        uidx = self._user_index(user_id)
        if uidx is None:
            return set()
        row = self.matrix.iloc[uidx]
        return set(row[row > 0].index.tolist())
