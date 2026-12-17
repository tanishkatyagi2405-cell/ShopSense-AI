"""
ml/content_based.py

CONTENT-BASED RECOMMENDATION
-----------------------------
Why this algorithm:
  TF-IDF + Cosine Similarity is the standard choice for content-based
  recommendation over short structured+text product records. TF-IDF
  down-weights words that appear in almost every product (e.g. "quality",
  "product") and up-weights words that are distinctive to a given item
  (brand names, specific features), so similarity reflects real product
  identity rather than generic marketing language. Cosine similarity is
  used (rather than Euclidean distance) because it is insensitive to
  description length - a short and a long description about the same
  product should still score as similar.

This model answers: "given a product (or a user's recently-viewed products),
which other products are most similar?" It requires NO interaction history,
which is exactly what makes it useful for the cold-start problem.
"""

import logging
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

logger = logging.getLogger("ecommerce_ai")


class ContentBasedModel:
    def __init__(self):
        self.vectorizer = None
        self.tfidf_matrix = None
        self.product_ids = None
        self.similarity_matrix = None
        self.products = None

    def build_corpus(self, products: pd.DataFrame) -> pd.Series:
        """Combine category, subcategory, brand and description into one text field per product.
        Category/brand are repeated to give them more weight than free-text description words."""
        return (
            (products["category"] + " ") * 3 +
            (products["subcategory"] + " ") * 2 +
            (products["brand"] + " ") * 2 +
            products["description"]
        )

    def fit(self, products: pd.DataFrame):
        self.products = products.reset_index(drop=True)
        corpus = self.build_corpus(self.products)

        self.vectorizer = TfidfVectorizer(stop_words="english", max_features=5000)
        self.tfidf_matrix = self.vectorizer.fit_transform(corpus)
        self.product_ids = self.products["product_id"].values

        # Precompute full similarity matrix - fine at this catalog size (few hundred products);
        # for a much larger catalog this would be replaced with approximate nearest neighbors.
        self.similarity_matrix = cosine_similarity(self.tfidf_matrix)
        logger.info(f"ContentBasedModel fit on {len(self.products)} products.")
        return self

    def _index_of(self, product_id):
        idx = np.where(self.product_ids == product_id)[0]
        return idx[0] if len(idx) else None

    def similar_products(self, product_id, top_n=8, exclude_self=True):
        idx = self._index_of(product_id)
        if idx is None:
            return []
        scores = list(enumerate(self.similarity_matrix[idx]))
        scores.sort(key=lambda x: x[1], reverse=True)
        results = []
        for i, s in scores:
            pid = self.product_ids[i]
            if exclude_self and pid == product_id:
                continue
            results.append((int(pid), float(s)))
            if len(results) >= top_n:
                break
        return results

    def score_for_products(self, seed_product_ids, candidate_ids=None):
        """Average similarity of every candidate product to a set of seed products
        (e.g. products a user recently viewed/purchased). Used inside the hybrid engine."""
        if not seed_product_ids:
            return {}
        seed_idxs = [self._index_of(pid) for pid in seed_product_ids if self._index_of(pid) is not None]
        if not seed_idxs:
            return {}
        avg_sim = self.similarity_matrix[seed_idxs].mean(axis=0)
        scores = {int(pid): float(avg_sim[i]) for i, pid in enumerate(self.product_ids)}
        if candidate_ids is not None:
            scores = {pid: s for pid, s in scores.items() if pid in candidate_ids}
        return scores
