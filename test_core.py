"""
tests/test_core.py
Basic unit tests covering the ML pipeline and key services.
Run with: pytest tests/ -v   (or: python -m pytest tests/ -v)
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ml.preprocessing import run_preprocessing, build_user_item_matrix
from ml.content_based import ContentBasedModel
from ml.popularity import compute_popularity_scores, compute_trending_scores
from ml.association import compute_basket_associations, frequently_bought_with
from services.search_service import parse_query


class TestPreprocessing(unittest.TestCase):
    def test_load_and_clean(self):
        products, users, interactions, reviews, orders, order_items, user_interests = run_preprocessing()
        self.assertGreater(len(products), 0)
        self.assertGreater(len(users), 0)
        self.assertFalse(products["product_id"].duplicated().any())
        self.assertTrue((products["rating"] >= 1).all() and (products["rating"] <= 5).all())


class TestContentBasedModel(unittest.TestCase):
    def setUp(self):
        self.products, *_ = run_preprocessing()
        self.model = ContentBasedModel().fit(self.products)

    def test_similar_products_returns_results(self):
        pid = self.products.iloc[0]["product_id"]
        sims = self.model.similar_products(pid, top_n=5)
        self.assertLessEqual(len(sims), 5)
        for other_id, score in sims:
            self.assertNotEqual(other_id, pid)
            self.assertGreaterEqual(score, 0.0)
            self.assertLessEqual(score, 1.0)

    def test_similarity_symmetry(self):
        pid_a = self.products.iloc[0]["product_id"]
        pid_b = self.products.iloc[1]["product_id"]
        idx_a, idx_b = self.model._index_of(pid_a), self.model._index_of(pid_b)
        self.assertAlmostEqual(
            self.model.similarity_matrix[idx_a, idx_b],
            self.model.similarity_matrix[idx_b, idx_a], places=6)


class TestPopularityTrending(unittest.TestCase):
    def test_scores_in_range(self):
        products, users, interactions, reviews, orders, order_items, user_interests = run_preprocessing()
        pop = compute_popularity_scores(interactions, products)
        trend = compute_trending_scores(interactions, products)
        self.assertTrue((pop >= 0).all() and (pop <= 1).all())
        self.assertTrue((trend >= 0).all() and (trend <= 1).all())
        self.assertEqual(len(pop), len(products))


class TestAssociationMining(unittest.TestCase):
    def test_frequently_bought_together(self):
        products, users, interactions, reviews, orders, order_items, user_interests = run_preprocessing()
        associations = compute_basket_associations(order_items)
        if associations:
            any_pid = next(iter(associations))
            results = frequently_bought_with(associations, any_pid, top_n=3)
            self.assertLessEqual(len(results), 3)
            for pid, lift, count in results:
                self.assertGreaterEqual(lift, 0)


class TestSearchQueryParsing(unittest.TestCase):
    def test_price_extraction(self):
        parsed = parse_query("wireless headphones under 5000")
        self.assertEqual(parsed["max_price"], 5000.0)

    def test_category_extraction(self):
        parsed = parse_query("I need a laptop for programming under 70000")
        self.assertEqual(parsed["category"], "Electronics")

    def test_budget_intent(self):
        parsed = parse_query("cheap gaming laptop")
        self.assertTrue(parsed["budget_intent"])

    def test_no_constraints(self):
        parsed = parse_query("something nice")
        self.assertIsNone(parsed["max_price"])
        self.assertIsNone(parsed["category"])


if __name__ == "__main__":
    unittest.main()
