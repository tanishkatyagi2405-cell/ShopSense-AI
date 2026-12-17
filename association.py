"""
ml/association.py

FREQUENTLY BOUGHT TOGETHER
----------------------------
Why this approach:
  A lightweight co-occurrence / lift-based association mining, in the same
  family as the Apriori algorithm but implemented directly with pandas
  (co-occurrence counting) since our synthetic catalog's basket sizes are
  small (1-3 items/order) - a full Apriori/FP-Growth pass would be
  functionally identical here but adds a dependency for no real benefit
  at this data scale. The scoring metric is LIFT:

      lift(A, B) = P(A and B) / (P(A) * P(B))

  Lift > 1 means A and B are bought together MORE often than chance would
  predict (a genuine association, not just "both are popular"). This is
  more informative than raw co-purchase counts, which are dominated by
  whatever products are simply most popular overall.
"""

import logging
from collections import defaultdict
from itertools import combinations
import pandas as pd

logger = logging.getLogger("ecommerce_ai")


def compute_basket_associations(order_items: pd.DataFrame, min_support_count=1):
    """Returns dict: product_id -> list of (other_product_id, lift, co_count) sorted by lift desc."""
    baskets = order_items.groupby("order_id")["product_id"].apply(list)
    n_baskets = len(baskets)
    if n_baskets == 0:
        return {}

    item_counts = defaultdict(int)
    pair_counts = defaultdict(int)

    for items in baskets:
        unique_items = set(items)
        for i in unique_items:
            item_counts[i] += 1
        for a, b in combinations(sorted(unique_items), 2):
            pair_counts[(a, b)] += 1

    associations = defaultdict(list)
    for (a, b), co_count in pair_counts.items():
        if co_count < min_support_count:
            continue
        p_a = item_counts[a] / n_baskets
        p_b = item_counts[b] / n_baskets
        p_ab = co_count / n_baskets
        lift = p_ab / (p_a * p_b) if p_a * p_b > 0 else 0
        associations[a].append((b, float(lift), co_count))
        associations[b].append((a, float(lift), co_count))

    for k in associations:
        associations[k].sort(key=lambda x: x[1], reverse=True)

    logger.info(f"Association mining: {len(pair_counts)} candidate pairs, "
                f"{sum(1 for v in associations.values() if v)} products with associations.")
    return associations


def frequently_bought_with(associations, product_id, top_n=4):
    return associations.get(product_id, [])[:top_n]
