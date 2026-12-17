"""
ml/popularity.py

POPULARITY-BASED RECOMMENDATION + TRENDING ENGINE
----------------------------------------------------
Why this approach:
  Popularity is the simplest signal but also the most robust one - it needs
  no personalization data at all, which makes it essential for brand-new
  users and as one leg of the hybrid score for everyone else. We deliberately
  do NOT just sort by total historical sales (the project spec explicitly
  calls this out), because a product that sold well two years ago but has
  gone quiet is not "popular now". Instead we compute two related but
  distinct scores:

  1. popularity_score  - a smoothed, all-time quality/demand signal
     (purchases, views, wishlists, rating), used as one of the hybrid
     recommendation inputs.
  2. trending_score     - a RECENCY-weighted score (recent purchases/views/
     wishlist growth + rating + growth-rate vs. the prior window), used for
     the "Trending Now" section and as a separate hybrid input.
"""

import logging
import numpy as np
import pandas as pd
from config import config

logger = logging.getLogger("ecommerce_ai")


def _minmax(series: pd.Series) -> pd.Series:
    if series.max() == series.min():
        return pd.Series(0.0, index=series.index)
    return (series - series.min()) / (series.max() - series.min())


def compute_popularity_scores(interactions: pd.DataFrame, products: pd.DataFrame) -> pd.Series:
    counts = interactions.groupby(["product_id", "interaction_type"]).size().unstack(fill_value=0)
    for col in ["view", "purchase", "wishlist", "cart"]:
        if col not in counts.columns:
            counts[col] = 0

    df = pd.DataFrame(index=products["product_id"])
    df["views"] = counts["view"].reindex(df.index, fill_value=0)
    df["purchases"] = counts["purchase"].reindex(df.index, fill_value=0)
    df["wishlist"] = counts["wishlist"].reindex(df.index, fill_value=0)
    df["cart"] = counts["cart"].reindex(df.index, fill_value=0)
    df["rating"] = products.set_index("product_id")["rating"].reindex(df.index).fillna(0)

    score = (
        0.40 * _minmax(df["purchases"]) +
        0.25 * _minmax(df["views"]) +
        0.15 * _minmax(df["wishlist"]) +
        0.10 * _minmax(df["cart"]) +
        0.10 * _minmax(df["rating"])
    )
    return score.rename("popularity_score")


def compute_trending_scores(interactions: pd.DataFrame, products: pd.DataFrame,
                             recent_days=14, prior_days=14) -> pd.Series:
    """
    Trending Score = w1*recent_purchases + w2*recent_views + w3*wishlist_growth
                     + w4*rating + w5*growth_rate
    where growth_rate compares the recent window's activity to the prior window's
    (a product with rising activity scores higher than one with the same raw
    counts but flat/declining activity).
    """
    w = config.TRENDING_WEIGHTS
    now = interactions["timestamp"].max()
    if pd.isna(now):
        now = pd.Timestamp.now()

    recent_cutoff = now - pd.Timedelta(days=recent_days)
    prior_cutoff = recent_cutoff - pd.Timedelta(days=prior_days)

    recent = interactions[interactions.timestamp >= recent_cutoff]
    prior = interactions[(interactions.timestamp >= prior_cutoff) & (interactions.timestamp < recent_cutoff)]

    recent_counts = recent.groupby(["product_id", "interaction_type"]).size().unstack(fill_value=0)
    prior_counts = prior.groupby(["product_id", "interaction_type"]).size().unstack(fill_value=0)

    df = pd.DataFrame(index=products["product_id"])
    for col in ["view", "purchase", "wishlist"]:
        df[f"recent_{col}"] = recent_counts[col].reindex(df.index, fill_value=0) if col in recent_counts else 0
        df[f"prior_{col}"] = prior_counts[col].reindex(df.index, fill_value=0) if col in prior_counts else 0

    df["wishlist_growth"] = df["recent_wishlist"] - df["prior_wishlist"]
    recent_total = df[["recent_view", "recent_purchase", "recent_wishlist"]].sum(axis=1)
    prior_total = df[["prior_view", "prior_purchase", "prior_wishlist"]].sum(axis=1)
    df["growth_rate"] = (recent_total - prior_total) / (prior_total.replace(0, np.nan))
    df["growth_rate"] = df["growth_rate"].fillna(0).clip(-1, 3)

    df["rating"] = products.set_index("product_id")["rating"].reindex(df.index).fillna(0)

    score = (
        w["recent_purchases"] * _minmax(df["recent_purchase"]) +
        w["recent_views"] * _minmax(df["recent_view"]) +
        w["wishlist_growth"] * _minmax(df["wishlist_growth"]) +
        w["rating"] * _minmax(df["rating"]) +
        w["growth_rate"] * _minmax(df["growth_rate"])
    )
    return score.rename("trending_score")
