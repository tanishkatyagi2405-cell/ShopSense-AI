"""
ml/clustering.py

CUSTOMER SEGMENTATION
-----------------------
Why this algorithm:
  K-Means is used because customer segmentation here is an unsupervised
  problem (no ground-truth "segment" labels exist) and we want a small,
  interpretable number of groups that map to a business action ("target
  high-value customers with a loyalty offer"). K-Means is fast, scales
  well, and its cluster centroids are directly interpretable once we
  inverse-transform them back into spend/frequency/recency terms - which
  is why it is preferred here over density-based methods (e.g. DBSCAN)
  that don't guarantee every customer gets assigned a segment.

Features used per customer (RFM-style, standard for customer segmentation):
  - total_spend       : total amount purchased
  - order_count        : number of orders placed
  - avg_order_value    : total_spend / order_count
  - recency_days        : days since last purchase (lower = more recent)
  - engagement_score    : views + wishlist + cart actions (browsing activity)
"""

import logging
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

logger = logging.getLogger("ecommerce_ai")

SEGMENT_LABELS_BY_PROFILE = [
    # (priority order matters - first matching rule wins)
    ("High-Value Customers", lambda r: r.total_spend_pct >= 0.75 and r.order_count_pct >= 0.5),
    ("Frequent Shoppers", lambda r: r.order_count_pct >= 0.75),
    ("Discount Seekers", lambda r: r.avg_order_value_pct <= 0.3 and r.order_count_pct >= 0.4),
    ("New / Occasional Shoppers", lambda r: r.order_count_pct <= 0.25),
    ("Engaged Browsers", lambda r: r.engagement_pct >= 0.6 and r.order_count_pct < 0.5),
]


def build_customer_features(users, interactions, orders) -> pd.DataFrame:
    feat = pd.DataFrame({"user_id": users["user_id"]}).set_index("user_id")

    if not orders.empty:
        spend = orders.groupby("user_id")["total_amount"].sum()
        cnt = orders.groupby("user_id")["order_id"].count()
        last = pd.to_datetime(orders["order_date"], errors="coerce").groupby(orders["user_id"]).max()
        now = pd.Timestamp.now()
        recency = (now - last).dt.days
    else:
        spend = pd.Series(dtype=float)
        cnt = pd.Series(dtype=float)
        recency = pd.Series(dtype=float)

    engagement = interactions[interactions.interaction_type.isin(["view", "wishlist", "cart", "click"])] \
        .groupby("user_id").size()

    feat["total_spend"] = spend.reindex(feat.index, fill_value=0)
    feat["order_count"] = cnt.reindex(feat.index, fill_value=0)
    feat["avg_order_value"] = (feat["total_spend"] / feat["order_count"].replace(0, np.nan)).fillna(0)
    feat["recency_days"] = recency.reindex(feat.index).fillna(365)
    feat["engagement_score"] = engagement.reindex(feat.index, fill_value=0)
    return feat.reset_index()


def segment_customers(users, interactions, orders, n_clusters=5, random_state=42):
    feat = build_customer_features(users, interactions, orders)
    X = feat[["total_spend", "order_count", "avg_order_value", "recency_days", "engagement_score"]].copy()

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    k = min(n_clusters, max(2, len(feat) // 5)) if len(feat) >= 10 else min(2, len(feat))
    k = max(k, 2)
    kmeans = KMeans(n_clusters=k, random_state=random_state, n_init=10)
    feat["cluster"] = kmeans.fit_predict(X_scaled)

    # percentile rank each raw feature so labeling rules are scale-free
    for col in ["total_spend", "order_count", "avg_order_value", "engagement_score"]:
        feat[f"{col}_pct"] = feat[col].rank(pct=True)

    cluster_profile = feat.groupby("cluster")[
        ["total_spend_pct", "order_count_pct", "avg_order_value_pct", "engagement_score"]
    ].mean()
    cluster_profile["engagement_pct"] = cluster_profile["engagement_score"].rank(pct=True)

    labels = {}
    for cluster_id, row in cluster_profile.iterrows():
        label = "Occasional Shoppers"
        for name, rule in SEGMENT_LABELS_BY_PROFILE:
            if rule(row):
                label = name
                break
        labels[cluster_id] = label

    feat["segment"] = feat["cluster"].map(labels)
    logger.info(f"Customer segmentation complete: {k} clusters -> "
                f"{feat['segment'].value_counts().to_dict()}")
    return feat[["user_id", "total_spend", "order_count", "avg_order_value",
                 "recency_days", "engagement_score", "cluster", "segment"]]
