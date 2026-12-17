"""
services/analytics_service.py

ADMIN AI ANALYTICS DASHBOARD (Feature #9)
---------------------------------------------
Every number here is computed live from the database (orders, interactions,
recommendations tables) - nothing is a static mockup number.
"""

import json
import os
import pandas as pd
from database.connection import get_db_connection
from config import config


def sales_analytics():
    conn = get_db_connection()
    try:
        orders = pd.read_sql_query("SELECT * FROM orders", conn)
        users = pd.read_sql_query("SELECT user_id FROM users WHERE role='user'", conn)
    finally:
        conn.close()

    total_revenue = float(orders["total_amount"].sum()) if not orders.empty else 0.0
    total_orders = len(orders)
    aov = float(orders["total_amount"].mean()) if not orders.empty else 0.0
    total_customers = len(users)
    customers_with_orders = orders["user_id"].nunique() if not orders.empty else 0
    conversion_rate = round(100 * customers_with_orders / total_customers, 2) if total_customers else 0.0

    orders["order_date"] = pd.to_datetime(orders["order_date"], errors="coerce")
    daily = orders.dropna(subset=["order_date"]).groupby(orders["order_date"].dt.date)["total_amount"] \
        .sum().reset_index()
    daily.columns = ["date", "revenue"]

    return {
        "total_revenue": round(total_revenue, 2),
        "total_orders": total_orders,
        "avg_order_value": round(aov, 2),
        "total_customers": total_customers,
        "conversion_rate": conversion_rate,
        "revenue_trend": [{"date": str(d), "revenue": round(r, 2)} for d, r in
                           zip(daily["date"], daily["revenue"])],
    }


def product_analytics(top_n=10):
    conn = get_db_connection()
    try:
        products = pd.read_sql_query("SELECT * FROM products", conn)
        interactions = pd.read_sql_query("SELECT * FROM interactions", conn)
        order_items = pd.read_sql_query("SELECT * FROM order_items", conn)
    finally:
        conn.close()

    sold_qty = order_items.groupby("product_id")["quantity"].sum()
    best_selling = products.assign(units_sold=products.product_id.map(sold_qty).fillna(0)) \
        .sort_values("units_sold", ascending=False).head(top_n)

    views = interactions[interactions.interaction_type == "view"].groupby("product_id").size()
    most_viewed = products.assign(views=products.product_id.map(views).fillna(0)) \
        .sort_values("views", ascending=False).head(top_n)

    wishlisted = interactions[interactions.interaction_type == "wishlist"].groupby("product_id").size()
    most_wishlisted = products.assign(wishlist_count=products.product_id.map(wishlisted).fillna(0)) \
        .sort_values("wishlist_count", ascending=False).head(top_n)

    low_performing = products.assign(units_sold=products.product_id.map(sold_qty).fillna(0),
                                      views=products.product_id.map(views).fillna(0)) \
        .sort_values(["units_sold", "views"]).head(top_n)

    cols = ["product_id", "product_name", "category", "price", "rating"]
    return {
        "best_selling": best_selling[cols + ["units_sold"]].to_dict("records"),
        "most_viewed": most_viewed[cols + ["views"]].to_dict("records"),
        "most_wishlisted": most_wishlisted[cols + ["wishlist_count"]].to_dict("records"),
        "low_performing": low_performing[cols + ["units_sold", "views"]].to_dict("records"),
    }


def customer_analytics():
    from ml.clustering import segment_customers
    conn = get_db_connection()
    try:
        users = pd.read_sql_query("SELECT * FROM users WHERE role='user'", conn)
        interactions = pd.read_sql_query("SELECT * FROM interactions", conn)
        orders = pd.read_sql_query("SELECT * FROM orders", conn)
        user_interests = pd.read_sql_query("SELECT * FROM user_interests", conn)
    finally:
        conn.close()

    segments = segment_customers(users, interactions, orders)
    segment_counts = segments["segment"].value_counts().to_dict()

    top_customers = segments.sort_values("total_spend", ascending=False).head(10)
    top_customers = top_customers.merge(users[["user_id", "name", "email"]], on="user_id")

    new_cutoff = pd.Timestamp.now() - pd.Timedelta(days=45)
    users["created_at_dt"] = pd.to_datetime(users["created_at"], errors="coerce")
    new_customers = int((users["created_at_dt"] >= new_cutoff).sum())
    returning_customers = int(len(users) - new_customers)

    avg_spending = float(segments["total_spend"].mean()) if not segments.empty else 0.0

    cat_pref = user_interests["category"].value_counts().to_dict()

    return {
        "segments": segment_counts,
        "top_customers": top_customers[["user_id", "name", "email", "total_spend", "order_count", "segment"]]
            .round(2).to_dict("records"),
        "new_vs_returning": {"new": new_customers, "returning": returning_customers},
        "avg_spending": round(avg_spending, 2),
        "category_preferences": cat_pref,
    }


def recommendation_analytics():
    conn = get_db_connection()
    try:
        recs = pd.read_sql_query("SELECT * FROM recommendations", conn)
        products = pd.read_sql_query("SELECT product_id, category FROM products", conn)
    finally:
        conn.close()

    impressions = len(recs)
    clicks = int(recs["clicked"].sum()) if not recs.empty else 0
    ctr = round(100 * clicks / impressions, 2) if impressions else 0.0

    by_type = recs.groupby("recommendation_type").agg(
        impressions=("recommendation_id", "count"), clicks=("clicked", "sum")
    ).reset_index() if not recs.empty else pd.DataFrame(columns=["recommendation_type", "impressions", "clicks"])

    merged = recs.merge(products, on="product_id", how="left") if not recs.empty else recs
    by_category = merged.groupby("category").agg(
        impressions=("recommendation_id", "count"), clicks=("clicked", "sum")
    ).reset_index().sort_values("clicks", ascending=False) if not merged.empty else pd.DataFrame()

    eval_path = os.path.join(config.MODELS_DIR, "evaluation_results.json")
    eval_results = None
    if os.path.exists(eval_path):
        with open(eval_path) as f:
            eval_results = json.load(f)

    return {
        "impressions": impressions,
        "clicks": clicks,
        "ctr": ctr,
        "by_type": by_type.to_dict("records"),
        "by_category": by_category.head(10).to_dict("records") if not by_category.empty else [],
        "model_evaluation": eval_results,
    }
