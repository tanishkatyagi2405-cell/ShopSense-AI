"""
data/generate_dataset.py

NOTE ON DATA SOURCE
--------------------
This project ships with a REPRODUCIBLE SYNTHETIC dataset (fixed random seed = 42).
It is generated, not scraped or copied from a real store, and is clearly labeled as
synthetic here and in the README. The generation rules are realistic:
  - each synthetic user has hidden preferred categories, a price sensitivity band,
    and brand affinities
  - interactions (views/clicks/wishlist/cart/purchases/ratings) are sampled so that
    they are CONSISTENT with those hidden preferences (not pure random noise),
    which is what makes the recommendation models learnable and demonstrable.

If you want to swap in a real dataset (e.g. a Kaggle e-commerce dataset), replace
the CSVs in data/processed/ with the same column schema documented in
database/schema.sql and re-run ml/train_models.py.
"""

import os
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

SEED = 42
random.seed(SEED)
np.random.seed(SEED)

OUT_DIR = os.path.join(os.path.dirname(__file__), "processed")
os.makedirs(OUT_DIR, exist_ok=True)

# ---------------------------------------------------------------------------
# 1. CATEGORY / PRODUCT CATALOG
# ---------------------------------------------------------------------------
CATEGORY_TREE = {
    "Electronics": {
        "subcats": ["Laptops", "Smartphones", "Headphones", "Smartwatches", "Cameras"],
        "brands": ["Zenith", "Voltek", "Nimbus", "Corex", "Pulse"],
        "price_range": (8000, 120000),
        "attrs": ["RAM", "Battery", "Processor", "Camera", "Display"],
    },
    "Fashion": {
        "subcats": ["Men Shirts", "Women Dresses", "Footwear", "Jackets", "Ethnic Wear"],
        "brands": ["Urbano", "Vivelle", "Northline", "Rustic", "Aeria"],
        "price_range": (500, 6000),
        "attrs": ["Material", "Fit", "Size Range", "Color", "Care"],
    },
    "Books": {
        "subcats": ["Fiction", "Non-Fiction", "Self-Help", "Technical", "Comics"],
        "brands": ["Penscript", "Harbor Press", "Ironwood", "Chapter One", "Foxglove"],
        "price_range": (150, 1200),
        "attrs": ["Pages", "Language", "Format", "Edition", "Genre"],
    },
    "Home & Kitchen": {
        "subcats": ["Cookware", "Storage", "Small Appliances", "Decor", "Furniture"],
        "brands": ["Hearthly", "Nestwell", "Domora", "Kettlewick", "Plainview"],
        "price_range": (300, 25000),
        "attrs": ["Material", "Capacity", "Warranty", "Power", "Dimensions"],
    },
    "Sports": {
        "subcats": ["Running Shoes", "Fitness Gear", "Cricket", "Yoga", "Cycling"],
        "brands": ["Sprintix", "Coreflex", "Tempo", "Ridgeback", "Ironclad"],
        "price_range": (400, 18000),
        "attrs": ["Material", "Weight", "Size", "Grip", "Durability"],
    },
    "Beauty": {
        "subcats": ["Skincare", "Haircare", "Makeup", "Fragrance", "Grooming"],
        "brands": ["Lumora", "Verdant", "Cascara", "Pureleaf", "Amberlyn"],
        "price_range": (150, 3500),
        "attrs": ["Skin Type", "Volume", "Scent", "Finish", "Ingredients"],
    },
    "Accessories": {
        "subcats": ["Bags", "Watches", "Sunglasses", "Belts", "Jewelry"],
        "brands": ["Metrocase", "Solstice", "Braidwell", "Kentro", "Opaline"],
        "price_range": (300, 9000),
        "attrs": ["Material", "Strap", "Style", "Closure", "Warranty"],
    },
}

ADJ = ["Pro", "Max", "Air", "Lite", "Ultra", "Prime", "Edge", "Neo", "Classic", "Studio"]

DESC_TEMPLATES = [
    "The {brand} {name} is a {subcat_lower} built for everyday reliability, offering "
    "strong {attr1} and a design that fits a {category_lower} shopper's needs.",
    "{brand} {name} combines {attr1} with dependable {attr2}, making it a popular pick "
    "in {subcat_lower}.",
    "Designed for comfort and performance, the {name} from {brand} stands out in the "
    "{subcat_lower} segment with excellent {attr1}.",
    "A best-selling {subcat_lower} option, the {brand} {name} focuses on {attr1} and "
    "value for money.",
]


def generate_products(n_per_subcat=8):
    rows = []
    pid = 1
    for category, meta in CATEGORY_TREE.items():
        for subcat in meta["subcats"]:
            for _ in range(n_per_subcat):
                brand = random.choice(meta["brands"])
                name = f"{subcat.split()[0]} {random.choice(ADJ)} {random.randint(100,999)}"
                low, high = meta["price_range"]
                price = int(np.round(np.random.uniform(low, high), -1))
                rating = round(np.clip(np.random.normal(4.1, 0.5), 2.5, 5.0), 1)
                stock = int(np.random.randint(0, 250))
                attr1, attr2 = random.sample(meta["attrs"], 2)
                desc = random.choice(DESC_TEMPLATES).format(
                    brand=brand, name=name, subcat_lower=subcat.lower(),
                    category_lower=category.lower(), attr1=attr1.lower(), attr2=attr2.lower(),
                )
                rows.append({
                    "product_id": pid,
                    "product_name": f"{brand} {name}",
                    "category": category,
                    "subcategory": subcat,
                    "brand": brand,
                    "price": price,
                    "rating": rating,
                    "description": desc,
                    "stock": stock,
                    "image_url": f"/static/images/placeholder.svg",
                })
                pid += 1
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# 2. USERS  (each has HIDDEN preference profile used only to drive realistic
#    interaction generation - the recommender never sees this directly)
# ---------------------------------------------------------------------------
FIRST_NAMES = ["Aarav", "Vivaan", "Ishaan", "Priya", "Ananya", "Diya", "Kabir", "Meera",
               "Rohan", "Sara", "Aditi", "Karan", "Neha", "Arjun", "Tara", "Yash",
               "Zoya", "Dev", "Isha", "Nikhil", "Pooja", "Ravi", "Simran", "Varun"]
LAST_NAMES = ["Sharma", "Verma", "Iyer", "Nair", "Gupta", "Khan", "Reddy", "Singh",
              "Rao", "Mehta", "Kapoor", "Joshi", "Das", "Pillai", "Chawla"]

CATEGORIES = list(CATEGORY_TREE.keys())


def generate_users(n=150):
    rows = []
    for uid in range(1, n + 1):
        name = f"{random.choice(FIRST_NAMES)} {random.choice(LAST_NAMES)}"
        email = f"user{uid}@example.com"
        # hidden preference profile
        n_pref = random.choice([1, 1, 2, 2, 3])
        pref_categories = random.sample(CATEGORIES, n_pref)
        budget_tier = random.choice(["low", "mid", "high"])
        created_days_ago = random.randint(1, 400)
        rows.append({
            "user_id": uid,
            "name": name,
            "email": email,
            "password_hash": None,  # set by app.py bootstrap (werkzeug hash) at seed time
            "role": "user",
            "created_at": (datetime.now() - timedelta(days=created_days_ago)).isoformat(timespec="seconds"),
            "_pref_categories": "|".join(pref_categories),
            "_budget_tier": budget_tier,
        })
    return pd.DataFrame(rows)


BUDGET_MULTIPLIER = {"low": (0.0, 0.4), "mid": (0.25, 0.7), "high": (0.5, 1.0)}


def price_fits_budget(price, cat_low, cat_high, tier):
    lo_frac, hi_frac = BUDGET_MULTIPLIER[tier]
    lo = cat_low + lo_frac * (cat_high - cat_low)
    hi = cat_low + hi_frac * (cat_high - cat_low)
    return lo - (cat_high - cat_low) * 0.1 <= price <= hi + (cat_high - cat_low) * 0.15


# ---------------------------------------------------------------------------
# 3. INTERACTIONS (view/search/click/wishlist/cart/purchase/rating)
# ---------------------------------------------------------------------------
INTERACTION_FUNNEL = ["view", "click", "wishlist", "cart", "purchase"]
FUNNEL_DROPOFF = [1.0, 0.62, 0.40, 0.45, 0.40]  # probability of reaching each stage (conditional on prior stage)


def generate_interactions(users_df, products_df):
    rows = []
    iid = 1
    now = datetime.now()

    prod_by_cat = {c: products_df[products_df.category == c] for c in CATEGORIES}

    for _, u in users_df.iterrows():
        pref_cats = u["_pref_categories"].split("|")
        tier = u["_budget_tier"]
        n_sessions = random.randint(5, 40)

        for _ in range(n_sessions):
            # 80% of the time browse a preferred category, 20% explore something new
            if random.random() < 0.8:
                cat = random.choice(pref_cats)
            else:
                cat = random.choice(CATEGORIES)

            cat_products = prod_by_cat[cat]
            if cat_products.empty:
                continue
            meta = CATEGORY_TREE[cat]
            budget_matches = cat_products[cat_products.price.apply(
                lambda p: price_fits_budget(p, meta["price_range"][0], meta["price_range"][1], tier))]
            pool = budget_matches if len(budget_matches) >= 3 else cat_products
            product = pool.sample(1).iloc[0]

            days_ago = random.randint(0, 180)
            ts = now - timedelta(days=days_ago, hours=random.randint(0, 23))

            # search event
            if random.random() < 0.4:
                rows.append(_mk_row(iid, u.user_id, product.product_id, "search", ts)); iid += 1

            for stage, p_stage in zip(INTERACTION_FUNNEL, FUNNEL_DROPOFF):
                if random.random() <= p_stage:
                    stage_ts = ts + timedelta(minutes=random.randint(0, 200))
                    rows.append(_mk_row(iid, u.user_id, product.product_id, stage, stage_ts)); iid += 1
                    if stage == "purchase" and random.random() < 0.65:
                        rating_val = int(np.clip(np.round(np.random.normal(4.2, 0.8)), 1, 5))
                        rows.append(_mk_row(iid, u.user_id, product.product_id, "rating",
                                             stage_ts + timedelta(days=random.randint(1, 10)),
                                             rating_value=rating_val))
                        iid += 1
                    # Cross-sell: same basket (same day) often also buys a complementary
                    # product from the same category - this is what makes "frequently
                    # bought together" associations learnable from the order data.
                    if stage == "purchase" and random.random() < 0.55:
                        companion_pool = cat_products[cat_products.product_id != product.product_id]
                        if not companion_pool.empty:
                            companion = companion_pool.sample(1).iloc[0]
                            companion_ts = stage_ts + timedelta(minutes=random.randint(1, 15))
                            rows.append(_mk_row(iid, u.user_id, companion.product_id, "purchase",
                                                 companion_ts))
                            iid += 1
                else:
                    break
    return pd.DataFrame(rows)


def _mk_row(iid, uid, pid, itype, ts, rating_value=None):
    return {
        "interaction_id": iid,
        "user_id": uid,
        "product_id": pid,
        "interaction_type": itype,
        "timestamp": ts.isoformat(timespec="seconds"),
        "rating_value": rating_value,
    }


# ---------------------------------------------------------------------------
# 4. ORDERS / ORDER_ITEMS  (derived from 'purchase' interactions)
# ---------------------------------------------------------------------------
def generate_orders(interactions_df, products_df):
    purchases = interactions_df[interactions_df.interaction_type == "purchase"].copy()
    purchases = purchases.sort_values("timestamp")
    price_map = products_df.set_index("product_id")["price"].to_dict()

    orders, order_items = [], []
    oid = 1
    for (uid, ts), grp in purchases.groupby(["user_id", purchases.timestamp.str[:10]]):
        total = 0
        items = []
        for _, row in grp.iterrows():
            qty = random.choice([1, 1, 1, 2])
            price = price_map.get(row.product_id, 0)
            total += price * qty
            items.append((row.product_id, qty, price))
        orders.append({
            "order_id": oid,
            "user_id": uid,
            "total_amount": total,
            "order_date": ts + " 00:00:00" if len(ts) == 10 else ts,
            "status": random.choice(["delivered", "delivered", "delivered", "shipped", "processing"]),
        })
        for pid, qty, price in items:
            order_items.append({
                "order_item_id": len(order_items) + 1,
                "order_id": oid,
                "product_id": pid,
                "quantity": qty,
                "price": price,
            })
        oid += 1
    return pd.DataFrame(orders), pd.DataFrame(order_items)


# ---------------------------------------------------------------------------
# 5. REVIEWS (derived from 'rating' interactions)
# ---------------------------------------------------------------------------
REVIEW_PHRASES = {
    5: ["Excellent product, exceeded expectations.", "Great value for money, highly recommend.",
        "Works perfectly, very happy with this purchase."],
    4: ["Good quality overall, minor issues only.", "Does the job well, satisfied with it.",
        "Solid pick, would buy again."],
    3: ["Decent but nothing special.", "Average experience, meets basic needs.",
        "It's okay for the price."],
    2: ["Below expectations, had some problems.", "Not great quality, wouldn't recommend."],
    1: ["Disappointed with this purchase.", "Poor experience, needs improvement."],
}


def generate_reviews(interactions_df):
    ratings = interactions_df[interactions_df.interaction_type == "rating"].copy()
    rows = []
    for i, (_, r) in enumerate(ratings.iterrows(), start=1):
        rating_val = int(r.rating_value)
        rows.append({
            "review_id": i,
            "user_id": r.user_id,
            "product_id": r.product_id,
            "rating": rating_val,
            "review_text": random.choice(REVIEW_PHRASES[rating_val]),
            "created_at": r.timestamp,
        })
    return pd.DataFrame(rows)


def main():
    print("Generating synthetic e-commerce dataset (seed=42)...")
    products_df = generate_products(n_per_subcat=8)
    users_df = generate_users(n=150)
    interactions_df = generate_interactions(users_df, products_df)
    orders_df, order_items_df = generate_orders(interactions_df, products_df)
    reviews_df = generate_reviews(interactions_df)

    # recompute product rating as avg of generated reviews (falls back to synthetic base rating)
    avg_rating = reviews_df.groupby("product_id")["rating"].mean()
    products_df["rating"] = products_df["product_id"].map(avg_rating).fillna(products_df["rating"]).round(1)

    users_public = users_df.drop(columns=["_pref_categories", "_budget_tier"])

    products_df.to_csv(f"{OUT_DIR}/products.csv", index=False)
    users_public.to_csv(f"{OUT_DIR}/users.csv", index=False)
    interactions_df.drop(columns=["rating_value"]).to_csv(f"{OUT_DIR}/interactions.csv", index=False)
    orders_df.to_csv(f"{OUT_DIR}/orders.csv", index=False)
    order_items_df.to_csv(f"{OUT_DIR}/order_items.csv", index=False)
    reviews_df.to_csv(f"{OUT_DIR}/reviews.csv", index=False)

    print(f"products: {len(products_df)}, users: {len(users_df)}, "
          f"interactions: {len(interactions_df)}, orders: {len(orders_df)}, "
          f"order_items: {len(order_items_df)}, reviews: {len(reviews_df)}")
    print(f"Saved CSVs to {OUT_DIR}/")


if __name__ == "__main__":
    main()
