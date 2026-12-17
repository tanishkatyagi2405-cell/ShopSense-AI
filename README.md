# ShopSense AI — AI-Powered E-Commerce Recommendation & Personalization Platform

> "From What You Buy to What You May Need Next — AI-Powered Personalized Shopping."

A working, end-to-end e-commerce platform demonstrating how Machine Learning,
Recommendation Systems, NLP-style query parsing, databases, REST APIs, and web
development combine to solve real personalization problems. Built for academic
seminars, portfolios, and live demonstration.

**This is a running application, not a mockup.** Every recommendation, search
result, explanation, comparison verdict, and analytics number on the admin
dashboard is computed live from a trained ML pipeline and a real (synthetic)
database — nothing is hardcoded.

---

## 1. Quick Start

```bash
# 1. Create a virtual environment (recommended)
python3 -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

# 2. Install dependencies
pip install -r requirements.txt

# 3. Copy environment config
cp .env.example .env
# (edit .env if you want to change the admin password / secret key)

# 4. Generate the synthetic dataset
python3 data/generate_dataset.py

# 5. Initialize + seed the database (creates SQLite DB, admin + demo users)
python3 -c "from database.seed import seed_database; seed_database(force=True)"

# 6. Train all ML models (content-based, collaborative, popularity/trending,
#    clustering, association rules) and run the offline evaluation
python3 -m ml.train_models

# 7. Run the app
python3 app.py
```

Then open **http://127.0.0.1:5000**

### Demo Logins
| Role  | Email | Password |
|-------|-------|----------|
| Admin | `admin@example.com` | `Admin@12345` |
| User  | `user1@example.com` (or `user2`...`user150`) | `Demo@1234` |

Or register a brand-new account to see the **cold-start onboarding flow** live.

---

## 2. What's Implemented (mapped to the original feature spec)

| # | Feature | Where |
|---|---------|-------|
| 1 | AI Shopping Assistant (natural-language search) | `services/search_service.py`, `/assistant` |
| 2 | Explainable Recommendations | `services/explanation_service.py` |
| 3 | Personal Shopping Profile | `services/profile_service.py`, `/profile` |
| 4 | Cold-Start Recommendation + onboarding | `routes/auth.py` (`/onboarding`), `recommendation_service._cold_start_recommend` |
| 5 | "Why this product?" | Product detail page, explanation engine |
| 6 | AI Product Comparison | `services/comparison_service.py`, `/compare` |
| 7 | Trending Product Engine (weighted, not just sales) | `ml/popularity.py` |
| 8 | Customer Segmentation (K-Means) | `ml/clustering.py` |
| 9 | Admin AI Analytics Dashboard | `services/analytics_service.py`, `/admin` |
| — | ML Pipeline (clean → features → models → eval → save) | `ml/train_models.py` |
| — | Hybrid Recommendation Engine (configurable weights) | `ml/hybrid.py`, `config.py` |
| — | Database (7 tables, normalized) | `database/schema.sql` |
| — | Auth & security (hashed passwords, sessions, roles) | `routes/auth.py` |
| — | REST API | `routes/api.py` |
| — | Frequently Bought Together (association mining) | `ml/association.py` |
| — | Intelligent Search | `services/search_service.py`, `/search` |
| — | Recommendation Evaluation (P@K/R@K/F1/HitRate/MAP/NDCG/Coverage/Diversity) | `ml/evaluation.py` |
| — | Logging | `logs/app.log`, `logs/error.log` |
| — | Error handling | `app.py` error handlers, try/except throughout services |
| — | Unit tests | `tests/test_core.py` |

**Not implemented** (out of scope for this build, listed honestly rather than
silently skipped): sentiment analysis of reviews, review summarization,
price-drop alerts, CLV prediction, fraud detection, voice search, A/B testing
framework. These are natural "Phase 16+" extensions — the architecture
(modular `services/` + `ml/` layers) is built to accommodate them.

---

## 3. Why SQLite Instead of MySQL/PostgreSQL

The project spec calls for MySQL/PostgreSQL. This build uses **SQLite** so
that it runs anywhere with zero external setup — exactly what a seminar/live
demo needs. The schema (`database/schema.sql`) is portable, standard SQL, and
`database/connection.py` is the single choke point all queries go through.
To move to PostgreSQL/MySQL for a real deployment:

1. Swap `sqlite3.connect(...)` in `database/connection.py` for
   `psycopg2.connect(...)` (Postgres) or `mysql.connector.connect(...)` (MySQL)
2. Change `AUTOINCREMENT` → `SERIAL` (Postgres) / `AUTO_INCREMENT` (MySQL) in
   `schema.sql`
3. Nothing else changes — routes and services never touch a table directly,
   they only call `get_db_connection()`.

---

## 4. System Architecture

```
                    USER
                      |
                      v
              HTML/CSS/JS/Bootstrap 5
                      |
                      v
                  Flask (app.py)
                      |
      +---------------+----------------+
      v               v                v
Authentication      REST API       Business Logic
 (routes/auth)     (routes/api)    (routes/products, admin)
      |               |                |
      +---------------+----------------+
                      v
             Recommendation Service
           (services/recommendation_service.py)
                      |
      +---------------+----------------+
      v               v                v
Content-Based   Collaborative      Popularity /
(TF-IDF+Cosine)  (SVD Matrix        Trending
                  Factorization)   (weighted, recency-aware)
      |               |                |
      +---------------+----------------+
                      v
              Hybrid Ranking (ml/hybrid.py)
              configurable weighted blend
                      |
                      v
          Explainable AI (services/explanation_service.py)
                      |
                      v
              Personalized Results
                      |
                      v
                 SQLite / PostgreSQL
                      |
          +-----------+-----------+
          v                       v
   Admin Dashboard           User Profile
  (Customer Segmentation,   (Dynamic Preferences,
   Sales Analytics,          Interaction History)
   Rec. Analytics)
```

---

## 5. ML Pipeline

```
Raw Dataset (synthetic, seed=42)
     |
Data Cleaning (dedup, missing values)
     |
Outlier Analysis (per-category price clipping)
     |
Feature Engineering (implicit-feedback weighting)
     |
User-Item Affinity Matrix
     |
     +--> Content-Based Model (TF-IDF + Cosine Similarity)
     +--> Collaborative Model (Truncated SVD, 20 latent factors)
     +--> Popularity + Trending Scores (weighted, recency-aware)
     +--> Association Rules (co-purchase lift, "frequently bought together")
     +--> Customer Segmentation (K-Means, RFM-style features)
     |
Hybrid Recommendation Engine (weighted blend, config.py)
     |
Evaluation (Precision@K, Recall@K, F1, Hit Rate, MAP, NDCG, Coverage, Diversity)
     |
Model Saving (models/*.pkl via joblib)
     |
Recommendation API / Web Application
```

Run `python3 -m ml.train_models` any time you want to retrain (e.g. after
regenerating the dataset). It prints an evaluation table comparing Popularity
vs Content-Based vs Collaborative vs Hybrid — in our runs, **Hybrid wins on
every single metric**, which is the point of building a hybrid system in the
first place (see `models/evaluation_results.json` after training, and the
"Recommendation Model Evaluation" panel on `/admin`).

### Why each algorithm was chosen
- **TF-IDF + Cosine Similarity (content-based)**: robust to description length,
  down-weights generic words, needs zero interaction history — ideal for
  cold-start and "similar products."
- **Truncated SVD (collaborative filtering)**: learns latent taste dimensions
  from a sparse user-item matrix; more robust to sparsity than raw user/item
  cosine similarity; standard, well-understood matrix factorization approach.
- **K-Means (customer segmentation)**: fast, every customer gets assigned a
  segment (unlike density-based clustering), and centroids are directly
  interpretable in RFM terms.
- **Lift-based association mining**: identifies genuinely correlated
  co-purchases rather than pairs that just happen to both be popular.
- **Weighted hybrid blend**: each individual model has a specific blind spot;
  blending compensates for cold-start / sparsity / genericness weaknesses.

### Hybrid weights (configurable in `config.py`)
```python
HYBRID_WEIGHTS = {
    "content": 0.30,
    "collaborative": 0.30,
    "preference": 0.15,
    "popularity": 0.15,
    "trending": 0.10,
}
```

---

## 6. Database Schema (ER Overview)

```
users (user_id PK) ----< user_interests (user_id, category)
  |
  |----< interactions (user_id, product_id, interaction_type, timestamp)
  |----< orders (order_id PK, user_id) ----< order_items (order_id, product_id)
  |----< reviews (user_id, product_id, rating, review_text)
  |----< recommendations (user_id, product_id, score, explanation, clicked)
  |
products (product_id PK) ----< [interactions, order_items, reviews, recommendations]
```

Full DDL: `database/schema.sql`.

---

## 7. REST API Reference

Base URL: `http://127.0.0.1:5000/api`

| Method | Endpoint | Description |
|--------|----------|--------------|
| POST | `/register` | Create a new account |
| POST | `/login` | Log in (sets session cookie) |
| GET | `/products?category=&limit=` | List products |
| GET | `/products/<id>` | Product detail |
| GET | `/recommendations/<user_id>?top_k=` | Personalized (or cold-start) recommendations |
| POST | `/interactions` | Log a view/click/wishlist/cart/purchase event (auth required) |
| POST | `/search` | AI shopping assistant / NLP search — body: `{"query": "..."}` |
| GET | `/trending?limit=` | Trending products |
| GET | `/similar-products/<id>?top_n=` | Content-based similar products |
| POST | `/compare` | Compare 2-4 products — body: `{"product_ids": [1,2,3]}` |
| GET | `/user/profile` | Current user's dynamic preference profile (auth required) |
| GET | `/admin/analytics` | Full analytics payload (admin only) |

All endpoints return JSON with proper HTTP status codes (200/201/400/401/403/404/409/500).

---

## 8. Project Structure

```
ecommerce_ai/
├── app.py                     # Flask entry point
├── config.py                  # Central configuration (env-driven)
├── logging_setup.py           # logs/app.log + logs/error.log
├── utils.py                   # login_required / admin_required decorators
├── requirements.txt
├── .env.example
│
├── data/
│   ├── generate_dataset.py    # Synthetic, reproducible (seed=42) dataset generator
│   └── processed/             # Generated CSVs (products/users/interactions/orders/...)
│
├── database/
│   ├── schema.sql
│   ├── connection.py
│   └── seed.py
│
├── ml/
│   ├── preprocessing.py       # Cleaning + user-item matrix construction
│   ├── content_based.py       # TF-IDF + cosine similarity
│   ├── collaborative.py       # SVD matrix factorization
│   ├── popularity.py          # Popularity + trending engine
│   ├── clustering.py          # K-Means customer segmentation
│   ├── association.py         # Frequently-bought-together (lift)
│   ├── hybrid.py               # Weighted hybrid recommender
│   ├── evaluation.py          # P@K/R@K/F1/HitRate/MAP/NDCG/Coverage/Diversity
│   └── train_models.py        # Orchestrates the full pipeline
│
├── services/                  # Business logic layer used by routes/
│   ├── model_registry.py
│   ├── profile_service.py
│   ├── explanation_service.py
│   ├── recommendation_service.py
│   ├── search_service.py
│   ├── comparison_service.py
│   ├── analytics_service.py
│   └── interaction_service.py
│
├── routes/
│   ├── auth.py
│   ├── products.py
│   ├── api.py
│   └── admin.py
│
├── templates/  (Bootstrap 5 + Font Awesome, Chart.js on admin dashboard)
├── static/{css,js,images}/
├── models/                    # Saved .pkl models + evaluation_results.json
├── logs/
└── tests/test_core.py
```

---

## 9. Seminar Demonstration Flow (10-15 min)

1. Register a new user → select interests during onboarding
2. Homepage shows **cold-start** recommendations (interest + popularity + trending)
3. Search: *"Gaming laptop under ₹70,000"* → AI assistant parses category + budget
4. Open a product → interaction is logged → see **"Why this product?"**
5. Add to wishlist/cart → refresh `/recommendations` → watch it shift toward
   your actual behavior (now driven by content + collaborative signals, not
   just cold-start)
6. Compare 2-4 products → see the generated AI verdict
7. Ask the AI Shopping Assistant a full sentence query
8. Log in as admin → show Sales Analytics, Customer Segmentation, Trending,
   Recommendation Analytics, and the model evaluation comparison table

## 10. Deployment Notes

- Set real values in `.env` (`SECRET_KEY` especially) before any public deployment.
- Switch `DB_ENGINE` to Postgres/MySQL per §3 for production traffic.
- Run behind a production WSGI server (gunicorn/uwsgi) instead of `app.run()`.
- Platforms this deploys cleanly to: Render, Railway, PythonAnywhere, AWS
  Elastic Beanstalk, Azure App Service — all support `pip install -r
  requirements.txt` + a WSGI entrypoint (`app:app`).
- `logs/` and `database/ecommerce.db` should be excluded from version control
  (see `.gitignore`) and backed by persistent storage/managed DB in production.

## 11. Running Tests

```bash
python3 -m unittest tests.test_core -v
```
