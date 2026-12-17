-- schema.sql
-- Normalized schema for the AI-Powered E-Commerce Recommendation Platform.
-- Written to be SQLite-compatible for local/demo use (see database/connection.py).
-- To move to PostgreSQL/MySQL: change AUTOINCREMENT -> SERIAL / AUTO_INCREMENT,
-- and TEXT timestamp columns -> TIMESTAMP.

CREATE TABLE IF NOT EXISTS users (
    user_id        INTEGER PRIMARY KEY AUTOINCREMENT,
    name           TEXT NOT NULL,
    email          TEXT NOT NULL UNIQUE,
    password_hash  TEXT NOT NULL,
    role           TEXT NOT NULL DEFAULT 'user',   -- 'user' | 'admin'
    created_at     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS user_interests (
    user_id     INTEGER NOT NULL,
    category    TEXT NOT NULL,
    PRIMARY KEY (user_id, category),
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);

CREATE TABLE IF NOT EXISTS products (
    product_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    product_name   TEXT NOT NULL,
    category       TEXT NOT NULL,
    subcategory    TEXT NOT NULL,
    brand          TEXT NOT NULL,
    price          REAL NOT NULL,
    rating         REAL NOT NULL DEFAULT 0,
    description    TEXT,
    stock          INTEGER NOT NULL DEFAULT 0,
    image_url      TEXT
);

CREATE TABLE IF NOT EXISTS interactions (
    interaction_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id            INTEGER NOT NULL,
    product_id         INTEGER NOT NULL,
    interaction_type   TEXT NOT NULL,  -- view|search|click|wishlist|cart|purchase|rating
    timestamp          TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(user_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);

CREATE TABLE IF NOT EXISTS orders (
    order_id       INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id        INTEGER NOT NULL,
    total_amount   REAL NOT NULL,
    order_date     TEXT NOT NULL,
    status         TEXT NOT NULL DEFAULT 'processing',
    FOREIGN KEY (user_id) REFERENCES users(user_id)
);

CREATE TABLE IF NOT EXISTS order_items (
    order_item_id  INTEGER PRIMARY KEY AUTOINCREMENT,
    order_id       INTEGER NOT NULL,
    product_id     INTEGER NOT NULL,
    quantity       INTEGER NOT NULL DEFAULT 1,
    price          REAL NOT NULL,
    FOREIGN KEY (order_id) REFERENCES orders(order_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);

CREATE TABLE IF NOT EXISTS reviews (
    review_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id       INTEGER NOT NULL,
    product_id    INTEGER NOT NULL,
    rating        INTEGER NOT NULL,
    review_text   TEXT,
    created_at    TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(user_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);

CREATE TABLE IF NOT EXISTS recommendations (
    recommendation_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id                INTEGER NOT NULL,
    product_id             INTEGER NOT NULL,
    score                  REAL NOT NULL,
    recommendation_type    TEXT NOT NULL,  -- content|collaborative|popularity|hybrid|cold_start
    explanation             TEXT,
    created_at              TEXT NOT NULL,
    clicked                 INTEGER NOT NULL DEFAULT 0,
    FOREIGN KEY (user_id) REFERENCES users(user_id),
    FOREIGN KEY (product_id) REFERENCES products(product_id)
);

CREATE INDEX IF NOT EXISTS idx_interactions_user ON interactions(user_id);
CREATE INDEX IF NOT EXISTS idx_interactions_product ON interactions(product_id);
CREATE INDEX IF NOT EXISTS idx_products_category ON products(category);
CREATE INDEX IF NOT EXISTS idx_recommendations_user ON recommendations(user_id);
