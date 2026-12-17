"""
database/connection.py

Provides a single get_db_connection() used across the app. Uses SQLite so the
project runs anywhere with zero external setup (per project requirement:
"suitable for a seminar / live demonstration"). The schema (schema.sql) is
plain, portable SQL and the same design maps directly onto PostgreSQL/MySQL -
swap this module's driver (psycopg2 / mysql-connector) and the rest of the
app (routes/, services/) does not need to change, since all queries go
through this one connection layer.
"""

import os
import sqlite3
import logging

from config import config

logger = logging.getLogger("ecommerce_ai")


def get_db_connection():
    """Return a sqlite3 connection with row access by column name."""
    os.makedirs(os.path.dirname(config.SQLITE_PATH), exist_ok=True)
    conn = sqlite3.connect(config.SQLITE_PATH)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    return conn


def init_db():
    """Create tables from schema.sql if they do not already exist."""
    schema_path = os.path.join(os.path.dirname(__file__), "schema.sql")
    with open(schema_path, "r") as f:
        schema_sql = f.read()
    conn = get_db_connection()
    try:
        conn.executescript(schema_sql)
        conn.commit()
        logger.info("Database schema initialized.")
    except Exception as e:
        logger.error(f"Failed to initialize schema: {e}")
        raise
    finally:
        conn.close()


def table_is_empty(table_name):
    conn = get_db_connection()
    try:
        cur = conn.execute(f"SELECT COUNT(*) as c FROM {table_name}")
        return cur.fetchone()["c"] == 0
    finally:
        conn.close()
