"""Service settings. Secrets come from the environment (loaded from .env in development)."""

import os

PORT = 8081
REQUEST_TIMEOUT_S = 12
MAX_ORDERS_PER_PAGE = 50

DATABASE_URL = "postgresql://orders@localhost:5432/orders"
DB_PASSWORD = os.environ.get("DB_PASSWORD", "")
PAYMENTS_API_KEY = os.environ.get("ANTHROPIC_API_KEY", "")  # legacy name, kept for the old billing client
