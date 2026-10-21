"""Centralised application configuration.

All settings are environment-driven with production-safe defaults. The
application is *dual-mode*: it will use PostgreSQL/Redis when they are
reachable and transparently fall back to SQLite / in-process caching so the
stack is runnable with zero external services.
"""
from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# repo_root/backend/app/core/config.py -> repo_root
REPO_ROOT = Path(__file__).resolve().parents[3]

# Hosting providers (Neon, Supabase, Vercel Postgres, Render, Heroku...) hand out
# `postgres://` or `postgresql://` URLs. SQLAlchemy maps both to the psycopg2
# driver, which this project does not install, so they are rewritten to psycopg 3.
_PG_SCHEME_ALIASES = ("postgres://", "postgresql://", "postgresql+psycopg2://")
# Env vars checked, in order, when DATABASE_URL itself is not set. These are the
# names the Vercel Neon / Postgres integrations inject.
_DATABASE_URL_FALLBACKS = ("POSTGRES_URL", "DATABASE_URL_UNPOOLED", "POSTGRES_URL_NON_POOLING")
_PRISMA_ONLY_PARAMS = {"pgbouncer", "schema", "connection_limit", "pool_timeout"}


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(REPO_ROOT / ".env"),
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # ---- application -------------------------------------------------
    APP_NAME: str = "E-Commerce Intelligence"
    API_V1_PREFIX: str = "/api/v1"
    ENVIRONMENT: Literal["development", "test", "staging", "production"] = "development"
    LOG_LEVEL: str = "INFO"
    LOG_JSON: bool = True
    DEBUG: bool = False

    # ---- storage -----------------------------------------------------
    DATABASE_URL: str = f"sqlite:///{REPO_ROOT / 'data' / 'ecommerce.db'}"
    DB_POOL_SIZE: int = 10
    DB_MAX_OVERFLOW: int = 20
    DB_ECHO: bool = False
    SQL_STATEMENT_TIMEOUT_MS: int = 15000

    REDIS_URL: str = "redis://localhost:6379/0"
    CACHE_ENABLED: bool = True
    CACHE_DEFAULT_TTL: int = 300
    CACHE_MAX_ENTRIES: int = 20000

    VECTOR_DB_URL: str = ""  # empty => local numpy-backed index
    VECTOR_DIM: int = 128

    # ---- security ----------------------------------------------------
    SECRET_KEY: str = "dev-only-insecure-key-change-me"
    JWT_ALGORITHM: str = "HS256"
    ACCESS_TOKEN_EXPIRE_MINUTES: int = 60 * 12
    # Stored as a raw string, not list[str]: pydantic-settings JSON-decodes complex
    # types straight out of the dotenv file BEFORE any validator runs, so the
    # natural comma-separated value in .env raises SettingsError at import time.
    # Parsing happens in the `cors_origins` property instead.
    CORS_ORIGINS: str = "http://localhost:3000,http://localhost:5173"
    RATE_LIMIT_ENABLED: bool = True
    RATE_LIMIT_REQUESTS: int = 300
    RATE_LIMIT_WINDOW_SECONDS: int = 60
    ADMIN_EMAIL: str = "admin@ecommerce-intelligence.local"
    ADMIN_PASSWORD: str = "admin-change-me"
    # Shared secret for scheduled maintenance calls (Vercel Cron sends it as a
    # bearer token). Empty disables token access; admins can still trigger runs.
    CRON_SECRET: str = ""

    # ---- frontend ----------------------------------------------------
    # Built SPA (`npm run build` output) served by the API itself, giving a
    # single-origin deployment (Vercel, or `make build && make dev-backend`).
    # Empty, or a directory without index.html => API-only, as with docker compose.
    FRONTEND_DIST_DIR: str = str(REPO_ROOT / "frontend" / "dist")

    # ---- ml ----------------------------------------------------------
    MODEL_PATH: str = str(REPO_ROOT / "ml" / "models")
    DATA_PATH: str = str(REPO_ROOT / "data")
    ML_AUTOLOAD: bool = True
    ML_DRIFT_THRESHOLD: float = 0.2
    # Hosted demos only: the synthetic dataset ends on the day it was seeded, so
    # every "last 30 days" view slowly empties. When enabled, maintenance rolls
    # the synthetic timeline forward in whole weeks (see refresh_demo_timeline).
    DEMO_TIMELINE_AUTOSHIFT: bool = False

    # ---- workers -----------------------------------------------------
    CELERY_BROKER_URL: str = ""   # empty => in-process thread executor
    CELERY_RESULT_BACKEND: str = ""

    # ---- ranking / recommendation weights (configurable) -------------
    REC_W_COLLABORATIVE: float = 0.35
    REC_W_CONTENT: float = 0.25
    REC_W_POPULARITY: float = 0.15
    REC_W_PERSONALIZATION: float = 0.15
    REC_W_BUSINESS: float = 0.10

    RANK_W_TEXT: float = 0.30
    RANK_W_SEMANTIC: float = 0.25
    RANK_W_POPULARITY: float = 0.12
    RANK_W_RATING: float = 0.10
    RANK_W_CONVERSION: float = 0.10
    RANK_W_PERSONAL: float = 0.08
    RANK_W_AVAILABILITY: float = 0.05

    @model_validator(mode="before")
    @classmethod
    def _database_url_fallbacks(cls, data: Any) -> Any:
        """Accept the connection-string names that hosting integrations inject."""
        if not isinstance(data, dict):
            return data
        if any(key.lower() == "database_url" and str(value or "").strip() for key, value in data.items()):
            return data
        for name in _DATABASE_URL_FALLBACKS:
            value = os.environ.get(name, "").strip()
            if value:
                return {**data, "DATABASE_URL": value}
        return data

    @field_validator("DATABASE_URL")
    @classmethod
    def _normalise_database_url(cls, v: str) -> str:
        return normalise_database_url(v)

    @field_validator("LOG_LEVEL")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.upper()

    @model_validator(mode="after")
    def _anchor_relative_paths(self) -> Settings:
        """Resolve relative paths from `.env` against the repository root.

        `.env.example` uses `./data/...` and `./ml/models`. Left as-is they resolve
        against the *current working directory*, so starting the API from
        `backend/` silently created a second, empty database and could not find
        the trained models. Anchoring them makes every entry point agree.
        """
        self.DATABASE_URL = _anchor_sqlite_url(self.DATABASE_URL)
        self.MODEL_PATH = str(_anchor_path(self.MODEL_PATH))
        self.DATA_PATH = str(_anchor_path(self.DATA_PATH))
        if self.FRONTEND_DIST_DIR:
            self.FRONTEND_DIST_DIR = str(_anchor_path(self.FRONTEND_DIST_DIR))
        if self.is_serverless and ("://localhost" in self.REDIS_URL or "://127.0.0.1" in self.REDIS_URL):
            # A serverless instance never has a Redis next to it; skip the doomed
            # connection attempt on every cold start and use the in-process cache.
            self.REDIS_URL = ""
        return self

    # ---- derived -----------------------------------------------------
    @property
    def cors_origins(self) -> list[str]:
        """Parsed allowlist. Accepts a comma-separated list or a JSON array."""
        raw = (self.CORS_ORIGINS or "").strip()
        if not raw:
            return []
        if raw.startswith("["):
            import json

            try:
                return [str(origin) for origin in json.loads(raw)]
            except (ValueError, TypeError):
                return []
        return [origin.strip() for origin in raw.split(",") if origin.strip()]

    @property
    def is_production(self) -> bool:
        return self.ENVIRONMENT == "production"

    @property
    def is_sqlite(self) -> bool:
        return self.DATABASE_URL.startswith("sqlite")

    @property
    def is_serverless(self) -> bool:
        """True on Vercel / AWS Lambda style platforms (short-lived instances)."""
        return bool(os.environ.get("VERCEL") or os.environ.get("AWS_LAMBDA_FUNCTION_NAME"))

    @property
    def model_dir(self) -> Path:
        p = Path(self.MODEL_PATH)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def data_dir(self) -> Path:
        p = Path(self.DATA_PATH)
        p.mkdir(parents=True, exist_ok=True)
        return p

    @property
    def recommendation_weights(self) -> dict[str, float]:
        return {
            "collaborative": self.REC_W_COLLABORATIVE,
            "content": self.REC_W_CONTENT,
            "popularity": self.REC_W_POPULARITY,
            "personalization": self.REC_W_PERSONALIZATION,
            "business": self.REC_W_BUSINESS,
        }

    @property
    def ranking_weights(self) -> dict[str, float]:
        return {
            "text": self.RANK_W_TEXT,
            "semantic": self.RANK_W_SEMANTIC,
            "popularity": self.RANK_W_POPULARITY,
            "rating": self.RANK_W_RATING,
            "conversion": self.RANK_W_CONVERSION,
            "personal": self.RANK_W_PERSONAL,
            "availability": self.RANK_W_AVAILABILITY,
        }

    def validate_production(self) -> list[str]:
        """Return a list of production-readiness problems (empty == fine)."""
        problems: list[str] = []
        if not self.is_production:
            return problems
        if self.SECRET_KEY == "dev-only-insecure-key-change-me":
            problems.append("SECRET_KEY must be set to a strong random value in production")
        if self.ADMIN_PASSWORD == "admin-change-me":
            problems.append("ADMIN_PASSWORD must be changed in production")
        if self.is_sqlite:
            problems.append("SQLite is not supported in production; set DATABASE_URL to PostgreSQL")
        if self.DEBUG:
            problems.append("DEBUG must be disabled in production")
        return problems


def normalise_database_url(url: str) -> str:
    """`postgres://u:p@h/db` -> `postgresql+psycopg://u:p@h/db`; anything else untouched.

    Prisma-only query parameters (``pgbouncer``, ``schema``, ``connection_limit``,
    ``pool_timeout``) are dropped because libpq rejects unknown options.
    """
    url = (url or "").strip()
    for alias in _PG_SCHEME_ALIASES:
        if url.startswith(alias):
            url = "postgresql+psycopg://" + url[len(alias):]
            break
    if not url.startswith("postgresql+psycopg://") or "?" not in url:
        return url
    base, _, query = url.partition("?")
    kept = [part for part in query.split("&")
            if part and part.split("=", 1)[0].lower() not in _PRISMA_ONLY_PARAMS]
    return f"{base}?{'&'.join(kept)}" if kept else base


def _anchor_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path if path.is_absolute() else (REPO_ROOT / path).resolve()


def _anchor_sqlite_url(url: str) -> str:
    """`sqlite:///./data/x.db` -> `sqlite:////abs/repo/data/x.db`; other URLs untouched."""
    scheme, sep, rest = url.partition(":///")
    if not sep or not scheme.startswith("sqlite"):
        return url
    path, query_sep, query = rest.partition("?")
    if not path or path == ":memory:" or path.startswith("file:"):
        return url
    anchored = _anchor_path(path)
    return f"{scheme}:///{anchored.as_posix()}{query_sep}{query}"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()


def reset_settings_cache() -> None:
    """Used by tests that mutate the environment."""
    get_settings.cache_clear()


settings = get_settings()
