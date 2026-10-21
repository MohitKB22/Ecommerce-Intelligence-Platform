"""Hosted-deployment behaviour: connection strings, serverless engine options,
single-origin frontend serving, security headers, telemetry flushing, scheduled
maintenance and the demo timeline roll-forward.

These guard the code paths that only run outside a developer laptop (Vercel +
managed PostgreSQL), which the original suite never exercised.
"""
from __future__ import annotations

from contextlib import contextmanager
from datetime import datetime, timedelta, timezone

import pytest

# ---------------------------------------------------------------------------
# connection strings
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("postgres://u:p@host/db", "postgresql+psycopg://u:p@host/db"),
        ("postgresql://u:p@host/db?sslmode=require", "postgresql+psycopg://u:p@host/db?sslmode=require"),
        ("postgresql+psycopg2://u:p@host/db", "postgresql+psycopg://u:p@host/db"),
        ("postgresql+psycopg://u:p@host/db", "postgresql+psycopg://u:p@host/db"),
        ("sqlite:///./data/x.db", "sqlite:///./data/x.db"),
        ("  postgres://u:p@h/db  ", "postgresql+psycopg://u:p@h/db"),
        # Prisma-only options are not libpq options and would make connect() fail.
        ("postgres://u:p@h/db?pgbouncer=true&sslmode=require&connect_timeout=15",
         "postgresql+psycopg://u:p@h/db?sslmode=require&connect_timeout=15"),
        ("postgres://u:p@h/db?pgbouncer=true", "postgresql+psycopg://u:p@h/db"),
    ],
)
def test_provider_database_urls_are_normalised_to_psycopg3(raw, expected):
    from app.core.config import normalise_database_url

    assert normalise_database_url(raw) == expected


def test_settings_fall_back_to_integration_variable_names(monkeypatch):
    from app.core.config import Settings

    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.setenv("POSTGRES_URL", "postgres://u:p@ep-x-pooler.us-east-1.aws.neon.tech/neondb?sslmode=require")
    settings = Settings(_env_file=None)
    assert settings.DATABASE_URL == (
        "postgresql+psycopg://u:p@ep-x-pooler.us-east-1.aws.neon.tech/neondb?sslmode=require"
    )
    assert not settings.is_sqlite


def test_explicit_database_url_wins_over_fallbacks(monkeypatch):
    from app.core.config import Settings

    monkeypatch.setenv("DATABASE_URL", "postgres://a:b@primary/db")
    monkeypatch.setenv("POSTGRES_URL", "postgres://c:d@other/db")
    assert Settings(_env_file=None).DATABASE_URL == "postgresql+psycopg://a:b@primary/db"


def test_production_still_rejects_sqlite_and_default_secrets(monkeypatch):
    from app.core.config import Settings

    for name in ("DATABASE_URL", "POSTGRES_URL", "DATABASE_URL_UNPOOLED", "POSTGRES_URL_NON_POOLING",
                 "SECRET_KEY", "ADMIN_PASSWORD"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("ENVIRONMENT", "production")
    problems = " ".join(Settings(_env_file=None).validate_production())
    assert "SQLite" in problems and "SECRET_KEY" in problems and "ADMIN_PASSWORD" in problems


# ---------------------------------------------------------------------------
# engine options
# ---------------------------------------------------------------------------


def test_serverless_engine_uses_a_small_pool_and_pooler_safe_statements(monkeypatch):
    from app.core import db
    from app.core.config import settings

    monkeypatch.setenv("VERCEL", "1")
    assert settings.is_serverless
    kwargs = db._engine_kwargs("postgresql+psycopg://u:p@ep-x-pooler.us-east-1.aws.neon.tech/neondb")
    assert kwargs["pool_size"] <= 2 and kwargs["max_overflow"] <= 3
    assert kwargs["pool_pre_ping"] is True
    assert kwargs["connect_args"]["prepare_threshold"] is None


def test_direct_connections_keep_prepared_statements(monkeypatch):
    from app.core import db

    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.delenv("AWS_LAMBDA_FUNCTION_NAME", raising=False)
    kwargs = db._engine_kwargs("postgresql+psycopg://u:p@ep-x.us-east-1.aws.neon.tech/neondb")
    assert "prepare_threshold" not in kwargs["connect_args"]
    assert kwargs["pool_size"] == db.settings.DB_POOL_SIZE


@pytest.mark.parametrize(
    ("url", "pooled"),
    [
        ("postgresql+psycopg://u:p@ep-cool-1-pooler.us-east-2.aws.neon.tech/db", True),
        ("postgresql+psycopg://u:p@aws-0-us-east-1.pooler.supabase.com:6543/postgres", True),
        ("postgresql+psycopg://u:p@db.example.com:5432/app", False),
    ],
)
def test_transaction_pooler_detection(url, pooled):
    from app.core.db import _uses_transaction_pooler

    assert _uses_transaction_pooler(url) is pooled


# ---------------------------------------------------------------------------
# security headers
# ---------------------------------------------------------------------------


def test_api_docs_get_a_policy_that_lets_swagger_load():
    from app.middleware import content_security_policy

    docs = content_security_policy("/docs")
    assert "https://cdn.jsdelivr.net" in docs and "'unsafe-inline'" in docs.split("script-src")[1]
    app_policy = content_security_policy("/")
    assert "cdn.jsdelivr.net" not in app_policy
    assert "script-src" not in app_policy  # falls back to default-src 'self'


def test_production_headers_on_docs_and_api(client, monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "ENVIRONMENT", "production")
    docs = client.get("/docs")
    assert docs.status_code == 200
    assert "cdn.jsdelivr.net" in docs.headers["content-security-policy"]
    api = client.get("/api/v1/health/live")
    assert "cdn.jsdelivr.net" not in api.headers["content-security-policy"]
    assert api.headers["strict-transport-security"].startswith("max-age=")


# ---------------------------------------------------------------------------
# single-origin frontend
# ---------------------------------------------------------------------------


@pytest.fixture()
def spa_client(seeded_db, tmp_path, monkeypatch):
    from fastapi.testclient import TestClient

    from app.core.config import settings
    from app.main import create_app

    dist = tmp_path / "dist"
    (dist / "assets").mkdir(parents=True)
    (dist / "index.html").write_text('<!doctype html><div id="root"></div>'
                                     '<script type="module" src="/assets/app-1a2b.js"></script>')
    (dist / "assets" / "app-1a2b.js").write_text("console.log('app')")
    (dist / "favicon.svg").write_text("<svg/>")
    (tmp_path / "secret.txt").write_text("outside the build directory")
    monkeypatch.setattr(settings, "FRONTEND_DIST_DIR", str(dist))
    with TestClient(create_app()) as client:
        yield client


def test_root_and_client_routes_serve_the_spa(spa_client):
    for path in ("/", "/product/42", "/admin/ml", "/search"):
        response = spa_client.get(path)
        assert response.status_code == 200, path
        assert '<div id="root">' in response.text, path
        assert response.headers["cache-control"] == "no-cache"


def test_hashed_assets_are_served_immutable(spa_client):
    response = spa_client.get("/assets/app-1a2b.js")
    assert response.status_code == 200
    assert "immutable" in response.headers["cache-control"]
    assert spa_client.get("/favicon.svg").text == "<svg/>"


def test_api_routes_still_win_and_unknown_api_paths_stay_json(spa_client):
    assert spa_client.get("/api/v1/health/live").json()["status"] == "alive"
    missing = spa_client.get("/api/v1/definitely-not-a-route")
    assert missing.status_code == 404
    assert missing.json()["error"]["code"] == "not_found"
    assert spa_client.get("/openapi.json").status_code == 200


def test_spa_fallback_cannot_read_outside_the_build(spa_client):
    for path in ("/../secret.txt", "/%2e%2e/secret.txt", "/assets/../../secret.txt"):
        response = spa_client.get(path)
        assert "outside the build directory" not in response.text, path


def test_without_a_build_the_root_still_redirects_to_docs(client):
    response = client.get("/", follow_redirects=False)
    assert response.status_code in (302, 307)
    assert response.headers["location"] == "/docs"


# ---------------------------------------------------------------------------
# prediction telemetry
# ---------------------------------------------------------------------------


def test_prediction_logs_flush_without_a_worker(monkeypatch):
    from app.ml import model_store as ms

    store = ms.ModelStore()
    flushed: list[int] = []
    monkeypatch.setattr(store, "flush_predictions", lambda: flushed.append(len(store.drain_predictions())) or 0)
    for i in range(ms.AUTO_FLUSH_BATCH):
        store._record_prediction({"i": i})
    assert flushed == [ms.AUTO_FLUSH_BATCH]
    assert store.status()["pending_prediction_logs"] == 0


def test_prediction_buffer_is_bounded_when_flushing_fails(monkeypatch):
    from app.ml import model_store as ms

    store = ms.ModelStore()
    monkeypatch.setattr(store, "flush_predictions", lambda: 0)  # database unreachable
    for i in range(ms.MAX_PENDING_PREDICTIONS + 500):
        store._record_prediction({"i": i})
    assert len(store._pending_predictions) == ms.MAX_PENDING_PREDICTIONS
    assert store._pending_predictions[-1]["i"] == ms.MAX_PENDING_PREDICTIONS + 499


def test_auto_flush_persists_rows(seeded_db):
    from sqlalchemy import func, select

    from app.core.db import SessionLocal
    from app.ml import model_store as ms
    from app.models import ModelPrediction

    with SessionLocal() as db:
        before = db.execute(select(func.count(ModelPrediction.id))).scalar_one()
    store = ms.ModelStore()
    for _ in range(ms.AUTO_FLUSH_BATCH):
        store._record_prediction({
            "model_name": "sentiment", "model_version": "vtest", "entity_type": "review", "entity_id": None,
            "prediction": 1.0, "latency_ms": 1.0, "succeeded": True, "error_code": None, "features": {},
            "predicted_at": datetime.now(timezone.utc),
        })
    with SessionLocal() as db:
        after = db.execute(select(func.count(ModelPrediction.id))).scalar_one()
    assert after - before == ms.AUTO_FLUSH_BATCH


# ---------------------------------------------------------------------------
# scheduled maintenance
# ---------------------------------------------------------------------------


def test_maintenance_requires_credentials(client):
    assert client.get("/api/v1/maintenance/run").status_code == 401
    wrong = client.get("/api/v1/maintenance/run", headers={"Authorization": "Bearer nope"})
    assert wrong.status_code == 401


def test_maintenance_runs_with_the_cron_secret(client, trained_models):
    response = client.get("/api/v1/maintenance/run", headers={"Authorization": "Bearer test-cron-secret"})
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["caller"] == "cron"
    assert body["status"] == "ok", body["failed"]
    assert body["results"]["refresh_demo_timeline"]["skipped"]  # disabled by default
    assert body["results"]["compute_feature_store"]["product_features"] > 0


def test_maintenance_accepts_admins_and_rejects_shoppers(client, admin_headers):
    from sqlalchemy import select

    from app.core.db import SessionLocal
    from app.models import User

    assert client.post("/api/v1/maintenance/run", headers=admin_headers).status_code == 200
    with SessionLocal() as db:
        email = db.execute(select(User.email).where(User.role == "user").limit(1)).scalar_one()
    login = client.post("/api/v1/auth/login", json={"email": email, "password": "demo-password"})
    assert login.status_code == 200
    shopper = {"Authorization": f"Bearer {login.json()['access_token']}"}
    assert client.get("/api/v1/maintenance/run", headers=shopper).status_code == 403


def test_maintenance_is_disabled_without_a_configured_secret(client, monkeypatch):
    from app.core.config import settings

    monkeypatch.setattr(settings, "CRON_SECRET", "")
    response = client.get("/api/v1/maintenance/run", headers={"Authorization": "Bearer "})
    assert response.status_code in (401, 403)


# ---------------------------------------------------------------------------
# admin account sync
# ---------------------------------------------------------------------------


def test_ensure_admin_tracks_the_configured_password(client, monkeypatch):
    from app.core.config import settings
    from scripts.ensure_admin import ensure_admin

    original = settings.ADMIN_PASSWORD
    assert ensure_admin() == "unchanged"
    try:
        monkeypatch.setattr(settings, "ADMIN_PASSWORD", "rotated-password-123")
        assert ensure_admin() == "updated: password"
        ok = client.post("/api/v1/auth/login", json={"email": settings.ADMIN_EMAIL, "password": "rotated-password-123"})
        assert ok.status_code == 200 and ok.json()["role"] == "admin"
        old = client.post("/api/v1/auth/login", json={"email": settings.ADMIN_EMAIL, "password": original})
        assert old.status_code == 401
    finally:
        monkeypatch.setattr(settings, "ADMIN_PASSWORD", original)
        ensure_admin()


# ---------------------------------------------------------------------------
# demo timeline roll-forward
# ---------------------------------------------------------------------------


@pytest.fixture()
def timeline_db(tmp_path, monkeypatch):
    """An isolated SQLite database so shifting timestamps cannot disturb other tests."""
    from sqlalchemy import create_engine
    from sqlalchemy.orm import Session

    import app.models  # noqa: F401
    from app.core import db as core_db
    from app.core.config import settings
    from app.workers import tasks

    engine = create_engine(f"sqlite:///{tmp_path / 'timeline.db'}")
    core_db.Base.metadata.create_all(engine)

    @contextmanager
    def scope():
        with Session(engine) as session:
            yield session
            session.commit()

    monkeypatch.setattr(core_db, "engine", engine)
    monkeypatch.setattr(tasks, "session_scope", scope)
    monkeypatch.setattr(settings, "DEMO_TIMELINE_AUTOSHIFT", True)
    return engine


def test_timeline_rolls_forward_in_whole_weeks_and_spares_visitor_rows(timeline_db):
    from sqlalchemy.orm import Session

    from app.models import Order, UserEvent
    from app.workers.tasks import refresh_demo_timeline

    anchor = datetime(2026, 3, 2, 10, 30, 0, 123456, tzinfo=timezone.utc)
    with Session(timeline_db) as session:
        session.add(Order(user_id=1, order_number="SYN-1", placed_at=anchor))
        session.add(UserEvent(session_id="seed", event_type="product_view", product_id=1,
                              occurred_at=anchor - timedelta(days=3)))
        session.add(UserEvent(session_id="visitor", event_type="product_view", product_id=1,
                              occurred_at=anchor + timedelta(days=10)))
        session.commit()

    result = refresh_demo_timeline(now=anchor + timedelta(days=20, hours=5))
    assert result["shift_days"] == 14

    with Session(timeline_db) as session:
        order = session.query(Order).one()
        seeded = session.query(UserEvent).filter_by(session_id="seed").one()
        visitor = session.query(UserEvent).filter_by(session_id="visitor").one()

    def utc(value):
        return value.replace(tzinfo=timezone.utc) if value.tzinfo is None else value

    assert utc(order.placed_at) == anchor + timedelta(days=14)          # microseconds preserved
    assert utc(seeded.occurred_at) == anchor + timedelta(days=11)
    assert utc(visitor.occurred_at) == anchor + timedelta(days=10)      # real traffic untouched
    assert utc(order.placed_at).weekday() == anchor.weekday()           # weekly seasonality intact

    again = refresh_demo_timeline(now=anchor + timedelta(days=20, hours=5))
    assert again["shift_days"] == 0  # idempotent once caught up


def test_timeline_shift_is_off_by_default(timeline_db, monkeypatch):
    from app.core.config import settings
    from app.workers.tasks import refresh_demo_timeline

    monkeypatch.setattr(settings, "DEMO_TIMELINE_AUTOSHIFT", False)
    assert "skipped" in refresh_demo_timeline()
