#!/usr/bin/env python3
"""Production build step for single-origin deployments (Vercel).

Vercel runs this as the project's Build Command, after it has installed
``requirements.txt`` and before it packages the FastAPI function. It prepares
everything the function needs at runtime, so no request ever has to train a
model or build the UI:

1. checks the configuration (a PostgreSQL database is mandatory here, and the
   production secrets must be set when ``ENVIRONMENT=production``)
2. ``alembic upgrade head``
3. seeds the synthetic dataset - only if the database is empty
4. optionally rolls the synthetic timeline forward (``DEMO_TIMELINE_AUTOSHIFT``)
5. trains all five models into ``ml/models`` (bundled with the function)
6. runs the feature-store and review-scoring jobs once
7. builds the React frontend into ``frontend/dist`` (served by FastAPI for
   client-side routes) and copies it to ``public/`` (served by the CDN)

Usage::

    python scripts/vercel_build.py                 # everything
    python scripts/vercel_build.py --skip-frontend # backend only
    python scripts/vercel_build.py --skip-db       # frontend only (no database needed)

Any failing step fails the build, so a broken release never replaces the live one.
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
FRONTEND = REPO_ROOT / "frontend"
PUBLIC = REPO_ROOT / "public"

# Direct (non-pooled) connection strings are preferred for migrations and the bulk
# seed. These are the names the Vercel Neon / Postgres integrations provide.
DIRECT_URL_VARS = ("DATABASE_URL_UNPOOLED", "POSTGRES_URL_NON_POOLING")


class BuildError(RuntimeError):
    pass


def log(message: str) -> None:
    print(f"[build] {message}", flush=True)


def run(args: list[str], *, env: dict[str, str] | None = None, cwd: Path = REPO_ROOT) -> None:
    started = time.perf_counter()
    log("$ " + " ".join(args))
    result = subprocess.run(args, cwd=cwd, env=env)
    if result.returncode != 0:
        raise BuildError(f"command failed with exit code {result.returncode}: {' '.join(args)}")
    log(f"  done in {time.perf_counter() - started:.1f}s")


def python_env() -> dict[str, str]:
    env = dict(os.environ)
    paths = [str(REPO_ROOT), str(REPO_ROOT / "backend")]
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env.setdefault("LOG_JSON", "false")
    return env


def build_database_env() -> dict[str, str]:
    """Environment for DB-mutating steps: same settings, direct connection if offered."""
    env = python_env()
    for name in DIRECT_URL_VARS:
        if env.get(name, "").strip():
            env["DATABASE_URL"] = env[name].strip()
            log(f"using {name} (direct connection) for build-time database work")
            break
    return env


def check_configuration(env: dict[str, str]) -> None:
    """Fail early, with an actionable message, instead of shipping a broken function."""
    sys.path[:0] = [str(REPO_ROOT), str(REPO_ROOT / "backend")]
    os.environ.update({k: v for k, v in env.items() if k == "DATABASE_URL"})
    from app.core.config import get_settings, reset_settings_cache

    reset_settings_cache()
    settings = get_settings()
    if settings.is_sqlite:
        raise BuildError(
            "No PostgreSQL database is configured. Serverless functions have a read-only, "
            "ephemeral filesystem, so SQLite cannot be used here. Connect a Postgres database "
            "(for example Neon's free plan from the Vercel Marketplace, which sets DATABASE_URL) "
            "and redeploy."
        )
    problems = settings.validate_production()
    if problems:
        raise BuildError("Production configuration is incomplete: " + "; ".join(problems)
                         + ". Set these as environment variables in the hosting dashboard.")
    log(f"configuration ok (environment={settings.ENVIRONMENT}, database=postgresql)")


def database_steps(env: dict[str, str], args: argparse.Namespace) -> None:
    py = sys.executable
    is_preview = os.environ.get("VERCEL_ENV") == "preview"
    if is_preview and not args.allow_preview_writes:
        log("preview deployment: skipping migrations, seeding and timeline shift "
            "(set ALLOW_PREVIEW_DB_WRITES=1 if previews use their own database branch)")
    else:
        run([py, "-m", "alembic", "upgrade", "head"], env=env)
        run([py, "scripts/seed_database.py", "--no-csv"], env=env)
        run([py, "scripts/ensure_admin.py"], env=env)
        if env.get("DEMO_TIMELINE_AUTOSHIFT", "").lower() in ("1", "true", "yes"):
            run([py, "-m", "app.workers.runner", "--task", "refresh_demo_timeline"], env=env)

    model_dir = Path(env.get("MODEL_PATH") or REPO_ROOT / "ml" / "models")
    if not model_dir.is_absolute():
        model_dir = REPO_ROOT / model_dir
    # Each build ships exactly one freshly trained version of every model.
    for child in model_dir.glob("*"):
        if child.name != ".gitkeep":
            shutil.rmtree(child) if child.is_dir() else child.unlink()
    run([py, "scripts/train_all.py", "--quiet"], env=env)

    if not is_preview or args.allow_preview_writes:
        for task in ("compute_feature_store", "score_pending_reviews"):
            run([py, "-m", "app.workers.runner", "--task", task], env=env)


def frontend_steps() -> None:
    npm = shutil.which("npm")
    if npm is None:
        raise BuildError("npm is not available in the build image; cannot build the frontend.")
    env = dict(os.environ)
    # Same-origin: the SPA calls /api/v1 on the host that served it.
    env["VITE_API_BASE_URL"] = ""
    run([npm, "ci", "--no-audit", "--no-fund"], env=env, cwd=FRONTEND)
    run([npm, "run", "build"], env=env, cwd=FRONTEND)
    dist = FRONTEND / "dist"
    if not (dist / "index.html").is_file():
        raise BuildError("frontend build did not produce dist/index.html")
    if PUBLIC.exists():
        shutil.rmtree(PUBLIC)
    shutil.copytree(dist, PUBLIC)
    log(f"frontend copied to {PUBLIC.relative_to(REPO_ROOT)}/ for the CDN")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--skip-frontend", action="store_true")
    parser.add_argument("--skip-db", action="store_true", help="skip configuration, database and training")
    parser.add_argument("--allow-preview-writes", action="store_true",
                        default=os.environ.get("ALLOW_PREVIEW_DB_WRITES", "").lower() in ("1", "true", "yes"))
    args = parser.parse_args()

    started = time.perf_counter()
    try:
        if not args.skip_db:
            env = build_database_env()
            check_configuration(env)
            database_steps(env, args)
        if not args.skip_frontend:
            frontend_steps()
    except BuildError as exc:
        log(f"FAILED: {exc}")
        return 1
    log(f"build finished in {time.perf_counter() - started:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
