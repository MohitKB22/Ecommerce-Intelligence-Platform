"""Scheduled maintenance entry point.

Deployments without a long-running worker process (Vercel, other serverless
hosts) cannot run the in-process scheduler in `app.workers.runner`. Instead a
scheduler calls this endpoint - Vercel Cron issues `GET` with
`Authorization: Bearer $CRON_SECRET` - and the idempotent worker jobs run inline.

Accepted credentials: the `CRON_SECRET` bearer token, or an admin JWT.
"""
from __future__ import annotations

import hmac
from typing import Any

from fastapi import APIRouter, Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.config import settings
from app.core.errors import AuthenticationError, AuthorizationError
from app.core.security import Principal, get_optional_principal

router = APIRouter(prefix="/maintenance", tags=["maintenance"])
_bearer = HTTPBearer(auto_error=False)

#: Jobs that are safe and useful on every instance type. `refresh_search_index`
#: and `reload_models` are per-process concerns and are left to instance startup.
MAINTENANCE_TASKS = (
    "refresh_demo_timeline",   # no-op unless DEMO_TIMELINE_AUTOSHIFT is enabled
    "flush_prediction_logs",
    "score_pending_reviews",
    "compute_feature_store",
    "refresh_trending_cache",
)


def require_scheduler(
    creds: HTTPAuthorizationCredentials | None = Depends(_bearer),
    principal: Principal | None = Depends(get_optional_principal),
) -> str:
    if principal is not None:
        if not principal.is_admin:
            raise AuthorizationError("Administrator privileges are required for this endpoint.")
        return "admin"
    secret = settings.CRON_SECRET
    if creds is not None and secret and hmac.compare_digest(creds.credentials.encode(), secret.encode()):
        return "cron"
    raise AuthenticationError("A valid CRON_SECRET bearer token or admin token is required.")


def _run(caller: str) -> dict[str, Any]:
    from app.workers.tasks import run_task

    results = {name: run_task(name) for name in MAINTENANCE_TASKS}
    failed = sorted(name for name, result in results.items() if "error" in result)
    return {"caller": caller, "status": "error" if failed else "ok", "failed": failed, "results": results}


@router.get("/run", summary="Run scheduled maintenance jobs (Vercel Cron)",
            responses={401: {"description": "Missing or invalid credentials"}})
def run_maintenance_get(caller: str = Depends(require_scheduler)) -> dict[str, Any]:
    """Flush telemetry, score unscored reviews, recompute features, warm caches."""
    return _run(caller)


@router.post("/run", summary="Run scheduled maintenance jobs",
             responses={401: {"description": "Missing or invalid credentials"}})
def run_maintenance_post(caller: str = Depends(require_scheduler)) -> dict[str, Any]:
    """Same as `GET /maintenance/run`, for schedulers that only send POST."""
    return _run(caller)
