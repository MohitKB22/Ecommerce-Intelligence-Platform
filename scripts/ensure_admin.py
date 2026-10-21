#!/usr/bin/env python3
"""Make sure the administrator account matches ADMIN_EMAIL / ADMIN_PASSWORD.

The seed script creates the admin once. Without this step, changing
ADMIN_PASSWORD in the hosting dashboard (or seeding before it was set) would
leave the old password live forever, because seeding skips a populated database.

    python scripts/ensure_admin.py

Idempotent: creates the account if missing, re-hashes the password only when it
no longer matches, and never prints the password.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "backend"))

from app.core.config import settings  # noqa: E402
from app.core.db import session_scope  # noqa: E402
from app.core.security import hash_password, verify_password  # noqa: E402
from app.models import User  # noqa: E402
from sqlalchemy import select  # noqa: E402


def ensure_admin() -> str:
    with session_scope() as db:
        user = db.execute(select(User).where(User.email == settings.ADMIN_EMAIL)).scalars().first()
        if user is None:
            db.add(User(
                email=settings.ADMIN_EMAIL, full_name="Platform Administrator", role="admin",
                password_hash=hash_password(settings.ADMIN_PASSWORD), is_active=True, country="US",
                signup_source="internal", preferred_categories=[], preferred_brands=[],
                price_sensitivity=0.5,
            ))
            return "created"
        changed = []
        if user.role != "admin":
            user.role = "admin"
            changed.append("role")
        if not user.is_active:
            user.is_active = True
            changed.append("is_active")
        if not user.password_hash or not verify_password(settings.ADMIN_PASSWORD, user.password_hash):
            user.password_hash = hash_password(settings.ADMIN_PASSWORD)
            changed.append("password")
        return "updated: " + ", ".join(changed) if changed else "unchanged"


def main() -> int:
    result = ensure_admin()
    print(json.dumps({"admin_email": settings.ADMIN_EMAIL, "result": result}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
