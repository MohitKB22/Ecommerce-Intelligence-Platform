"""Vercel entrypoint.

Vercel's FastAPI runtime looks for an ASGI ``app`` in a root-level ``index.py``.
The application itself lives in ``backend/app`` and imports the ``ml`` package
from the repository root, so both directories are put on ``sys.path`` first.

Not used by docker compose or ``make dev-backend``, which start
``app.main:app`` directly.
"""
from __future__ import annotations

import sys
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
for _path in (_ROOT / "backend", _ROOT):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from app.main import app  # noqa: E402

__all__ = ["app"]
