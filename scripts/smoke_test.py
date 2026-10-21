#!/usr/bin/env python3
"""End-to-end smoke test against a running deployment.

Exercises every user-facing feature over real HTTP - storefront, search, all five
ML models, event tracking, the SPA and the API docs - and, when admin credentials
are supplied, the admin analytics and ML-monitoring endpoints.

    python scripts/smoke_test.py http://localhost:8000
    python scripts/smoke_test.py https://your-app.vercel.app --frontend
    SMOKE_ADMIN_EMAIL=... SMOKE_ADMIN_PASSWORD=... python scripts/smoke_test.py URL --frontend

Standard library only, so it runs anywhere. Exit code 0 means every check passed.
Credentials are read from the environment and never printed.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from typing import Any

TIMEOUT = 60  # first request may hit a cold start


class Smoke:
    def __init__(self, base: str) -> None:
        self.base = base.rstrip("/")
        self.failures: list[str] = []
        self.passed = 0
        self.session = f"smoke-{int(time.time())}"

    def request(self, method: str, path: str, *, body: Any = None, token: str | None = None,
                accept: str = "application/json") -> tuple[int, dict[str, str], bytes, float]:
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data=data, method=method)
        req.add_header("Accept", accept)
        req.add_header("X-Session-Id", self.session)
        req.add_header("User-Agent", "eci-smoke-test/1.0")
        if data is not None:
            req.add_header("Content-Type", "application/json")
        if token:
            req.add_header("Authorization", f"Bearer {token}")
        started = time.perf_counter()
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as resp:
                payload = resp.read()
                return resp.status, {k.lower(): v for k, v in resp.headers.items()}, payload, time.perf_counter() - started
        except urllib.error.HTTPError as exc:
            return exc.code, {k.lower(): v for k, v in exc.headers.items()}, exc.read(), time.perf_counter() - started

    def check(self, name: str, method: str, path: str, *, expect: int = 200, body: Any = None,
              token: str | None = None, validate=None, accept: str = "application/json") -> Any:
        try:
            status, headers, raw, elapsed = self.request(method, path, body=body, token=token, accept=accept)
        except Exception as exc:  # noqa: BLE001 - report network failures as check failures
            self._fail(name, f"{type(exc).__name__}: {exc}")
            return None
        if status != expect:
            self._fail(name, f"HTTP {status} (expected {expect}): {raw[:300]!r}")
            return None
        payload: Any = raw
        if "json" in headers.get("content-type", ""):
            payload = json.loads(raw or b"null")
        if validate is not None:
            try:
                problem = validate(payload, headers)
            except Exception as exc:  # noqa: BLE001
                problem = f"validator raised {type(exc).__name__}: {exc}"
            if problem:
                self._fail(name, problem)
                return None
        self.passed += 1
        print(f"  ok    {name:<44} {elapsed * 1000:7.0f} ms")
        return payload

    def _fail(self, name: str, reason: str) -> None:
        self.failures.append(f"{name}: {reason}")
        print(f"  FAIL  {name:<44} {reason}")


def nonempty(key: str):
    return lambda p, _h: None if p.get(key) else f"'{key}' is empty"


def main() -> int:
    parser = argparse.ArgumentParser(description="Smoke-test a deployed E-Commerce Intelligence instance")
    parser.add_argument("base_url")
    parser.add_argument("--frontend", action="store_true", help="also check the SPA served from the same origin")
    parser.add_argument("--write", action="store_true", default=True,
                        help="send a tracking event (default on; harmless synthetic traffic)")
    args = parser.parse_args()
    s = Smoke(args.base_url)
    api = "/api/v1"
    print(f"Smoke testing {s.base}")

    s.check("health", "GET", f"{api}/health", validate=lambda p, _h: (
        None if p["checks"]["database"]["status"] == "ok" and p["checks"]["models"]["available"] == 5
        else f"health={json.dumps(p['checks'])[:300]}"))
    s.check("liveness", "GET", f"{api}/health/live")
    s.check("readiness", "GET", f"{api}/health/ready")

    page = s.check("products list", "GET", f"{api}/products?page_size=5&sort=popular", validate=nonempty("items"))
    product_id = page["items"][0]["id"] if page else 1
    s.check("categories", "GET", f"{api}/products/categories", validate=lambda p, _h: None if p else "empty")
    s.check("brands", "GET", f"{api}/products/brands", validate=lambda p, _h: None if p else "empty")
    s.check("product detail", "GET", f"{api}/products/{product_id}")
    s.check("product reviews", "GET", f"{api}/products/{product_id}/reviews", validate=nonempty("items"))
    s.check("similar products (content ML)", "GET", f"{api}/products/{product_id}/similar", validate=nonempty("items"))
    s.check("frequently bought together", "GET", f"{api}/products/{product_id}/frequently-bought-together")
    s.check("missing product -> 404 envelope", "GET", f"{api}/products/999999", expect=404,
            validate=lambda p, _h: None if p.get("error", {}).get("code") == "not_found" else "bad envelope")
    s.check("validation -> 422", "GET", f"{api}/products?page_size=100000", expect=422)

    s.check("hybrid search", "GET", f"{api}/search?q=" + urllib.parse.quote("wireless headphones for gym"),
            validate=lambda p, _h: None if p.get("total", 0) > 0 else "no results")
    s.check("typo-tolerant search", "GET", f"{api}/search?q=" + urllib.parse.quote("wireles headphnes"),
            validate=lambda p, _h: None if p.get("total", 0) > 0 else "no results")
    s.check("constraint search", "GET", f"{api}/search?q=" + urllib.parse.quote("laptop under $500"))
    s.check("search suggestions", "GET", f"{api}/search/suggestions?q=lap")
    s.check("popular queries", "GET", f"{api}/search/popular")

    s.check("homepage recommendations", "GET", f"{api}/recommendations/homepage?user_id=12",
            validate=nonempty("sections"))
    s.check("personal recommendations (CF ML)", "GET", f"{api}/recommendations/12", validate=nonempty("items"))
    s.check("trending", "GET", f"{api}/recommendations/trending", validate=nonempty("items"))
    s.check("deals", "GET", f"{api}/recommendations/deals")

    s.check("user profile", "GET", f"{api}/users/12/profile")
    s.check("user orders", "GET", f"{api}/users/12/orders")
    s.check("user segment (segmentation ML)", "GET", f"{api}/users/12/segment")
    s.check("segments overview", "GET", f"{api}/segments")
    s.check("product sentiment", "GET", f"{api}/products/{product_id}/sentiment")
    s.check("sentiment analyze (NLP ML)", "POST", f"{api}/sentiment/analyze",
            body={"text": "Battery life is great but the strap broke after a week."},
            validate=lambda p, _h: None if p.get("label") in ("positive", "neutral", "negative") else f"label={p.get('label')}")
    s.check("demand forecast (GBM ML)", "GET", f"{api}/forecast/{product_id}?horizon=14",
            validate=lambda p, _h: None if p.get("points") or p.get("forecast") else "no forecast points")
    s.check("price prediction (GBM ML)", "GET", f"{api}/price-prediction/{product_id}")
    s.check("event funnel", "GET", f"{api}/events/funnel")
    if args.write:
        s.check("track event", "POST", f"{api}/events", expect=201,
                body={"event_type": "product_view", "product_id": product_id, "session_id": s.session})

    s.check("admin endpoint rejects anonymous", "GET", f"{api}/analytics/dashboard", expect=401)
    s.check("openapi schema", "GET", "/openapi.json",
            validate=lambda p, _h: None if len(p.get("paths", {})) >= 50 else "too few paths")
    s.check("swagger docs", "GET", "/docs", accept="text/html", validate=lambda p, h: (
        None if b"swagger-ui" in p and "cdn.jsdelivr.net" in h.get("content-security-policy", "cdn.jsdelivr.net")
        else "docs page or its CSP is wrong"))

    if args.frontend:
        html = s.check("storefront index.html", "GET", "/", accept="text/html",
                       validate=lambda p, _h: None if b'<div id="root">' in p else "not the SPA")
        s.check("SPA deep link /product/1", "GET", "/product/1", accept="text/html",
                validate=lambda p, _h: None if b'<div id="root">' in p else "deep link did not get the SPA")
        s.check("SPA deep link /admin/ml", "GET", "/admin/ml", accept="text/html",
                validate=lambda p, _h: None if b'<div id="root">' in p else "deep link did not get the SPA")
        if html:
            assets = re.findall(rb'(?:src|href)="(/assets/[^"]+)"', html)
            if not assets:
                s._fail("storefront assets", "index.html references no /assets files")
            for asset in assets[:4]:
                s.check(f"asset {asset.decode()[:36]}", "GET", asset.decode(), accept="*/*")
        s.check("unknown API path stays JSON 404", "GET", f"{api}/definitely-not-a-route", expect=404,
                validate=lambda p, _h: None if isinstance(p, dict) and "error" in p else "returned HTML")

    email, password = os.environ.get("SMOKE_ADMIN_EMAIL"), os.environ.get("SMOKE_ADMIN_PASSWORD")
    if email and password:
        login = s.check("admin login", "POST", f"{api}/auth/login", body={"email": email, "password": password},
                        validate=lambda p, _h: None if p.get("role") == "admin" else "not an admin token")
        if login:
            token = login["access_token"]
            s.check("analytics dashboard", "GET", f"{api}/analytics/dashboard", token=token)
            s.check("ML model registry", "GET", f"{api}/ml/registry", token=token,
                    validate=lambda p, _h: None if len({m.get("name") for m in p}) >= 5 else f"{len(p)} models")
            s.check("ML serving health", "GET", f"{api}/ml/health", token=token)
            s.check("ML drift", "GET", f"{api}/ml/drift", token=token)
            s.check("feature coverage", "GET", f"{api}/ml/features/coverage", token=token)
    else:
        print("  (skipping admin checks: set SMOKE_ADMIN_EMAIL and SMOKE_ADMIN_PASSWORD to include them)")

    total = s.passed + len(s.failures)
    print(f"\n{s.passed}/{total} checks passed")
    for failure in s.failures:
        print(f"  - {failure}")
    return 0 if not s.failures else 1


if __name__ == "__main__":
    sys.exit(main())
